"""
End-to-end training script for the Athlete Performance Prediction pipeline.

Workflow:
1. Load data (AthletePose3D for pretraining, SportsPose + synthetic for training)
2. Preprocess all sequences
3. Extract physics features
4. Pretrain on AthletePose3D (if available)
5. Fine-tune / train on primary data
6. Evaluate on test set
7. Save model and evaluation report
"""
import sys
import logging
import argparse
import json
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import numpy as np

from src.pipeline import config
from src.pipeline.data_loader import (
    AthletePose3DLoader, SportsPoseLoader, SyntheticDataGenerator, load_all_data
)
from src.pipeline.dataset import prepare_samples, create_dataloaders
from src.pipeline.model import AthletePerformanceNet
from src.pipeline.trainer import Trainer
from src.pipeline.evaluator import evaluate_model, print_evaluation_report, save_evaluation_report
from src.pipeline.performance import compute_batch_scores

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")


def main():
    parser = argparse.ArgumentParser(
        description="Train Athlete Performance Prediction Model"
    )
    parser.add_argument("--epochs", type=int, default=config.MAX_EPOCHS,
                        help="Max training epochs")
    parser.add_argument("--pretrain-epochs", type=int, default=30,
                        help="Max pretraining epochs")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE,
                        help="Learning rate")
    parser.add_argument("--synthetic-samples", type=int, default=300,
                        help="Number of synthetic samples if no real data")
    parser.add_argument("--skip-pretrain", action="store_true",
                        help="Skip AthletePose3D pretraining")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (cuda/cpu)")
    args = parser.parse_args()

    # Create output directories
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print("  ATHLETE PERFORMANCE PREDICTION - TRAINING PIPELINE")
    print("=" * 65)

    # ---------------------------------------------------------------
    # Step 1: Load data
    # ---------------------------------------------------------------
    print("\n[DATA] Loading data...")

    # AthletePose3D for pretraining
    pretrain_data = []
    if not args.skip_pretrain:
        try:
            ap3d_loader = AthletePose3DLoader()
            pretrain_data = ap3d_loader.load_all()
            if pretrain_data:
                print(f"  [OK] AthletePose3D: {len(pretrain_data)} sequences")
        except Exception as e:
            print(f"  [WARN] AthletePose3D not available: {e}")

    # Primary data (SportsPose + whatever else is available)
    primary_data = []
    try:
        sp_loader = SportsPoseLoader()
        sp_data = sp_loader.load_all()
        if sp_data:
            primary_data.extend(sp_data)
            print(f"  [OK] SportsPose: {len(sp_data)} sequences")
    except Exception as e:
        print(f"  [WARN] SportsPose not available: {e}")

    # If no real data, use synthetic
    if not primary_data:
        print(f"  [INFO] Generating {args.synthetic_samples} synthetic sequences...")
        gen = SyntheticDataGenerator(seed=42)
        primary_data = gen.generate(n_samples=args.synthetic_samples)
        print(f"  [OK] Synthetic data: {len(primary_data)} sequences")

    # ---------------------------------------------------------------
    # Step 2: Preprocess
    # ---------------------------------------------------------------
    print("\n[PREPROCESS] Preprocessing sequences...")

    if pretrain_data:
        pretrain_samples = prepare_samples(pretrain_data)
        print(f"  [OK] Pretrain samples: {len(pretrain_samples)}")
    else:
        pretrain_samples = []

    primary_samples = prepare_samples(primary_data)
    print(f"  [OK] Primary samples: {len(primary_samples)}")

    if not primary_samples:
        print("[ERROR] No valid samples after preprocessing. Exiting.")
        return

    # ---------------------------------------------------------------
    # Step 3: Create dataloaders
    # ---------------------------------------------------------------
    print("\n[LOADER] Creating DataLoaders...")

    train_loader, val_loader, test_loader = create_dataloaders(
        primary_samples, batch_size=args.batch_size
    )
    print(f"  Train: {len(train_loader.dataset)} samples")
    print(f"  Val:   {len(val_loader.dataset)} samples")
    print(f"  Test:  {len(test_loader.dataset)} samples")

    # ---------------------------------------------------------------
    # Step 4: Build model
    # ---------------------------------------------------------------
    model = AthletePerformanceNet(dropout=config.DROPOUT)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[MODEL] AthletePerformanceNet")
    print(f"   Parameters: {model.count_parameters():,}")
    print(f"   Device: {device}")

    trainer = Trainer(model, device=device, learning_rate=args.lr)

    # ---------------------------------------------------------------
    # Step 5: Pretrain (if AthletePose3D available)
    # ---------------------------------------------------------------
    if pretrain_samples and len(pretrain_samples) > 10:
        print(f"\n[PRETRAIN] Pretraining on {len(pretrain_samples)} AthletePose3D sequences...")
        pt_train, pt_val, _ = create_dataloaders(
            pretrain_samples, batch_size=args.batch_size
        )
        trainer.pretrain(pt_train, pt_val, epochs=args.pretrain_epochs)

    # ---------------------------------------------------------------
    # Step 6: Fine-tune / Train
    # ---------------------------------------------------------------
    if pretrain_samples:
        print("\n[FINETUNE] Fine-tuning on primary dataset...")
        history = trainer.finetune(train_loader, val_loader, epochs=args.epochs)
    else:
        print("\n[TRAIN] Training from scratch on primary dataset...")
        history = trainer.train(train_loader, val_loader, epochs=args.epochs)

    # ---------------------------------------------------------------
    # Step 7: Evaluate
    # ---------------------------------------------------------------
    print("\n[EVAL] Evaluating on test set...")
    results = evaluate_model(model, test_loader, device=device)
    print_evaluation_report(results)

    # Save evaluation report
    report_path = config.OUTPUT_DIR / "evaluation_report.json"
    save_evaluation_report(results, str(report_path))
    print(f"  [OK] Report saved: {report_path}")

    # ---------------------------------------------------------------
    # Step 8: Save training history
    # ---------------------------------------------------------------
    history_path = config.OUTPUT_DIR / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"  [OK] History saved: {history_path}")

    # ---------------------------------------------------------------
    # Step 9: Demo scoring
    # ---------------------------------------------------------------
    print("\n[DEMO] Scoring top athletes from test set...")
    model.eval()
    demo_predictions = {"distance": [], "speed": [], "angle": []}
    demo_physics = []

    with torch.no_grad():
        for pose_seq, physics, targets in test_loader:
            pose_seq = pose_seq.to(device)
            physics = physics.to(device)
            preds = model(pose_seq, physics)
            for key in demo_predictions:
                demo_predictions[key].extend(preds[key].cpu().numpy().tolist())
            demo_physics.extend(physics.cpu().numpy().tolist())

    for key in demo_predictions:
        demo_predictions[key] = np.array(demo_predictions[key])

    if len(demo_predictions["distance"]) > 0:
        ranked = compute_batch_scores(demo_predictions, np.array(demo_physics))
        print(f"\n  {'Rank':<6}{'Score':<10}{'Dist (m)':<12}{'Speed (m/s)':<14}{'Angle (deg)':<14}{'Growth'}")
        print("  " + "-" * 66)
        for r in ranked[:10]:
            print(f"  {r['rank']:<6}{r['performance_score']:<10.1f}"
                  f"{r['distance']:<12.2f}{r['speed']:<14.2f}"
                  f"{r['angle']:<14.1f}{r['growth_potential']}")

    print("\n" + "=" * 65)
    print("  TRAINING COMPLETE")
    print("=" * 65)
    print(f"\n  Model saved to: {config.BEST_CHECKPOINT}")
    print(f"  Launch API: python run_api.py")
    print()


if __name__ == "__main__":
    main()
