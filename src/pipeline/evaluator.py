"""
Evaluation module for the athlete performance prediction model.

Metrics:
- Regression: MSE, MAE, R²
- Ranking: Spearman ρ, Kendall τ
"""
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.stats import spearmanr, kendalltau
from typing import Dict, List, Tuple
import json
import logging

from . import config
from .model import AthletePerformanceNet

logger = logging.getLogger(__name__)


def evaluate_model(model: AthletePerformanceNet,
                   test_loader: DataLoader,
                   device: str = None) -> Dict:
    """
    Run comprehensive evaluation on test set.

    Args:
        model: Trained model
        test_loader: Test DataLoader
        device: torch device

    Returns:
        Dict with metrics for each target and overall ranking metrics
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    model.eval()

    all_preds = {"distance": [], "speed": [], "angle": [], "score": []}
    all_targets = {"distance": [], "speed": [], "angle": [], "score": []}

    with torch.no_grad():
        for pose_seq, physics, targets in test_loader:
            pose_seq = pose_seq.to(device)
            physics = physics.to(device)

            predictions = model(pose_seq, physics)

            for key in all_preds:
                all_preds[key].extend(predictions[key].cpu().numpy().tolist())

            all_targets["distance"].extend(targets[:, 0].numpy().tolist())
            all_targets["speed"].extend(targets[:, 1].numpy().tolist())
            all_targets["angle"].extend(targets[:, 2].numpy().tolist())
            all_targets["score"].extend(targets[:, 3].numpy().tolist())

    # Compute metrics for each target
    results = {}
    for key in ["distance", "speed", "angle", "score"]:
        y_true = np.array(all_targets[key])
        y_pred = np.array(all_preds[key])

        if len(y_true) == 0:
            continue

        results[key] = compute_regression_metrics(y_true, y_pred)

    # Overall ranking metrics
    if len(all_targets["score"]) > 2:
        scores_true = np.array(all_targets["score"])
        scores_pred = np.array(all_preds["score"])
        results["ranking"] = compute_ranking_metrics(scores_true, scores_pred)

    return results


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Compute MSE, MAE, R² for regression targets."""
    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))

    # R² score
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1 - ss_res / (ss_tot + 1e-8))

    return {
        "mse": round(mse, 6),
        "mae": round(mae, 6),
        "r2": round(r2, 6),
        "rmse": round(np.sqrt(mse), 6),
    }


def compute_ranking_metrics(scores_true: np.ndarray, scores_pred: np.ndarray) -> Dict:
    """Compute Spearman ρ and Kendall τ for ranking consistency."""
    spearman_rho, spearman_p = spearmanr(scores_true, scores_pred)
    kendall_tau, kendall_p = kendalltau(scores_true, scores_pred)

    return {
        "spearman_rho": round(float(spearman_rho), 6),
        "spearman_p_value": round(float(spearman_p), 6),
        "kendall_tau": round(float(kendall_tau), 6),
        "kendall_p_value": round(float(kendall_p), 6),
    }


def print_evaluation_report(results: Dict):
    """Print a formatted evaluation report to console."""
    print("\n" + "=" * 65)
    print("  EVALUATION REPORT - Athlete Performance Model")
    print("=" * 65)

    for target in ["distance", "speed", "angle", "score"]:
        if target not in results:
            continue
        metrics = results[target]
        print(f"\n  [METRIC] {target.upper()}")
        print(f"     MSE:  {metrics['mse']:.6f}")
        print(f"     MAE:  {metrics['mae']:.6f}")
        print(f"     RMSE: {metrics['rmse']:.6f}")
        print(f"     R2:   {metrics['r2']:.6f}")

    if "ranking" in results:
        r = results["ranking"]
        print(f"\n  [RANKING] CONSISTENCY")
        print(f"     Spearman rho:  {r['spearman_rho']:.4f} (p={r['spearman_p_value']:.4f})")
        print(f"     Kendall tau:   {r['kendall_tau']:.4f} (p={r['kendall_p_value']:.4f})")

    print("\n" + "=" * 65)


def save_evaluation_report(results: Dict, path: str):
    """Save evaluation report to JSON file."""
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Evaluation report saved to {path}")
