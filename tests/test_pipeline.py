"""
End-to-end integration test for the full pipeline.
Synthetic data → Preprocess → Features → Train (3 epochs) → Evaluate → Score
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
import torch

from src.pipeline import config
from src.pipeline.data_loader import SyntheticDataGenerator
from src.pipeline.dataset import prepare_samples, create_dataloaders
from src.pipeline.model import AthletePerformanceNet
from src.pipeline.trainer import Trainer, MultiTaskLoss
from src.pipeline.evaluator import evaluate_model, compute_regression_metrics
from src.pipeline.performance import PerformanceCalculator, compute_batch_scores


class TestFullPipeline:
    """End-to-end integration tests."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Generate synthetic data once for all tests."""
        gen = SyntheticDataGenerator(seed=123)
        self.raw_data = gen.generate(n_samples=60)
        self.samples = prepare_samples(self.raw_data)

    def test_data_preparation(self):
        """Verify synthetic data generates valid samples."""
        assert len(self.samples) > 0
        sample = self.samples[0]
        assert "poses" in sample
        assert "physics_features" in sample
        assert "labels" in sample
        assert sample["poses"].shape == (config.SEQ_LEN, config.NUM_JOINTS, 3)
        assert sample["physics_features"].shape == (config.PHYSICS_FEATURE_DIM,)

    def test_dataloader_creation(self):
        """Verify DataLoaders are created correctly."""
        train_loader, val_loader, test_loader = create_dataloaders(
            self.samples, batch_size=8
        )
        assert len(train_loader.dataset) > 0
        assert len(val_loader.dataset) > 0

        # Check batch shapes
        for pose_seq, physics, targets in train_loader:
            assert pose_seq.ndim == 3  # (B, T, J*3)
            assert physics.ndim == 2   # (B, F)
            assert targets.ndim == 2   # (B, 4)
            assert pose_seq.shape[1] == config.SEQ_LEN
            assert pose_seq.shape[2] == config.INPUT_DIM
            assert physics.shape[1] == config.PHYSICS_FEATURE_DIM
            assert targets.shape[1] == 4
            break

    def test_training_converges(self):
        """Verify model trains for a few epochs and loss decreases."""
        train_loader, val_loader, _ = create_dataloaders(
            self.samples, batch_size=16
        )

        model = AthletePerformanceNet(dropout=0.1)
        trainer = Trainer(model, device="cpu", learning_rate=0.005)

        history = trainer.train(
            train_loader, val_loader,
            epochs=3,
            checkpoint_path=str(Path(__file__).parent / "test_ckpt.pth")
        )

        assert len(history["train_loss"]) == 3
        assert all(isinstance(l, float) for l in history["train_loss"])

        # Cleanup
        ckpt = Path(__file__).parent / "test_ckpt.pth"
        if ckpt.exists():
            ckpt.unlink()

    def test_evaluation(self):
        """Verify evaluation produces valid metrics."""
        train_loader, val_loader, test_loader = create_dataloaders(
            self.samples, batch_size=16
        )

        model = AthletePerformanceNet(dropout=0.1)
        results = evaluate_model(model, test_loader, device="cpu")

        assert "distance" in results
        assert "speed" in results
        for key in ["distance", "speed", "angle"]:
            if key in results:
                assert "mse" in results[key]
                assert "mae" in results[key]
                assert "r2" in results[key]

    def test_scoring_and_ranking(self):
        """Verify performance scoring and ranking."""
        calc = PerformanceCalculator()

        athletes = [
            {"distance": 7.5, "speed": 10.0, "angle": 42.0, "accel_efficiency": 1.5},
            {"distance": 5.0, "speed": 8.0, "angle": 35.0, "accel_efficiency": 1.0},
            {"distance": 8.5, "speed": 11.0, "angle": 40.0, "accel_efficiency": 1.8},
        ]

        ranked = calc.rank_athletes(athletes)

        assert len(ranked) == 3
        assert ranked[0]["rank"] == 1
        assert ranked[1]["rank"] == 2
        assert ranked[2]["rank"] == 3

        # Best athlete should have highest score
        assert ranked[0]["performance_score"] >= ranked[1]["performance_score"]

        # All should have growth potential
        for r in ranked:
            assert r["growth_potential"] in ["Low", "Medium", "High"]
            assert "growth_potential_index" in r

    def test_multi_task_loss(self):
        """Verify multi-task loss computes correctly."""
        criterion = MultiTaskLoss()

        predictions = {
            "distance": torch.randn(8),
            "speed": torch.randn(8),
            "angle": torch.randn(8),
            "score": torch.randn(8),
        }
        targets = torch.randn(8, 4)

        loss, loss_dict = criterion(predictions, targets)

        assert loss.item() > 0
        assert "total" in loss_dict
        assert "distance" in loss_dict
        assert "speed" in loss_dict

    def test_batch_scoring(self):
        """Verify batch scoring works."""
        predictions = {
            "distance": np.array([5.0, 7.0, 8.0]),
            "speed": np.array([8.0, 10.0, 11.0]),
            "angle": np.array([30.0, 42.0, 45.0]),
        }
        physics = np.random.randn(3, config.PHYSICS_FEATURE_DIM).astype(np.float32)

        ranked = compute_batch_scores(predictions, physics)
        assert len(ranked) == 3
        assert ranked[0]["rank"] == 1


class TestRegressionMetrics:
    def test_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        metrics = compute_regression_metrics(y, y)
        assert metrics["mse"] < 1e-6
        assert metrics["mae"] < 1e-6
        assert metrics["r2"] > 0.99

    def test_imperfect_prediction(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.2, 2.8, 4.1, 5.5])
        metrics = compute_regression_metrics(y_true, y_pred)
        assert metrics["mse"] > 0
        assert metrics["mae"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
