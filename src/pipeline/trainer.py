"""
Training pipeline for the AthletePerformanceNet model.

Features:
- Multi-task loss (MSE for regression + margin ranking loss)
- Adam optimizer with ReduceLROnPlateau
- Early stopping
- Model checkpointing
- Pretraining on AthletePose3D → fine-tuning on SportsPose
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import logging
import json
from typing import Dict, Optional, Tuple
import time

from . import config
from .model import AthletePerformanceNet

logger = logging.getLogger(__name__)


class MultiTaskLoss(nn.Module):
    """
    Combined loss for multi-head output:
    - MSE for distance, speed, angle
    - MSE + margin ranking loss for score
    """

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.margin_ranking = nn.MarginRankingLoss(margin=1.0)

    def forward(self, predictions: Dict[str, torch.Tensor],
                targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            predictions: Dict with distance, speed, angle, score tensors
            targets: (B, 4) tensor [distance, speed, angle, score]

        Returns:
            total_loss, loss_dict
        """
        dist_loss = self.mse(predictions["distance"], targets[:, 0])
        speed_loss = self.mse(predictions["speed"], targets[:, 1])
        angle_loss = self.mse(predictions["angle"], targets[:, 2])
        score_mse = self.mse(predictions["score"], targets[:, 3])

        # Ranking loss: for pairs in the batch
        ranking_loss = torch.tensor(0.0, device=targets.device)
        scores_pred = predictions["score"]
        scores_true = targets[:, 3]
        B = scores_pred.shape[0]

        if B > 1:
            # Sample random pairs for ranking
            n_pairs = min(B * (B - 1) // 2, 64)
            idx_i = torch.randint(0, B, (n_pairs,), device=targets.device)
            idx_j = torch.randint(0, B, (n_pairs,), device=targets.device)
            # Ensure different indices
            mask = idx_i != idx_j
            idx_i, idx_j = idx_i[mask], idx_j[mask]

            if len(idx_i) > 0:
                y = torch.sign(scores_true[idx_i] - scores_true[idx_j])
                # Replace zeros (ties)
                y[y == 0] = 1
                ranking_loss = self.margin_ranking(
                    scores_pred[idx_i], scores_pred[idx_j], y
                )

        total = (config.LOSS_WEIGHT_DISTANCE * dist_loss +
                 config.LOSS_WEIGHT_SPEED * speed_loss +
                 config.LOSS_WEIGHT_ANGLE * angle_loss +
                 config.LOSS_WEIGHT_RANKING * (score_mse + ranking_loss))

        loss_dict = {
            "distance": dist_loss.item(),
            "speed": speed_loss.item(),
            "angle": angle_loss.item(),
            "score_mse": score_mse.item(),
            "ranking": ranking_loss.item(),
            "total": total.item(),
        }

        return total, loss_dict


class EarlyStopping:
    """Early stopping handler."""

    def __init__(self, patience: int = config.EARLY_STOP_PATIENCE,
                 min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class Trainer:
    """
    Training and fine-tuning manager for AthletePerformanceNet.
    """

    def __init__(self, model: AthletePerformanceNet,
                 device: str = None,
                 learning_rate: float = config.LEARNING_RATE):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.criterion = MultiTaskLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=config.LR_SCHEDULER_FACTOR,
            patience=config.LR_SCHEDULER_PATIENCE,
        )
        self.early_stopping = EarlyStopping()
        self.history = {"train_loss": [], "val_loss": [], "lr": []}

    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              epochs: int = config.MAX_EPOCHS,
              checkpoint_path: Optional[str] = None) -> Dict:
        """
        Full training loop.

        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            epochs: Maximum number of epochs
            checkpoint_path: Path to save best model

        Returns:
            Training history dict
        """
        if checkpoint_path is None:
            checkpoint_path = str(config.BEST_CHECKPOINT)

        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

        best_val_loss = float("inf")
        logger.info(f"Training on {self.device} | "
                    f"Parameters: {self.model.count_parameters():,}")

        for epoch in range(1, epochs + 1):
            t0 = time.time()

            # Training
            train_loss = self._train_epoch(train_loader)
            # Validation
            val_loss, val_losses = self._validate(val_loader)

            # Scheduler
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]["lr"]

            # History
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["lr"].append(current_lr)

            elapsed = time.time() - t0

            # Logging
            logger.info(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                f"LR: {current_lr:.6f} | Time: {elapsed:.1f}s"
            )

            # Checkpoint best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self._save_checkpoint(checkpoint_path, epoch, val_loss)
                logger.info(f"  [BEST] Model saved (val_loss={val_loss:.4f})")

            # Early stopping
            if self.early_stopping.step(val_loss):
                logger.info(f"Early stopping at epoch {epoch}")
                break

        # Load best model
        self._load_checkpoint(checkpoint_path)
        logger.info(f"Training complete. Best val_loss: {best_val_loss:.4f}")

        return self.history

    def _train_epoch(self, loader: DataLoader) -> float:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for pose_seq, physics, targets in loader:
            pose_seq = pose_seq.to(self.device)
            physics = physics.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            predictions = self.model(pose_seq, physics)
            loss, _ = self.criterion(predictions, targets)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> Tuple[float, Dict]:
        """Run validation."""
        self.model.eval()
        total_loss = 0.0
        all_losses = {}
        n_batches = 0

        for pose_seq, physics, targets in loader:
            pose_seq = pose_seq.to(self.device)
            physics = physics.to(self.device)
            targets = targets.to(self.device)

            predictions = self.model(pose_seq, physics)
            loss, loss_dict = self.criterion(predictions, targets)

            total_loss += loss.item()
            for k, v in loss_dict.items():
                all_losses[k] = all_losses.get(k, 0.0) + v
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        avg_losses = {k: v / max(n_batches, 1) for k, v in all_losses.items()}
        return avg_loss, avg_losses

    def _save_checkpoint(self, path: str, epoch: int, val_loss: float):
        """Save model checkpoint."""
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "history": self.history,
        }, path)

    def _load_checkpoint(self, path: str):
        """Load model from checkpoint."""
        if Path(path).exists():
            checkpoint = torch.load(path, map_location=self.device,
                                     weights_only=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            logger.info(f"Loaded checkpoint from {path}")

    def pretrain(self, train_loader: DataLoader, val_loader: DataLoader,
                 epochs: int = 30) -> Dict:
        """
        Pretrain on AthletePose3D data (general motion understanding).
        Uses fewer epochs and saves to pretrain checkpoint.
        """
        logger.info("=" * 50)
        logger.info("PRETRAINING on AthletePose3D data")
        logger.info("=" * 50)
        return self.train(
            train_loader, val_loader,
            epochs=epochs,
            checkpoint_path=str(config.PRETRAIN_CHECKPOINT)
        )

    def finetune(self, train_loader: DataLoader, val_loader: DataLoader,
                 pretrained_path: Optional[str] = None,
                 epochs: int = None) -> Dict:
        """
        Fine-tune on SportsPose / custom data.
        Loads pretrained weights first, then trains with lower LR.
        """
        if pretrained_path is None:
            pretrained_path = str(config.PRETRAIN_CHECKPOINT)

        if Path(pretrained_path).exists():
            self._load_checkpoint(pretrained_path)
            logger.info(f"Loaded pretrained weights from {pretrained_path}")

            # Lower learning rate for fine-tuning
            for pg in self.optimizer.param_groups:
                pg["lr"] = config.LEARNING_RATE * 0.1
        else:
            logger.info("No pretrained weights found, training from scratch")

        if epochs is None:
            epochs = config.MAX_EPOCHS

        logger.info("=" * 50)
        logger.info("FINE-TUNING on target dataset")
        logger.info("=" * 50)

        # Reset early stopping
        self.early_stopping = EarlyStopping()

        return self.train(
            train_loader, val_loader,
            epochs=epochs,
            checkpoint_path=str(config.FINETUNE_CHECKPOINT)
        )
