"""
Hybrid TCN + LSTM model for athlete performance prediction.

Architecture:
- Pose Branch: Temporal Conv Network → Bidirectional LSTM
- Physics Branch: Fully Connected layers
- Multi-head output: distance, speed, angle (regression) + ranking score
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

from . import config


class TemporalConvBlock(nn.Module):
    """Residual temporal convolution block with dilation."""

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, dilation: int = 1, dropout: float = 0.3):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                               padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)

        # Residual connection
        self.residual = (nn.Conv1d(in_channels, out_channels, 1)
                         if in_channels != out_channels else nn.Identity())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T)"""
        residual = self.residual(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.relu(out + residual)
        return out


class PoseBranch(nn.Module):
    """
    TCN → Bidirectional LSTM branch for raw pose sequences.
    Input: (B, T, J*3)
    Output: (B, feature_dim)
    """

    def __init__(self, input_dim: int = config.INPUT_DIM,
                 tcn_channels: list = None,
                 lstm_hidden: int = config.LSTM_HIDDEN,
                 lstm_layers: int = config.LSTM_LAYERS,
                 dropout: float = config.DROPOUT):
        super().__init__()

        if tcn_channels is None:
            tcn_channels = config.TCN_CHANNELS

        # TCN layers
        tcn_layers = []
        in_ch = input_dim
        for i, out_ch in enumerate(tcn_channels):
            dilation = 2 ** i
            tcn_layers.append(
                TemporalConvBlock(in_ch, out_ch,
                                  kernel_size=config.TCN_KERNEL_SIZE,
                                  dilation=dilation, dropout=dropout)
            )
            in_ch = out_ch
        self.tcn = nn.Sequential(*tcn_layers)

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=tcn_channels[-1],
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0
        )

        self.output_dim = lstm_hidden * 2  # Bidirectional

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, J*3)
        Returns: (B, lstm_hidden*2)
        """
        # TCN expects (B, C, T)
        x = x.permute(0, 2, 1)
        x = self.tcn(x)
        # Back to (B, T, C)
        x = x.permute(0, 2, 1)

        # LSTM
        lstm_out, _ = self.lstm(x)
        # Use final hidden state
        out = lstm_out[:, -1, :]

        return out


class PhysicsBranch(nn.Module):
    """
    Fully connected branch for engineered physics features.
    Input: (B, PHYSICS_FEATURE_DIM)
    Output: (B, 32)
    """

    def __init__(self, input_dim: int = config.PHYSICS_FEATURE_DIM,
                 dropout: float = config.DROPOUT):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(64),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
        )
        self.output_dim = 32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RegressionHead(nn.Module):
    """Single regression output head."""

    def __init__(self, input_dim: int, hidden_dim: int = config.HEAD_HIDDEN,
                 dropout: float = config.DROPOUT):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x).squeeze(-1)


class AthletePerformanceNet(nn.Module):
    """
    Hybrid dual-branch model for athlete performance prediction.

    Branches:
        1. Pose Branch: TCN + BiLSTM on raw (T, J*3) sequences
        2. Physics Branch: FC on engineered features

    Outputs (multi-head):
        - distance (regression)
        - speed (regression)
        - angle (regression)
        - score (ranking)
    """

    def __init__(self, dropout: float = config.DROPOUT):
        super().__init__()

        self.pose_branch = PoseBranch(dropout=dropout)
        self.physics_branch = PhysicsBranch(dropout=dropout)

        fusion_dim = self.pose_branch.output_dim + self.physics_branch.output_dim

        self.distance_head = RegressionHead(fusion_dim, dropout=dropout)
        self.speed_head = RegressionHead(fusion_dim, dropout=dropout)
        self.angle_head = RegressionHead(fusion_dim, dropout=dropout)
        self.score_head = RegressionHead(fusion_dim, dropout=dropout)

    def forward(self, pose_seq: torch.Tensor, physics_features: torch.Tensor
                ) -> Dict[str, torch.Tensor]:
        """
        Args:
            pose_seq: (B, T, J*3) flattened pose sequence
            physics_features: (B, PHYSICS_FEATURE_DIM) engineered features

        Returns:
            Dict with keys: distance, speed, angle, score
        """
        pose_out = self.pose_branch(pose_seq)
        physics_out = self.physics_branch(physics_features)

        # Fusion
        fused = torch.cat([pose_out, physics_out], dim=1)

        return {
            "distance": self.distance_head(fused),
            "speed": self.speed_head(fused),
            "angle": self.angle_head(fused),
            "score": self.score_head(fused),
        }

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
