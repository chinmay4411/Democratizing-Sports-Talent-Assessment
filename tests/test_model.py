"""
Tests for the model architecture and forward pass.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
import torch

from src.pipeline import config
from src.pipeline.model import (
    AthletePerformanceNet, PoseBranch, PhysicsBranch,
    TemporalConvBlock, RegressionHead
)


class TestTemporalConvBlock:
    def test_forward_same_channels(self):
        block = TemporalConvBlock(64, 64)
        x = torch.randn(2, 64, 30)
        out = block(x)
        assert out.shape == (2, 64, 30)

    def test_forward_different_channels(self):
        block = TemporalConvBlock(32, 64)
        x = torch.randn(2, 32, 30)
        out = block(x)
        assert out.shape == (2, 64, 30)


class TestPoseBranch:
    def test_output_shape(self):
        branch = PoseBranch()
        x = torch.randn(4, config.SEQ_LEN, config.INPUT_DIM)
        out = branch(x)
        assert out.shape == (4, config.LSTM_HIDDEN * 2)

    def test_output_dim(self):
        branch = PoseBranch()
        assert branch.output_dim == config.LSTM_HIDDEN * 2


class TestPhysicsBranch:
    def test_output_shape(self):
        branch = PhysicsBranch()
        x = torch.randn(4, config.PHYSICS_FEATURE_DIM)
        out = branch(x)
        assert out.shape == (4, 32)


class TestAthletePerformanceNet:
    def test_forward_shapes(self):
        model = AthletePerformanceNet()
        B = 4
        pose_seq = torch.randn(B, config.SEQ_LEN, config.INPUT_DIM)
        physics = torch.randn(B, config.PHYSICS_FEATURE_DIM)

        outputs = model(pose_seq, physics)

        assert "distance" in outputs
        assert "speed" in outputs
        assert "angle" in outputs
        assert "score" in outputs

        for key in outputs:
            assert outputs[key].shape == (B,), f"{key} shape: {outputs[key].shape}"

    def test_different_batch_sizes(self):
        model = AthletePerformanceNet()
        model.eval()  # BatchNorm requires >1 samples in train mode
        for B in [1, 8, 16]:
            pose_seq = torch.randn(B, config.SEQ_LEN, config.INPUT_DIM)
            physics = torch.randn(B, config.PHYSICS_FEATURE_DIM)
            with torch.no_grad():
                outputs = model(pose_seq, physics)
            for key in outputs:
                assert outputs[key].shape == (B,)

    def test_parameter_count(self):
        model = AthletePerformanceNet()
        n_params = model.count_parameters()
        assert n_params > 0
        print(f"Model parameters: {n_params:,}")

    def test_gradient_flow(self):
        """Verify gradients flow through all branches."""
        model = AthletePerformanceNet()
        pose_seq = torch.randn(4, config.SEQ_LEN, config.INPUT_DIM)
        physics = torch.randn(4, config.PHYSICS_FEATURE_DIM)

        outputs = model(pose_seq, physics)
        loss = sum(v.sum() for v in outputs.values())
        loss.backward()

        # Check gradients exist
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_single_epoch_train(self):
        """Verify model can complete one training step."""
        model = AthletePerformanceNet()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        pose_seq = torch.randn(8, config.SEQ_LEN, config.INPUT_DIM)
        physics = torch.randn(8, config.PHYSICS_FEATURE_DIM)
        targets = torch.randn(8, 4)

        model.train()
        outputs = model(pose_seq, physics)

        loss = torch.tensor(0.0)
        for i, key in enumerate(["distance", "speed", "angle", "score"]):
            loss = loss + torch.nn.functional.mse_loss(outputs[key], targets[:, i])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        assert loss.item() > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
