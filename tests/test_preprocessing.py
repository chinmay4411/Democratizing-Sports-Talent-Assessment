"""
Tests for the preprocessing module.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from src.pipeline import config
from src.pipeline.preprocessing import (
    normalize_skeleton, temporal_smooth, interpolate_missing,
    detect_takeoff, segment_phases, pad_or_truncate, preprocess_pipeline
)


def _make_synthetic_jump(T=60):
    """Create a simple synthetic jump sequence for testing."""
    poses = np.zeros((T, config.NUM_JOINTS, 3), dtype=np.float32)
    base_skeleton = np.random.randn(config.NUM_JOINTS, 3).astype(np.float32) * 0.3
    base_skeleton[config.HIP_INDEX] = [0, 0.9, 0]
    base_skeleton[config.THORAX_INDEX] = [0, 1.3, 0]
    base_skeleton[config.LEFT_ANKLE_INDEX] = [0, 0.05, 0.1]
    base_skeleton[config.RIGHT_ANKLE_INDEX] = [0, 0.05, -0.1]

    for t in range(T):
        poses[t] = base_skeleton.copy()
        poses[t, :, 0] += t * 0.1  # Forward motion
        if 20 < t < 45:               # Flight phase: parabola
            dt_flight = (t - 20) / 30.0
            poses[t, :, 1] += 0.5 * np.sin(np.pi * dt_flight)
    return poses


class TestNormalizeSkeleton:
    def test_hip_at_origin(self):
        poses = _make_synthetic_jump()
        normalized = normalize_skeleton(poses)
        for t in range(len(normalized)):
            hip = normalized[t, config.HIP_INDEX]
            assert np.allclose(hip, 0.0, atol=1e-5), \
                f"Hip not at origin at frame {t}: {hip}"

    def test_shape_unchanged(self):
        poses = _make_synthetic_jump(40)
        normalized = normalize_skeleton(poses)
        assert normalized.shape == poses.shape

    def test_scaling_applied(self):
        poses = _make_synthetic_jump()
        normalized = normalize_skeleton(poses)
        # After normalization, torso length should be ~1.0
        for t in range(len(normalized)):
            torso = np.linalg.norm(
                normalized[t, config.THORAX_INDEX] - normalized[t, config.HIP_INDEX]
            )
            assert abs(torso - 1.0) < 0.01, f"Torso length {torso} != 1.0 at frame {t}"


class TestTemporalSmooth:
    def test_reduces_noise(self):
        poses = _make_synthetic_jump()
        noise = np.random.randn(*poses.shape).astype(np.float32) * 0.1
        noisy = poses + noise
        smoothed = temporal_smooth(noisy)
        # Smoothed should be closer to original than noisy
        err_noisy = np.mean((noisy - poses) ** 2)
        err_smooth = np.mean((smoothed - poses) ** 2)
        assert err_smooth < err_noisy

    def test_shape_preserved(self):
        poses = _make_synthetic_jump(50)
        smoothed = temporal_smooth(poses)
        assert smoothed.shape == poses.shape


class TestInterpolateMissing:
    def test_fills_nan(self):
        poses = _make_synthetic_jump()
        poses[10, 3, :] = np.nan
        poses[11, 3, :] = np.nan
        result = interpolate_missing(poses)
        assert not np.any(np.isnan(result))

    def test_fills_zeros(self):
        poses = _make_synthetic_jump()
        poses[15, 5, :] = 0.0
        result = interpolate_missing(poses)
        assert np.linalg.norm(result[15, 5, :]) > 0


class TestDetectTakeoff:
    def test_returns_valid_index(self):
        poses = _make_synthetic_jump()
        takeoff = detect_takeoff(poses, fps=30.0)
        assert 0 <= takeoff < len(poses)

    def test_takeoff_in_expected_range(self):
        poses = _make_synthetic_jump(60)
        takeoff = detect_takeoff(poses, fps=30.0)
        # Should be roughly in the first half
        assert takeoff < 45


class TestSegmentPhases:
    def test_returns_four_phases(self):
        poses = _make_synthetic_jump()
        phases = segment_phases(poses, fps=30.0)
        assert set(phases.keys()) == {"run_up", "takeoff", "flight", "landing"}

    def test_phases_cover_sequence(self):
        poses = _make_synthetic_jump()
        phases = segment_phases(poses, fps=30.0)
        assert phases["run_up"][0] == 0
        assert phases["landing"][1] == len(poses)


class TestPadOrTruncate:
    def test_padding(self):
        poses = _make_synthetic_jump(30)
        result = pad_or_truncate(poses, target_len=60)
        assert result.shape == (60, config.NUM_JOINTS, 3)

    def test_truncation(self):
        poses = _make_synthetic_jump(90)
        result = pad_or_truncate(poses, target_len=60)
        assert result.shape == (60, config.NUM_JOINTS, 3)

    def test_exact_length(self):
        poses = _make_synthetic_jump(60)
        result = pad_or_truncate(poses, target_len=60)
        assert np.array_equal(result, poses)


class TestPreprocessPipeline:
    def test_full_pipeline(self):
        poses = _make_synthetic_jump()
        result = preprocess_pipeline(poses, fps=30.0)
        assert "poses" in result
        assert "takeoff_frame" in result
        assert "phases" in result
        assert result["poses"].shape == (config.SEQ_LEN, config.NUM_JOINTS, 3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
