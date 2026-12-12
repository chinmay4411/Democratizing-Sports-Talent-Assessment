"""
Tests for physics feature extraction.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from src.pipeline import config
from src.pipeline.physics_features import (
    compute_velocity, compute_speed, compute_acceleration,
    compute_com_trajectory, compute_flight_angle, compute_distance,
    compute_peak_speed, compute_knee_angle, compute_hip_extension,
    compute_arm_swing_velocity, extract_all_features, _angle_3pts
)


def _make_linear_motion(T=50, velocity=(1.0, 0.0, 0.0)):
    """Create poses with known linear COM motion."""
    poses = np.zeros((T, config.NUM_JOINTS, 3), dtype=np.float32)
    base = np.random.randn(config.NUM_JOINTS, 3).astype(np.float32) * 0.1

    for t in range(T):
        poses[t] = base.copy()
        poses[t, :, 0] += velocity[0] * t / 30.0  # At 30fps
        poses[t, :, 1] += velocity[1] * t / 30.0
        poses[t, :, 2] += velocity[2] * t / 30.0
    return poses


class TestComputeVelocity:
    def test_shape(self):
        poses = _make_linear_motion(50)
        vel = compute_velocity(poses, fps=30.0)
        assert vel.shape == (49, config.NUM_JOINTS, 3)

    def test_known_velocity(self):
        poses = _make_linear_motion(50, velocity=(3.0, 0, 0))
        vel = compute_velocity(poses, fps=30.0)
        # Each frame moves 3.0/30 = 0.1 in x, velocity should be 0.1 * 30 = 3.0
        mean_vx = np.mean(vel[:, :, 0])
        assert abs(mean_vx - 3.0) < 0.1


class TestComputeSpeed:
    def test_shape(self):
        poses = _make_linear_motion(50)
        vel = compute_velocity(poses, fps=30.0)
        speed = compute_speed(vel)
        assert speed.shape == (49, config.NUM_JOINTS)

    def test_positive(self):
        poses = _make_linear_motion(50)
        vel = compute_velocity(poses, fps=30.0)
        speed = compute_speed(vel)
        assert np.all(speed >= 0)


class TestComputeAcceleration:
    def test_shape(self):
        poses = _make_linear_motion(50)
        vel = compute_velocity(poses, fps=30.0)
        acc = compute_acceleration(vel, fps=30.0)
        assert acc.shape == (48, config.NUM_JOINTS, 3)

    def test_zero_for_constant_velocity(self):
        poses = _make_linear_motion(50, velocity=(2.0, 0, 0))
        vel = compute_velocity(poses, fps=30.0)
        acc = compute_acceleration(vel, fps=30.0)
        # Should be near zero (constant velocity)
        assert np.mean(np.abs(acc)) < 0.5


class TestFlightAngle:
    def test_known_angle(self):
        # Create motion going at 45 degrees (vx = vy)
        poses = _make_linear_motion(50, velocity=(3.0, 3.0, 0))
        vel = compute_velocity(poses, fps=30.0)
        angle = compute_flight_angle(vel, takeoff_frame=10)
        assert abs(angle - 45.0) < 5.0  # Should be ~45°


class TestComputeDistance:
    def test_known_distance(self):
        # 50 frames at 30fps = 1.667s, moving at 3 m/s = ~5m
        poses = _make_linear_motion(50, velocity=(3.0, 0, 0))
        dist = compute_distance(poses)
        expected = 3.0 * (49.0 / 30.0)  # ~4.9m
        assert abs(dist - expected) < 0.5


class TestCOMTrajectory:
    def test_shape(self):
        poses = _make_linear_motion(50)
        com = compute_com_trajectory(poses)
        assert com.shape == (50, 3)


class TestKneeAngle:
    def test_returns_valid_angle(self):
        poses = _make_linear_motion(50)
        # Set known knee configuration
        poses[:, config.LEFT_HIP_INDEX] = [0, 1, 0]
        poses[:, config.LEFT_KNEE_INDEX] = [0, 0.5, 0]
        poses[:, config.LEFT_ANKLE_INDEX] = [0, 0, 0]
        poses[:, config.RIGHT_HIP_INDEX] = [0, 1, 0]
        poses[:, config.RIGHT_KNEE_INDEX] = [0, 0.5, 0]
        poses[:, config.RIGHT_ANKLE_INDEX] = [0, 0, 0]
        angle = compute_knee_angle(poses, frame=0)
        assert 170 < angle < 185  # Nearly straight


class TestExtractAllFeatures:
    def test_shape(self):
        poses = _make_linear_motion(50)
        features = extract_all_features(poses, fps=30.0, takeoff_frame=15)
        assert features.shape == (config.PHYSICS_FEATURE_DIM,)

    def test_no_nans(self):
        poses = _make_linear_motion(50)
        features = extract_all_features(poses, fps=30.0, takeoff_frame=15)
        assert not np.any(np.isnan(features))

    def test_no_infs(self):
        poses = _make_linear_motion(50)
        features = extract_all_features(poses, fps=30.0, takeoff_frame=15)
        assert not np.any(np.isinf(features))


class TestAngle3Pts:
    def test_right_angle(self):
        a = np.array([1, 0, 0], dtype=np.float32)
        b = np.array([0, 0, 0], dtype=np.float32)
        c = np.array([0, 1, 0], dtype=np.float32)
        angle = _angle_3pts(a, b, c)
        assert abs(angle - 90.0) < 0.1

    def test_straight_angle(self):
        a = np.array([-1, 0, 0], dtype=np.float32)
        b = np.array([0, 0, 0], dtype=np.float32)
        c = np.array([1, 0, 0], dtype=np.float32)
        angle = _angle_3pts(a, b, c)
        assert abs(angle - 180.0) < 0.1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
