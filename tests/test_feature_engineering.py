"""
Comprehensive tests for src/feature_engineering.py.
Covers: BiomechanicalFeatureExtractor — long_jump and high_jump features,
        helper methods, and the extract_features_from_json convenience function.
"""
import json
import os
import tempfile
import numpy as np
import pytest

# feature_engineering imports utils relatively — ensure src/ is on path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from src.feature_engineering import (
    BiomechanicalFeatureExtractor,
    extract_features_from_json,
)


# ─── Helpers ────────────────────────────────────────────────────────

# MediaPipe landmark name → index mapping (from pose_extractor.py)
_LM_NAME_TO_IDX = {
    'nose': 0, 'left_eye_inner': 1, 'left_eye': 2, 'left_eye_outer': 3,
    'right_eye_inner': 4, 'right_eye': 5, 'right_eye_outer': 6,
    'left_ear': 7, 'right_ear': 8, 'mouth_left': 9, 'mouth_right': 10,
    'left_shoulder': 11, 'right_shoulder': 12,
    'left_elbow': 13, 'right_elbow': 14,
    'left_wrist': 15, 'right_wrist': 16,
    'left_pinky': 17, 'right_pinky': 18,
    'left_index': 19, 'right_index': 20,
    'left_thumb': 21, 'right_thumb': 22,
    'left_hip': 23, 'right_hip': 24,
    'left_knee': 25, 'right_knee': 26,
    'left_ankle': 27, 'right_ankle': 28,
    'left_heel': 29, 'right_heel': 30,
    'left_foot_index': 31, 'right_foot_index': 32,
}


def _make_frame(frame_id: int, t: float, on_ground: bool = True,
                progress: float = 0.0, jump_height: float = 0.0) -> dict:
    """
    Build a synthetic MediaPipe frame dict that mimics real pose data.

    Args:
        frame_id: Frame index.
        t: Timestamp (seconds).
        on_ground: Whether the athlete is on the ground.
        progress: Horizontal position [0, 1].
        jump_height: Additional upward lift applied to all landmarks.
    """
    landmarks = []
    base_y = 0.5 if on_ground else 0.2  # Ankles near bottom when grounded

    for name, idx in _LM_NAME_TO_IDX.items():
        if "ankle" in name or "foot" in name or "heel" in name:
            y = base_y + 0.45
        elif "knee" in name:
            y = base_y + 0.35
        elif "hip" in name:
            y = base_y + 0.25 - jump_height
        elif "shoulder" in name:
            y = base_y + 0.1 - jump_height
        elif "elbow" in name or "wrist" in name:
            y = base_y + 0.05 - jump_height
        else:
            y = base_y - jump_height

        landmarks.append({
            'id': idx,
            'name': name,
            'x': 0.1 + 0.8 * progress,
            'y': y,
            'z': 0.0,
            'visibility': 0.9,
        })

    return {
        'frame_id': frame_id,
        'timestamp': t,
        'landmarks': landmarks,
        'avg_visibility': 0.9,
    }


def _make_long_jump_sequence(n_frames: int = 60, fps: float = 30.0) -> list:
    """
    Synthetic long jump: approach → takeoff → flight → landing.
    """
    frames = []
    for i in range(n_frames):
        t = i / fps
        progress = i / n_frames

        # Takeoff at 40% of sequence
        flight_start = int(n_frames * 0.4)
        flight_end = int(n_frames * 0.75)
        on_ground = not (flight_start <= i < flight_end)

        # Jump height follows a parabola during flight
        if not on_ground:
            phase = (i - flight_start) / (flight_end - flight_start)
            jump_height = 0.15 * (1.0 - (2 * phase - 1) ** 2)
        else:
            jump_height = 0.0

        frames.append(_make_frame(i, t, on_ground, progress, jump_height))

    return frames


def _make_high_jump_sequence(n_frames: int = 60, fps: float = 30.0) -> list:
    """Synthetic high jump with a curved approach and back arch."""
    frames = []
    for i in range(n_frames):
        t = i / fps
        progress = i / n_frames

        flight_start = int(n_frames * 0.45)
        flight_end = int(n_frames * 0.80)
        on_ground = not (flight_start <= i < flight_end)

        if not on_ground:
            phase = (i - flight_start) / max(1, flight_end - flight_start)
            jump_height = 0.2 * (1.0 - (2 * phase - 1) ** 2)
        else:
            jump_height = 0.0

        frames.append(_make_frame(i, t, on_ground, progress, jump_height))

    return frames


# ─── Fixtures ───────────────────────────────────────────────────────

@pytest.fixture
def lj_extractor():
    return BiomechanicalFeatureExtractor(fps=30.0)


@pytest.fixture
def hj_extractor():
    return BiomechanicalFeatureExtractor(fps=30.0)


@pytest.fixture
def lj_frames():
    return _make_long_jump_sequence()


@pytest.fixture
def hj_frames():
    return _make_high_jump_sequence()


# ─── Long Jump Features ──────────────────────────────────────────────

class TestLongJumpFeatures:
    def test_output_shape(self, lj_extractor, lj_frames):
        """Must return exactly 6 features."""
        features = lj_extractor.extract_long_jump_features(lj_frames)
        assert features.shape == (6,)

    def test_no_nan_or_inf(self, lj_extractor, lj_frames):
        """No NaN or Inf in output."""
        features = lj_extractor.extract_long_jump_features(lj_frames)
        assert not np.any(np.isnan(features))
        assert not np.any(np.isinf(features))

    def test_takeoff_angle_in_valid_range(self, lj_extractor, lj_frames):
        """Takeoff angle must be in [0°, 90°]."""
        features = lj_extractor.extract_long_jump_features(lj_frames)
        takeoff_angle = features[0]
        assert 0.0 <= takeoff_angle <= 90.0

    def test_horizontal_velocity_nonnegative(self, lj_extractor, lj_frames):
        """Horizontal velocity cannot be negative."""
        features = lj_extractor.extract_long_jump_features(lj_frames)
        assert features[1] >= 0.0

    def test_flight_time_nonnegative(self, lj_extractor, lj_frames):
        """Flight time must be ≥ 0 seconds."""
        features = lj_extractor.extract_long_jump_features(lj_frames)
        assert features[2] >= 0.0

    def test_knee_power_index_in_range(self, lj_extractor, lj_frames):
        """Knee power index should be in [0, 1]."""
        features = lj_extractor.extract_long_jump_features(lj_frames)
        assert 0.0 <= features[3] <= 1.0

    def test_com_max_height_positive(self, lj_extractor, lj_frames):
        features = lj_extractor.extract_long_jump_features(lj_frames)
        assert features[4] >= 0.0

    def test_landing_stability_nonnegative(self, lj_extractor, lj_frames):
        features = lj_extractor.extract_long_jump_features(lj_frames)
        assert features[5] >= 0.0

    def test_insufficient_frames_returns_zeros(self, lj_extractor):
        """Fewer than 5 frames → return all zeros."""
        features = lj_extractor.extract_long_jump_features([])
        assert np.all(features == 0.0)

    def test_returns_numpy_array(self, lj_extractor, lj_frames):
        features = lj_extractor.extract_long_jump_features(lj_frames)
        assert isinstance(features, np.ndarray)

    def test_different_fps_affects_velocity(self, lj_frames):
        """Higher FPS should change velocity calculations."""
        e30 = BiomechanicalFeatureExtractor(fps=30.0)
        e60 = BiomechanicalFeatureExtractor(fps=60.0)
        f30 = e30.extract_long_jump_features(lj_frames)
        f60 = e60.extract_long_jump_features(lj_frames)
        # Velocities (index 1) should differ with different FPS
        # (not strictly identical — at least different)
        assert not np.allclose(f30, f60, atol=1e-3)


# ─── High Jump Features ──────────────────────────────────────────────

class TestHighJumpFeatures:
    def test_output_shape(self, hj_extractor, hj_frames):
        """Must return exactly 6 features."""
        features = hj_extractor.extract_high_jump_features(hj_frames)
        assert features.shape == (6,)

    def test_no_nan_or_inf(self, hj_extractor, hj_frames):
        features = hj_extractor.extract_high_jump_features(hj_frames)
        assert not np.any(np.isnan(features))
        assert not np.any(np.isinf(features))

    def test_takeoff_angle_in_valid_range(self, hj_extractor, hj_frames):
        features = hj_extractor.extract_high_jump_features(hj_frames)
        assert 0.0 <= features[0] <= 90.0

    def test_vertical_velocity_nonnegative(self, hj_extractor, hj_frames):
        features = hj_extractor.extract_high_jump_features(hj_frames)
        assert features[1] >= 0.0

    def test_com_peak_height_positive(self, hj_extractor, hj_frames):
        features = hj_extractor.extract_high_jump_features(hj_frames)
        assert features[2] >= 0.0

    def test_arm_swing_nonnegative(self, hj_extractor, hj_frames):
        features = hj_extractor.extract_high_jump_features(hj_frames)
        assert features[4] >= 0.0

    def test_curve_efficiency_in_range(self, hj_extractor, hj_frames):
        features = hj_extractor.extract_high_jump_features(hj_frames)
        assert 0.0 <= features[5] <= 1.0

    def test_insufficient_frames_returns_zeros(self, hj_extractor):
        features = hj_extractor.extract_high_jump_features([])
        assert np.all(features == 0.0)


# ─── extract_features_from_json ─────────────────────────────────────

class TestExtractFeaturesFromJson:
    def _write_temp_json(self, frames: list) -> str:
        """Write frames to a temp JSON file, return path."""
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, 'w') as f:
            json.dump(frames, f)
        return path

    def test_long_jump_from_json(self):
        frames = _make_long_jump_sequence()
        path = self._write_temp_json(frames)
        try:
            features = extract_features_from_json(path, "long_jump")
            assert features.shape == (6,)
            assert not np.any(np.isnan(features))
        finally:
            os.unlink(path)

    def test_high_jump_from_json(self):
        frames = _make_high_jump_sequence()
        path = self._write_temp_json(frames)
        try:
            features = extract_features_from_json(path, "high_jump")
            assert features.shape == (6,)
        finally:
            os.unlink(path)

    def test_invalid_sport_raises(self):
        frames = _make_long_jump_sequence()
        path = self._write_temp_json(frames)
        try:
            with pytest.raises(ValueError, match="Unknown sport"):
                extract_features_from_json(path, "swimming")
        finally:
            os.unlink(path)

    def test_nonexistent_file_raises(self):
        with pytest.raises(FileNotFoundError):
            extract_features_from_json("/nonexistent/path.json", "long_jump")


# ─── Run standalone ─────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
