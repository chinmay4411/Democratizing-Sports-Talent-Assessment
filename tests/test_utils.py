"""
Comprehensive tests for src/utils.py — geometric helper functions.
Covers: calculate_angle, calculate_velocity, get_center_of_mass,
        smooth_trajectory, detect_ground_contact, calculate_curvature.
"""
import numpy as np
import pytest
from src.utils import (
    calculate_angle,
    calculate_velocity,
    get_center_of_mass,
    smooth_trajectory,
    detect_ground_contact,
    calculate_curvature,
)


# ─── calculate_angle ────────────────────────────────────────────────

class TestCalculateAngle:
    """Tests for the 3-point angle formula."""

    def test_right_angle(self):
        """90° angle at the vertex."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])   # vertex
        c = np.array([0.0, 1.0, 0.0])
        angle = calculate_angle(a, b, c)
        assert abs(angle - 90.0) < 0.01

    def test_straight_angle(self):
        """180° for collinear points."""
        a = np.array([-1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([1.0, 0.0, 0.0])
        angle = calculate_angle(a, b, c)
        assert abs(angle - 180.0) < 0.01

    def test_acute_angle(self):
        """60° equilateral triangle."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([0.5, np.sqrt(3) / 2, 0.0])
        angle = calculate_angle(a, b, c)
        assert abs(angle - 60.0) < 0.1

    def test_output_range(self):
        """Angle must always be in [0, 180]."""
        rng = np.random.default_rng(42)
        for _ in range(50):
            pts = rng.uniform(-1, 1, (3, 3))
            angle = calculate_angle(pts[0], pts[1], pts[2])
            assert 0.0 <= angle <= 180.0

    def test_3d_points(self):
        """Works correctly in 3-D space."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([0.0, 0.0, 1.0])
        angle = calculate_angle(a, b, c)
        assert abs(angle - 90.0) < 0.01

    def test_nearly_coincident_points_no_error(self):
        """Should not raise even when points are almost identical."""
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([1e-10, 0.0, 0.0])
        c = np.array([0.0, 1e-10, 0.0])
        angle = calculate_angle(a, b, c)
        assert np.isfinite(angle)


# ─── calculate_velocity ─────────────────────────────────────────────

class TestCalculateVelocity:
    """Tests for simple point-to-point velocity."""

    def test_stationary(self):
        """Zero displacement → zero velocity."""
        p = np.array([1.0, 2.0, 3.0])
        v = calculate_velocity(p, p, 1.0)
        assert abs(v) < 1e-8

    def test_known_velocity(self):
        """1-unit displacement in 0.5s → 2 units/s."""
        p1 = np.array([0.0, 0.0, 0.0])
        p2 = np.array([1.0, 0.0, 0.0])
        v = calculate_velocity(p1, p2, 0.5)
        assert abs(v - 2.0) < 1e-6

    def test_diagonal_displacement(self):
        """3-4-5 triangle at 1s → 5 units/s."""
        p1 = np.array([0.0, 0.0, 0.0])
        p2 = np.array([3.0, 4.0, 0.0])
        v = calculate_velocity(p1, p2, 1.0)
        assert abs(v - 5.0) < 1e-6

    def test_zero_time_no_error(self):
        """Should not raise ZeroDivisionError for zero time."""
        p1 = np.array([0.0, 0.0, 0.0])
        p2 = np.array([1.0, 0.0, 0.0])
        v = calculate_velocity(p1, p2, 0.0)
        assert np.isfinite(v)

    def test_3d_velocity(self):
        """Correct magnitude in 3-D."""
        p1 = np.array([0.0, 0.0, 0.0])
        p2 = np.array([1.0, 1.0, 1.0])
        expected = np.sqrt(3.0)
        v = calculate_velocity(p1, p2, 1.0)
        assert abs(v - expected) < 1e-6


# ─── get_center_of_mass ─────────────────────────────────────────────

class TestGetCenterOfMass:
    """Tests for COM approximation from key landmarks."""

    def _sym_landmarks(self, x=0.5):
        """Symmetric landmarks centered at x."""
        return {
            'left_hip':       np.array([x, 0.5, 0.0]),
            'right_hip':      np.array([x, 0.5, 0.0]),
            'left_shoulder':  np.array([x, 1.0, 0.0]),
            'right_shoulder': np.array([x, 1.0, 0.0]),
        }

    def test_symmetric_landmarks(self):
        """COM should be at centroid of provided points."""
        lm = self._sym_landmarks(0.5)
        com = get_center_of_mass(lm)
        expected_y = (0.5 + 0.5 + 1.0 + 1.0) / 4.0
        assert abs(com[1] - expected_y) < 1e-6

    def test_empty_landmarks(self):
        """Empty dict should return zero vector without error."""
        com = get_center_of_mass({})
        assert np.allclose(com, [0.0, 0.0, 0.0])

    def test_partial_landmarks(self):
        """Works with only hips present."""
        lm = {
            'left_hip': np.array([0.3, 0.6, 0.0]),
            'right_hip': np.array([0.7, 0.6, 0.0]),
        }
        com = get_center_of_mass(lm)
        assert abs(com[0] - 0.5) < 1e-6  # midpoint in x
        assert abs(com[1] - 0.6) < 1e-6

    def test_output_shape(self):
        """COM is always a 3-element vector."""
        lm = self._sym_landmarks()
        com = get_center_of_mass(lm)
        assert com.shape == (3,)


# ─── smooth_trajectory ──────────────────────────────────────────────

class TestSmoothTrajectory:
    """Tests for moving-average trajectory smoother."""

    def test_constant_signal_unchanged(self):
        """Constant signal should survive smoothing unchanged."""
        values = [5.0] * 30
        smoothed = smooth_trajectory(values, window_size=5)
        assert np.allclose(smoothed, 5.0, atol=1e-6)

    def test_reduces_noise(self):
        """Smoothed MSE should be lower than noisy MSE against clean signal."""
        rng = np.random.default_rng(0)
        clean = np.linspace(0, 1, 50)
        noisy = clean + rng.normal(0, 0.2, size=50)
        smoothed = smooth_trajectory(noisy.tolist(), window_size=7)
        assert np.mean((smoothed - clean) ** 2) < np.mean((noisy - clean) ** 2)

    def test_output_length_matches_input(self):
        """Output length must equal input length."""
        values = list(range(40))
        smoothed = smooth_trajectory(values, window_size=5)
        assert len(smoothed) == len(values)

    def test_short_signal(self):
        """Works on signal shorter than window size."""
        values = [1.0, 2.0, 3.0]
        smoothed = smooth_trajectory(values, window_size=7)
        assert len(smoothed) == 3

    def test_single_element(self):
        """Single-element input handled gracefully."""
        smoothed = smooth_trajectory([42.0], window_size=5)
        assert len(smoothed) == 1


# ─── detect_ground_contact ──────────────────────────────────────────

class TestDetectGroundContact:
    """Tests for ankle-height-based ground contact detection."""

    def test_always_on_ground(self):
        """Very high y values (near 1.0) → all frames are ground contact."""
        positions = [0.98, 0.97, 0.99, 0.96]
        frames = detect_ground_contact(positions, threshold=0.1)
        assert len(frames) == len(positions)

    def test_always_airborne(self):
        """Low y values → no ground contact frames."""
        positions = [0.3, 0.2, 0.25, 0.1]
        frames = detect_ground_contact(positions, threshold=0.1)
        assert len(frames) == 0

    def test_mixed_contact(self):
        """Correct split between contact and airborne frames."""
        positions = [0.95, 0.95, 0.4, 0.3, 0.95]
        frames = detect_ground_contact(positions, threshold=0.1)
        assert 0 in frames
        assert 1 in frames
        assert 4 in frames
        assert 2 not in frames
        assert 3 not in frames

    def test_returns_list_of_ints(self):
        """Return type must be list of integers."""
        positions = [0.95, 0.2, 0.95]
        frames = detect_ground_contact(positions)
        assert isinstance(frames, list)
        for f in frames:
            assert isinstance(f, int)


# ─── calculate_curvature ────────────────────────────────────────────

class TestCalculateCurvature:
    """Tests for path curvature metric."""

    def test_straight_line_zero_curvature(self):
        """Collinear points → curvature ≈ 0."""
        points = [(float(i), 0.0) for i in range(10)]
        c = calculate_curvature(points)
        assert abs(c) < 1e-6

    def test_curved_path_positive_curvature(self):
        """A curved path has curvature > 0."""
        t = np.linspace(0, np.pi, 20)
        points = [(np.cos(x), np.sin(x)) for x in t]
        c = calculate_curvature(points)
        assert c > 0.0

    def test_two_points_returns_zero(self):
        """Fewer than 3 points → curvature = 0 (no path to measure)."""
        c = calculate_curvature([(0, 0), (1, 1)])
        assert c == 0.0

    def test_nonnegative(self):
        """Curvature should never be negative."""
        rng = np.random.default_rng(7)
        for _ in range(20):
            n = rng.integers(3, 15)
            pts = [(float(x), float(y))
                   for x, y in rng.uniform(0, 1, (n, 2))]
            assert calculate_curvature(pts) >= 0.0


# ─── Run standalone ─────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
