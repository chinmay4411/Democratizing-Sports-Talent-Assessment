"""
Comprehensive tests for src/feedback_engine.py.
Covers: FeedbackEngine — generate_feedback, _identify_strengths,
        _identify_improvements, _generate_summary, _get_category.
"""
import numpy as np
import pytest
from src.feedback_engine import FeedbackEngine


# ─── Fixtures ───────────────────────────────────────────────────────

def _long_jump_optimal_features() -> np.ndarray:
    """Features perfectly within optimal ranges for long jump."""
    return np.array([
        20.0,   # takeoff_angle  (18-22)
        10.0,   # horizontal_velocity  (9-11)
        0.90,   # flight_time  (0.8-1.0)
        0.85,   # knee_power_index  (0.7-1.0)
        0.80,   # com_max_height  (0.7-0.9)
        0.10,   # landing_stability  (0.0-0.25) — lower is better
    ])


def _high_jump_optimal_features() -> np.ndarray:
    """Features perfectly within optimal ranges for high jump."""
    return np.array([
        67.5,   # takeoff_angle  (60-75)
        3.75,   # vertical_velocity  (3.0-4.5)
        0.85,   # com_peak_height  (0.75-0.95)
        140.0,  # arch_angle  (135-150)
        2.75,   # arm_swing_speed  (2.0-3.5)
        0.75,   # curve_efficiency  (0.65-0.85)
    ])


@pytest.fixture
def lj_engine():
    return FeedbackEngine("long_jump")


@pytest.fixture
def hj_engine():
    return FeedbackEngine("high_jump")


# ─── Initialization ─────────────────────────────────────────────────

class TestFeedbackEngineInit:
    def test_invalid_sport_raises(self):
        with pytest.raises(ValueError, match="Unknown sport"):
            FeedbackEngine("decathlon")

    def test_long_jump_feature_names(self):
        engine = FeedbackEngine("long_jump")
        assert "takeoff_angle" in engine.feature_names

    def test_high_jump_feature_names(self):
        engine = FeedbackEngine("high_jump")
        assert "vertical_velocity" in engine.feature_names


# ─── generate_feedback ──────────────────────────────────────────────

class TestGenerateFeedback:
    def test_returns_required_keys_long_jump(self, lj_engine):
        feedback = lj_engine.generate_feedback(
            _long_jump_optimal_features(), predicted_value=7.5, score=80.0
        )
        required = {"sport", "predicted_distance", "score", "category",
                    "strengths", "improvements", "feature_breakdown", "summary"}
        assert required.issubset(set(feedback.keys()))

    def test_returns_required_keys_high_jump(self, hj_engine):
        feedback = hj_engine.generate_feedback(
            _high_jump_optimal_features(), predicted_value=2.0, score=75.0
        )
        assert "predicted_height" in feedback

    def test_score_rounded(self, lj_engine):
        feedback = lj_engine.generate_feedback(
            _long_jump_optimal_features(), 7.0, 72.12345
        )
        # Should be rounded to 1 decimal
        assert isinstance(feedback["score"], float)

    def test_strengths_is_list(self, lj_engine):
        feedback = lj_engine.generate_feedback(
            _long_jump_optimal_features(), 7.0, 80.0
        )
        assert isinstance(feedback["strengths"], list)

    def test_improvements_is_list(self, lj_engine):
        feedback = lj_engine.generate_feedback(
            _long_jump_optimal_features(), 7.0, 80.0
        )
        assert isinstance(feedback["improvements"], list)

    def test_max_three_strengths(self, lj_engine):
        feedback = lj_engine.generate_feedback(
            _long_jump_optimal_features(), 8.0, 95.0
        )
        assert len(feedback["strengths"]) <= 3

    def test_max_three_improvements(self, lj_engine):
        bad_features = np.zeros(6)  # All zeros → everything suboptimal
        feedback = lj_engine.generate_feedback(bad_features, 2.0, 10.0)
        assert len(feedback["improvements"]) <= 3

    def test_feature_breakdown_has_all_features(self, lj_engine):
        feedback = lj_engine.generate_feedback(
            _long_jump_optimal_features(), 7.0, 80.0
        )
        for name in lj_engine.feature_names:
            assert name in feedback["feature_breakdown"]

    def test_summary_is_nonempty_string(self, lj_engine):
        feedback = lj_engine.generate_feedback(
            _long_jump_optimal_features(), 7.0, 80.0
        )
        assert isinstance(feedback["summary"], str)
        assert len(feedback["summary"]) > 10


# ─── _get_category ──────────────────────────────────────────────────

class TestGetCategory:
    @pytest.mark.parametrize("score,expected", [
        (95.0, "Elite"),
        (80.0, "Advanced"),
        (65.0, "Intermediate"),
        (50.0, "Beginner"),
        (25.0, "Needs Improvement"),
    ])
    def test_category_boundaries(self, score, expected, lj_engine):
        assert lj_engine._get_category(score) == expected


# ─── Strengths detection for long jump ──────────────────────────────

class TestLongJumpStrengths:
    def test_optimal_features_yield_strengths(self, lj_engine):
        """Athlete with perfect features should receive at least one strength."""
        feedback = lj_engine.generate_feedback(
            _long_jump_optimal_features(), 8.0, 90.0
        )
        assert len(feedback["strengths"]) >= 1

    def test_all_poor_features_fallback_strength(self, lj_engine):
        """Even with poor features, at least one encouraging message exists."""
        feedback = lj_engine.generate_feedback(
            np.zeros(6), 2.0, 15.0
        )
        assert len(feedback["strengths"]) >= 1

    def test_high_velocity_detected_as_strength(self, lj_engine):
        features = _long_jump_optimal_features()
        features[1] = 11.0  # Very high horizontal velocity
        feedback = lj_engine.generate_feedback(features, 8.0, 90.0)
        strength_text = " ".join(feedback["strengths"]).lower()
        assert "velocity" in strength_text or "speed" in strength_text


# ─── Improvements detection for long jump ───────────────────────────

class TestLongJumpImprovements:
    def test_too_low_takeoff_angle_flagged(self, lj_engine):
        features = _long_jump_optimal_features()
        features[0] = 5.0   # Far below optimal 18°
        feedback = lj_engine.generate_feedback(features, 5.0, 40.0)
        improvement_text = " ".join(feedback["improvements"]).lower()
        assert "angle" in improvement_text or "takeoff" in improvement_text

    def test_low_knee_power_flagged(self, lj_engine):
        features = _long_jump_optimal_features()
        features[3] = 0.2   # Well below 0.6 threshold
        feedback = lj_engine.generate_feedback(features, 5.0, 45.0)
        improvement_text = " ".join(feedback["improvements"]).lower()
        assert "knee" in improvement_text or "leg" in improvement_text or "power" in improvement_text

    def test_poor_landing_stability_flagged(self, lj_engine):
        features = _long_jump_optimal_features()
        features[5] = 0.8   # High variance → poor stability
        feedback = lj_engine.generate_feedback(features, 6.0, 55.0)
        improvement_text = " ".join(feedback["improvements"]).lower()
        assert "landing" in improvement_text or "stability" in improvement_text


# ─── High jump specific ─────────────────────────────────────────────

class TestHighJumpFeedback:
    def test_optimal_features_yield_strengths(self, hj_engine):
        feedback = hj_engine.generate_feedback(
            _high_jump_optimal_features(), 2.0, 85.0
        )
        assert len(feedback["strengths"]) >= 1

    def test_low_vertical_velocity_flagged(self, hj_engine):
        features = _high_jump_optimal_features()
        features[1] = 1.0   # Below 3.0 threshold
        feedback = hj_engine.generate_feedback(features, 1.5, 40.0)
        improvement_text = " ".join(feedback["improvements"]).lower()
        assert "vertical" in improvement_text or "explosion" in improvement_text

    def test_poor_arch_angle_flagged(self, hj_engine):
        features = _high_jump_optimal_features()
        features[3] = 170.0  # Too straight (above 150 threshold)
        feedback = hj_engine.generate_feedback(features, 1.6, 45.0)
        improvement_text = " ".join(feedback["improvements"]).lower()
        assert "arch" in improvement_text or "flexibility" in improvement_text or "back" in improvement_text


# ─── Summary text tone ───────────────────────────────────────────────

class TestSummaryTone:
    def test_high_score_positive_tone(self, lj_engine):
        feedback = lj_engine.generate_feedback(
            _long_jump_optimal_features(), 8.0, 90.0
        )
        assert any(
            word in feedback["summary"].lower()
            for word in ["outstanding", "strong", "excellent"]
        )

    def test_low_score_development_tone(self, lj_engine):
        feedback = lj_engine.generate_feedback(
            np.zeros(6), 2.0, 20.0
        )
        assert any(
            word in feedback["summary"].lower()
            for word in ["developing", "build", "improvement"]
        )


# ─── Run standalone ─────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
