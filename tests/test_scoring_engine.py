"""
Comprehensive tests for src/scoring_engine.py.
Covers: PerformanceScorer — calculate_score, get_grade,
        batch_score, compare_to_levels.
"""
import numpy as np
import pytest
from src.scoring_engine import PerformanceScorer


# ─── Fixture ────────────────────────────────────────────────────────

@pytest.fixture(params=["long_jump", "high_jump"])
def scorer(request):
    return PerformanceScorer(request.param)


# ─── Initialization ─────────────────────────────────────────────────

class TestScorerInitialization:
    def test_invalid_sport_raises(self):
        with pytest.raises(ValueError, match="Unknown sport"):
            PerformanceScorer("swimming")

    def test_long_jump_benchmark(self):
        s = PerformanceScorer("long_jump")
        assert s.benchmark == pytest.approx(8.5)

    def test_high_jump_benchmark(self):
        s = PerformanceScorer("high_jump")
        assert s.benchmark == pytest.approx(2.4)


# ─── calculate_score ────────────────────────────────────────────────

class TestCalculateScore:
    def test_perfect_score(self):
        """Benchmark value → score = 100."""
        s = PerformanceScorer("long_jump")
        result = s.calculate_score(8.5)
        assert result["normalized_score"] == pytest.approx(100.0)

    def test_zero_value(self):
        """Zero → score = 0."""
        s = PerformanceScorer("long_jump")
        result = s.calculate_score(0.0)
        assert result["normalized_score"] == pytest.approx(0.0)

    def test_above_benchmark_capped_at_100(self):
        """Values above benchmark should be capped at 100."""
        s = PerformanceScorer("long_jump")
        result = s.calculate_score(20.0)   # Way above world record
        assert result["normalized_score"] <= 100.0

    def test_proportional_scaling(self):
        """Half the benchmark → score ≈ 50."""
        s = PerformanceScorer("long_jump")
        result = s.calculate_score(s.benchmark / 2)
        assert result["normalized_score"] == pytest.approx(50.0, abs=0.1)

    def test_returns_required_keys(self):
        """Result dict has expected keys."""
        s = PerformanceScorer("high_jump")
        result = s.calculate_score(1.8)
        required = {"predicted_value", "normalized_score", "category", "percentile", "benchmark", "sport"}
        assert required.issubset(result.keys())

    def test_category_elite(self):
        s = PerformanceScorer("long_jump")
        result = s.calculate_score(8.5)
        assert result["category"] == "Elite"

    def test_category_beginner(self):
        s = PerformanceScorer("long_jump")
        result = s.calculate_score(3.0)
        assert result["category"] in ("Beginner", "Needs Improvement")

    def test_score_nonnegative(self):
        s = PerformanceScorer("long_jump")
        for v in [0.0, 0.5, 3.0, 7.0, 10.0]:
            assert s.calculate_score(v)["normalized_score"] >= 0.0


# ─── get_grade ──────────────────────────────────────────────────────

class TestGetGrade:
    @pytest.mark.parametrize("score,expected_grade", [
        (99.0, "A+"),
        (92.0, "A"),
        (87.0, "A-"),
        (82.0, "B+"),
        (76.0, "B"),
        (71.0, "B-"),
        (66.0, "C+"),
        (61.0, "C"),
        (56.0, "C-"),
        (51.0, "D+"),
        (45.0, "D"),
        (20.0, "F"),
    ])
    def test_grade_boundaries(self, score, expected_grade):
        s = PerformanceScorer("long_jump")
        assert s.get_grade(score) == expected_grade

    def test_grade_always_string(self):
        s = PerformanceScorer("long_jump")
        for score in np.linspace(0, 100, 20):
            assert isinstance(s.get_grade(float(score)), str)


# ─── batch_score ────────────────────────────────────────────────────

class TestBatchScore:
    def test_batch_returns_correct_count(self):
        s = PerformanceScorer("long_jump")
        preds = np.array([4.0, 6.0, 7.5, 8.5])
        results = s.batch_score(preds)
        assert len(results) == 4

    def test_batch_scores_ordered_correctly(self):
        """Higher value → higher score."""
        s = PerformanceScorer("long_jump")
        results = s.batch_score(np.array([3.0, 7.0]))
        assert results[0]["normalized_score"] < results[1]["normalized_score"]

    def test_empty_batch(self):
        s = PerformanceScorer("high_jump")
        results = s.batch_score(np.array([]))
        assert results == []


# ─── compare_to_levels ──────────────────────────────────────────────

class TestCompareToLevels:
    def test_long_jump_levels_present(self):
        s = PerformanceScorer("long_jump")
        comparisons = s.compare_to_levels(6.0)
        expected_levels = {"Youth", "High School", "College", "National", "Elite"}
        assert expected_levels == set(comparisons.keys())

    def test_high_jump_levels_present(self):
        s = PerformanceScorer("high_jump")
        comparisons = s.compare_to_levels(1.8)
        assert "Youth" in comparisons

    def test_elite_not_achieved_below_benchmark(self):
        s = PerformanceScorer("long_jump")
        result = s.compare_to_levels(3.0)
        assert not result["Elite"]["achieved"]

    def test_youth_achieved_above_threshold(self):
        s = PerformanceScorer("long_jump")
        result = s.compare_to_levels(4.0)
        assert result["Youth"]["achieved"]

    def test_percentage_capped_at_100(self):
        s = PerformanceScorer("long_jump")
        result = s.compare_to_levels(100.0)
        for level_data in result.values():
            assert level_data["percentage"] <= 100.0


# ─── Run standalone ─────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
