"""
Performance scoring, ranking, and growth potential classification.

Score = 0.4 × NormDistance + 0.3 × NormSpeed + 0.2 × OptimalAngleScore + 0.1 × AccelEfficiency

Growth Potential: Low / Medium / High based on cohort percentile.
"""
import numpy as np
from typing import Dict, List
import logging

from . import config

logger = logging.getLogger(__name__)


class PerformanceCalculator:
    """
    Compute composite performance scores, rank athletes, and
    categorize growth potential.
    """

    # Elite benchmarks for normalization
    BENCHMARKS = {
        "distance": 9.0,   # meters (world-class long jump)
        "speed": 11.5,     # m/s (elite approach speed)
        "angle": config.OPTIMAL_FLIGHT_ANGLE,  # degrees
        "acceleration": 2.0,  # efficiency ratio
    }

    def __init__(self, benchmarks: Dict = None):
        if benchmarks:
            self.BENCHMARKS.update(benchmarks)

    def compute_score(self, distance: float, speed: float,
                      angle: float, accel_efficiency: float) -> Dict:
        """
        Compute weighted performance score for one athlete.

        Args:
            distance: Predicted distance (meters)
            speed: Peak speed (m/s)
            angle: Flight angle (degrees)
            accel_efficiency: Acceleration efficiency ratio

        Returns:
            Dict with score, components, and category
        """
        # Normalize each component to 0-1
        dist_norm = min(distance / self.BENCHMARKS["distance"], 1.0)
        speed_norm = min(speed / self.BENCHMARKS["speed"], 1.0)

        # Angle score: Gaussian centered at optimal angle
        angle_diff = abs(angle - self.BENCHMARKS["angle"])
        angle_score = float(np.exp(
            -(angle_diff ** 2) / (2 * config.ANGLE_TOLERANCE ** 2)
        ))

        accel_norm = min(accel_efficiency / self.BENCHMARKS["acceleration"], 1.0)

        # Weighted score
        raw_score = (config.SCORE_WEIGHT_DISTANCE * dist_norm +
                     config.SCORE_WEIGHT_SPEED * speed_norm +
                     config.SCORE_WEIGHT_ANGLE * angle_score +
                     config.SCORE_WEIGHT_ACCELERATION * accel_norm)

        final_score = float(raw_score * 100.0)  # Scale to 0-100

        return {
            "performance_score": round(final_score, 2),
            "components": {
                "distance_score": round(dist_norm * 100, 2),
                "speed_score": round(speed_norm * 100, 2),
                "angle_score": round(angle_score * 100, 2),
                "acceleration_score": round(accel_norm * 100, 2),
            },
            "raw_values": {
                "distance": round(distance, 3),
                "speed": round(speed, 3),
                "angle": round(angle, 3),
                "acceleration_efficiency": round(accel_efficiency, 3),
            },
        }

    def rank_athletes(self, athletes: List[Dict]) -> List[Dict]:
        """
        Rank a list of athletes by their performance score.

        Args:
            athletes: List of dicts, each with at minimum
                      "distance", "speed", "angle", "accel_efficiency"

        Returns:
            List of dicts sorted by rank, each augmented with
            "rank", "performance_score", "growth_potential"
        """
        scored = []
        for ath in athletes:
            result = self.compute_score(
                ath.get("distance", 0),
                ath.get("speed", 0),
                ath.get("angle", 0),
                ath.get("accel_efficiency", 0),
            )
            entry = {**ath, **result}
            scored.append(entry)

        # Sort by score descending
        scored.sort(key=lambda x: x["performance_score"], reverse=True)

        # Assign ranks
        for i, entry in enumerate(scored):
            entry["rank"] = i + 1

        # Categorize growth potential
        scores = [s["performance_score"] for s in scored]
        scored = self._assign_growth_potential(scored, scores)

        return scored

    def _assign_growth_potential(self, athletes: List[Dict],
                                  all_scores: List[float]) -> List[Dict]:
        """
        Categorize growth potential: High / Medium / Low.

        - High: athlete is in the lower portion (more room to grow)
        - Low: athlete is already near elite (less room to grow)
        """
        if not all_scores:
            return athletes

        max_score = max(all_scores) + 1e-8

        for ath in athletes:
            score = ath["performance_score"]
            percentile = (score / max_score) * 100

            if percentile < config.GROWTH_MEDIUM_THRESHOLD:
                growth = "High"       # Lots of room to improve
                growth_index = round((100 - percentile) / 100, 3)
            elif percentile < config.GROWTH_HIGH_THRESHOLD:
                growth = "Medium"     # Some room to improve
                growth_index = round((100 - percentile) / 100 * 0.7, 3)
            else:
                growth = "Low"        # Already performing well
                growth_index = round((100 - percentile) / 100 * 0.4, 3)

            ath["growth_potential"] = growth
            ath["growth_potential_index"] = growth_index

        return athletes


def compute_batch_scores(predictions: Dict[str, np.ndarray],
                          physics_features: np.ndarray = None
                          ) -> List[Dict]:
    """
    Compute performance scores for a batch of model predictions.

    Args:
        predictions: Dict with "distance", "speed", "angle" arrays
        physics_features: Optional physics features (for accel_efficiency)

    Returns:
        List of score dicts
    """
    calc = PerformanceCalculator()
    athletes = []

    n = len(predictions.get("distance", []))
    for i in range(n):
        ath = {
            "id": i,
            "distance": float(predictions["distance"][i]),
            "speed": float(predictions["speed"][i]),
            "angle": float(predictions["angle"][i]),
            "accel_efficiency": float(physics_features[i, 8])
                                if physics_features is not None and i < len(physics_features)
                                else 0.5,
        }
        athletes.append(ath)

    ranked = calc.rank_athletes(athletes)
    return ranked
