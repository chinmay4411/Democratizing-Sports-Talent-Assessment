"""
Performance scoring engine - normalize predictions to 0-100 scale.
"""
import numpy as np
from typing import Dict


class PerformanceScorer:
    """Normalize athletic performance to 0-100 score."""
    
    # Elite benchmark values (world-class performance)
    BENCHMARKS = {
        'long_jump': 8.5,   # meters (Mike Powell world record: 8.95m)
        'high_jump': 2.4    # meters (Javier Sotomayor world record: 2.45m)
    }
    
    # Score categories
    CATEGORIES = [
        (90, 100, 'Elite'),
        (75, 89, 'Advanced'),
        (60, 74, 'Intermediate'),
        (40, 59, 'Beginner'),
        (0, 39, 'Needs Improvement')
    ]
    
    def __init__(self, sport: str):
        """
        Initialize scorer for specific sport.
        
        Args:
            sport: 'long_jump' or 'high_jump'
        """
        if sport not in self.BENCHMARKS:
            raise ValueError(f"Unknown sport: {sport}. Use 'long_jump' or 'high_jump'")
        
        self.sport = sport
        self.benchmark = self.BENCHMARKS[sport]
    
    def calculate_score(self, predicted_value: float) -> Dict:
        """
        Convert prediction to normalized 0-100 score.
        
        Args:
            predicted_value: Predicted jump distance/height in meters
        
        Returns:
            Dictionary with score, category, and details
        """
        # Normalize to 0-100 scale
        raw_score = 100 * (predicted_value / self.benchmark)
        
        # Clip to valid range
        score = max(0, min(100, raw_score))
        
        # Determine category
        category = self._get_category(score)
        
        # Calculate percentile (relative to benchmark)
        percentile = min(99, int(score))
        
        return {
            'predicted_value': float(predicted_value),
            'normalized_score': float(score),
            'category': category,
            'percentile': percentile,
            'benchmark': self.benchmark,
            'sport': self.sport
        }
    
    def _get_category(self, score: float) -> str:
        """Determine performance category from score."""
        for min_score, max_score, category in self.CATEGORIES:
            if min_score <= score <= max_score:
                return category
        return 'Unknown'
    
    def batch_score(self, predictions: np.ndarray) -> list:
        """
        Score multiple predictions.
        
        Args:
            predictions: Array of predicted values
        
        Returns:
            List of score dictionaries
        """
        return [self.calculate_score(pred) for pred in predictions]
    
    def get_grade(self, score: float) -> str:
        """
        Convert score to letter grade.
        
        Args:
            score: Normalized score (0-100)
        
        Returns:
            Letter grade (A+ to F)
        """
        if score >= 95:
            return 'A+'
        elif score >= 90:
            return 'A'
        elif score >= 85:
            return 'A-'
        elif score >= 80:
            return 'B+'
        elif score >= 75:
            return 'B'
        elif score >= 70:
            return 'B-'
        elif score >= 65:
            return 'C+'
        elif score >= 60:
            return 'C'
        elif score >= 55:
            return 'C-'
        elif score >= 50:
            return 'D+'
        elif score >= 40:
            return 'D'
        else:
            return 'F'
    
    def compare_to_levels(self, predicted_value: float) -> Dict:
        """
        Compare performance to different skill levels.
        
        Args:
            predicted_value: Predicted jump distance/height
        
        Returns:
            Dictionary with level comparisons
        """
        if self.sport == 'long_jump':
            levels = {
                'Youth': 3.5,
                'High School': 5.5,
                'College': 7.0,
                'National': 7.8,
                'Elite': 8.5
            }
        else:  # high_jump
            levels = {
                'Youth': 1.2,
                'High School': 1.7,
                'College': 2.0,
                'National': 2.2,
                'Elite': 2.4
            }
        
        comparisons = {}
        for level, benchmark in levels.items():
            percentage = (predicted_value / benchmark) * 100
            comparisons[level] = {
                'benchmark': benchmark,
                'percentage': min(100, round(percentage, 1)),
                'achieved': predicted_value >= benchmark
            }
        
        return comparisons


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Calculate performance score")
    parser.add_argument("--sport", required=True, choices=['long_jump', 'high_jump'])
    parser.add_argument("--value", type=float, required=True, help="Predicted distance/height")
    
    args = parser.parse_args()
    
    scorer = PerformanceScorer(args.sport)
    result = scorer.calculate_score(args.value)
    
    print(f"\n{'='*50}")
    print(f"PERFORMANCE SCORE - {args.sport.upper().replace('_', ' ')}")
    print(f"{'='*50}")
    print(f"Predicted {'Distance' if args.sport == 'long_jump' else 'Height'}: {result['predicted_value']:.2f}m")
    print(f"Normalized Score: {result['normalized_score']:.1f}/100")
    print(f"Category: {result['category']}")
    print(f"Grade: {scorer.get_grade(result['normalized_score'])}")
    print(f"Percentile: {result['percentile']}th")
    print(f"{'='*50}\n")
    
    # Level comparisons
    comparisons = scorer.compare_to_levels(args.value)
    print("Level Comparisons:")
    for level, data in comparisons.items():
        status = "[Y]" if data['achieved'] else "[N]"
        print(f"  {status} {level}: {data['percentage']:.1f}% of {data['benchmark']}m")
