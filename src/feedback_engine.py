"""
Automated feedback generation engine using rule-based biomechanics analysis.
"""
import numpy as np
from typing import Dict, List


class FeedbackEngine:
    """Generate personalized coaching feedback from biomechanical features."""
    
    # Optimal ranges for Long Jump features
    LONG_JUMP_OPTIMAL = {
        'takeoff_angle': (18, 22),      # degrees
        'horizontal_velocity': (9.0, 11.0),  # normalized
        'flight_time': (0.8, 1.0),      # seconds
        'knee_power_index': (0.7, 1.0), # 0-1 scale
        'com_max_height': (0.7, 0.9),   # normalized
        'landing_stability': (0.0, 0.25) # lower is better
    }
    
    # Optimal ranges for High Jump features
    HIGH_JUMP_OPTIMAL = {
        'takeoff_angle': (60, 75),      # degrees
        'vertical_velocity': (3.0, 4.5), # normalized
        'com_peak_height': (0.75, 0.95), # normalized
        'arch_angle': (135, 150),       # degrees (lower = more arch)
        'arm_swing_speed': (2.0, 3.5),  # normalized
        'curve_efficiency': (0.65, 0.85) # 0-1 scale
    }
    
    def __init__(self, sport: str):
        """
        Initialize feedback engine.
        
        Args:
            sport: 'long_jump' or 'high_jump'
        """
        self.sport = sport
        
        if sport == 'long_jump':
            self.optimal_ranges = self.LONG_JUMP_OPTIMAL
            self.feature_names = [
                'takeoff_angle', 'horizontal_velocity', 'flight_time',
                'knee_power_index', 'com_max_height', 'landing_stability'
            ]
        elif sport == 'high_jump':
            self.optimal_ranges = self.HIGH_JUMP_OPTIMAL
            self.feature_names = [
                'takeoff_angle', 'vertical_velocity', 'com_peak_height',
                'arch_angle', 'arm_swing_speed', 'curve_efficiency'
            ]
        else:
            raise ValueError(f"Unknown sport: {sport}")
    
    def generate_feedback(self, features: np.ndarray, predicted_value: float, 
                         score: float) -> Dict:
        """
        Generate comprehensive feedback report.
        
        Args:
            features: Feature vector from biomechanical analysis
            predicted_value: Predicted jump distance/height
            score: Normalized performance score (0-100)
        
        Returns:
            Structured feedback dictionary
        """
        # Convert features to dictionary
        feature_dict = {
            name: float(value) 
            for name, value in zip(self.feature_names, features)
        }
        
        # Identify strengths
        strengths = self._identify_strengths(feature_dict)
        
        # Identify improvements
        improvements = self._identify_improvements(feature_dict)
        
        # Get category
        category = self._get_category(score)
        
        # Build report
        report = {
            'sport': self.sport,
            'predicted_distance' if self.sport == 'long_jump' else 'predicted_height': 
                round(predicted_value, 2),
            'score': round(score, 1),
            'category': category,
            'strengths': strengths,
            'improvements': improvements,
            'feature_breakdown': feature_dict,
            'summary': self._generate_summary(strengths, improvements, score)
        }
        
        return report
    
    def _identify_strengths(self, features: Dict[str, float]) -> List[str]:
        """Identify athlete's strengths based on feature values."""
        strengths = []
        
        if self.sport == 'long_jump':
            # Takeoff angle
            if self._in_optimal_range(features['takeoff_angle'], 'takeoff_angle'):
                strengths.append("Excellent takeoff angle - optimized projection")
            
            # Horizontal velocity
            if features['horizontal_velocity'] > self.optimal_ranges['horizontal_velocity'][0]:
                strengths.append("Strong approach velocity - good speed generation")
            
            # Knee power
            if features['knee_power_index'] > 0.75:
                strengths.append("Powerful knee extension - explosive takeoff")
            
            # Flight time
            if features['flight_time'] > 0.8:
                strengths.append("Good flight time - effective air phase")
            
            # COM height
            if self._in_optimal_range(features['com_max_height'], 'com_max_height'):
                strengths.append("Optimal center of mass trajectory")
            
            # Landing stability
            if features['landing_stability'] < 0.3:
                strengths.append("Stable landing technique")
        
        else:  # high_jump
            # Takeoff angle
            if self._in_optimal_range(features['takeoff_angle'], 'takeoff_angle'):
                strengths.append("Excellent vertical takeoff angle")
            
            # Vertical velocity
            if features['vertical_velocity'] > 3.2:
                strengths.append("Strong vertical explosion")
            
            # COM peak
            if features['com_peak_height'] > 0.8:
                strengths.append("High center of mass elevation")
            
            # Arch angle
            if features['arch_angle'] < 145:
                strengths.append("Good back arch for bar clearance")
            
            # Arm swing
            if features['arm_swing_speed'] > 2.0:
                strengths.append("Effective arm swing momentum")
            
            # Curve efficiency
            if self._in_optimal_range(features['curve_efficiency'], 'curve_efficiency'):
                strengths.append("Well-optimized curved approach")
        
        # If no specific strengths, add encouraging general message
        if not strengths:
            strengths.append("Solid fundamental technique foundation")
        
        return strengths[:3]  # Limit to top 3
    
    def _identify_improvements(self, features: Dict[str, float]) -> List[str]:
        """Identify areas for improvement with actionable suggestions."""
        improvements = []
        
        if self.sport == 'long_jump':
            # Takeoff angle
            if features['takeoff_angle'] < self.optimal_ranges['takeoff_angle'][0]:
                improvements.append(
                    "Increase takeoff projection angle (target: 18-22°) - "
                    "Focus on driving upward with lead leg during plant"
                )
            elif features['takeoff_angle'] > self.optimal_ranges['takeoff_angle'][1]:
                improvements.append(
                    "Reduce excessive takeoff angle - "
                    "Maintain forward momentum rather than jumping too high"
                )
            
            # Horizontal velocity
            if features['horizontal_velocity'] < 9.0:
                improvements.append(
                    "Increase approach run speed - "
                    "Work on acceleration drills and sprint mechanics"
                )
            
            # Knee power
            if features['knee_power_index'] < 0.6:
                improvements.append(
                    "Improve explosive leg strength - "
                    "Incorporate plyometrics (box jumps, depth jumps, bounds)"
                )
            
            # Flight time
            if features['flight_time'] < 0.7:
                improvements.append(
                    "Extend flight phase - "
                    "Practice hang technique and maintain body extension"
                )
            
            # Landing stability
            if features['landing_stability'] > 0.4:
                improvements.append(
                    "Improve landing stability - "
                    "Practice landing drills with controlled leg swing"
                )
        
        else:  # high_jump
            # Takeoff angle
            if features['takeoff_angle'] < 60:
                improvements.append(
                    "Increase vertical takeoff angle (target: 60-75°) - "
                    "Focus on strong penultimate step and vertical drive"
                )
            
            # Vertical velocity
            if features['vertical_velocity'] < 3.0:
                improvements.append(
                    "Enhance vertical explosion - "
                    "Strengthen takeoff leg with single-leg bounds and depth jumps"
                )
            
            # Arch angle
            if features['arch_angle'] > 150:
                improvements.append(
                    "Improve back arch flexibility - "
                    "Work on hip mobility, core strength, and Fosbury Flop technique"
                )
            
            # Arm swing
            if features['arm_swing_speed'] < 1.8:
                improvements.append(
                    "Increase arm swing contribution - "
                    "Practice aggressive upward arm drive during takeoff"
                )
            
            # Curve efficiency
            if features['curve_efficiency'] < 0.6:
                improvements.append(
                    "Optimize curved approach path - "
                    "Practice consistent curved run-up with proper lean angle"
                )
            
            # COM peak
            if features['com_peak_height'] < 0.7:
                improvements.append(
                    "Elevate center of mass higher - "
                    "Improve jump height through better technique and power"
                )
        
        return improvements[:3]  # Limit to top 3 priorities
    
    def _in_optimal_range(self, value: float, feature_name: str) -> bool:
        """Check if value is within optimal range."""
        min_val, max_val = self.optimal_ranges[feature_name]
        return min_val <= value <= max_val
    
    def _get_category(self, score: float) -> str:
        """Get performance category from score."""
        if score >= 90:
            return 'Elite'
        elif score >= 75:
            return 'Advanced'
        elif score >= 60:
            return 'Intermediate'
        elif score >= 40:
            return 'Beginner'
        else:
            return 'Needs Improvement'
    
    def _generate_summary(self, strengths: List[str], improvements: List[str], 
                         score: float) -> str:
        """Generate overall performance summary."""
        category = self._get_category(score)
        
        if score >= 85:
            tone = "Outstanding performance with"
        elif score >= 70:
            tone = "Strong performance showing"
        elif score >= 50:
            tone = "Competent performance with"
        else:
            tone = "Developing performance with"
        
        strength_count = len(strengths)
        improvement_count = len(improvements)
        
        summary = (
            f"{tone} {strength_count} major strength{'s' if strength_count != 1 else ''} "
            f"and {improvement_count} key area{'s' if improvement_count != 1 else ''} "
            f"for improvement. "
        )
        
        if score >= 75:
            summary += "Continue refining technique to reach elite level."
        elif score >= 50:
            summary += "Focus on the suggested improvements for significant gains."
        else:
            summary += "Build fundamental strength and technique through consistent training."
        
        return summary


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate performance feedback")
    parser.add_argument("--sport", required=True, choices=['long_jump', 'high_jump'])
    parser.add_argument("--features", required=True, help="Feature values (comma-separated)")
    parser.add_argument("--predicted", type=float, required=True, help="Predicted value")
    parser.add_argument("--score", type=float, required=True, help="Performance score")
    
    args = parser.parse_args()
    
    # Parse features
    features = np.array([float(x) for x in args.features.split(',')])
    
    # Generate feedback
    engine = FeedbackEngine(args.sport)
    feedback = engine.generate_feedback(features, args.predicted, args.score)
    
    # Display
    import json
    print(json.dumps(feedback, indent=2))
