"""
Report Generator for Athlete Performance Analysis.

Creates structured JSON reports with metrics, scores, and insights.
Supports saving to file and formatting for display.
"""

import json
from datetime import datetime
from typing import Dict, Optional
import os


def create_report(
    athlete_id: str,
    sport: str,
    metrics: Dict[str, float],
    ml_score: float,
    technique_grade: str,
    insights: Dict[str, list],
    additional_info: Optional[Dict] = None
) -> Dict:
    """
    Create a structured performance report.
    
    Args:
        athlete_id: Athlete identifier
        sport: 'long_jump' or 'high_jump'
        metrics: Biomechanical metrics dictionary
        ml_score: ML-predicted technique score (0-100)
        technique_grade: 'Poor', 'Average', or 'Good'
        insights: Dictionary with strengths, weaknesses, recommendations
        additional_info: Optional extra information
        
    Returns:
        Complete report dictionary
    """
    report = {
        'athlete_id': athlete_id,
        'sport': sport,
        'timestamp': datetime.now().isoformat(),
        'metrics': {
            'approach_speed': metrics.get('approach_speed', 0.0),
            'takeoff_angle': metrics.get('takeoff_angle', 0.0),
            'jump_height': metrics.get('jump_height', 0.0),
            'jump_distance': metrics.get('jump_distance', 0.0) if 'jump_distance' in metrics else None,
            'air_time': metrics.get('air_time', 0.0),
            'knee_angle': metrics.get('knee_angle', 0.0),
            'torso_angle': metrics.get('torso_angle', 0.0),
            'symmetry_score': metrics.get('symmetry_score', 0.0)
        },
        'evaluation': {
            'ml_score': ml_score,
            'technique_grade': technique_grade,
            'score_interpretation': interpret_score(ml_score)
        },
        'insights': {
            'strengths': insights.get('strengths', []),
            'weaknesses': insights.get('weaknesses', []),
            'recommendations': insights.get('recommendations', [])
        }
    }
    
    # Add additional info if provided
    if additional_info:
        report['additional_info'] = additional_info
    
    return report


def interpret_score(score: float) -> str:
    """
    Provide human-readable interpretation of technique score.
    
    Args:
        score: Technique score (0-100)
        
    Returns:
        Interpretation string
    """
    if score >= 90:
        return "Excellent technique with elite-level biomechanics"
    elif score >= 80:
        return "Very good technique with minor areas for refinement"
    elif score >= 70:
        return "Good technique with some room for improvement"
    elif score >= 60:
        return "Average technique, focus on key weaknesses"
    elif score >= 50:
        return "Below average technique, significant improvements needed"
    else:
        return "Poor technique, fundamental coaching required"


def save_report_json(report: Dict, filepath: str):
    """
    Save report as JSON file.
    
    Args:
        report: Report dictionary
        filepath: Output file path
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"✓ Report saved to: {filepath}")


def format_report_text(report: Dict) -> str:
    """
    Format report as readable text.
    
    Args:
        report: Report dictionary
        
    Returns:
        Formatted text string
    """
    lines = []
    lines.append("="*70)
    lines.append("ATHLETE PERFORMANCE ANALYSIS REPORT")
    lines.append("="*70)
    
    # Header
    lines.append(f"\nAthlete ID: {report['athlete_id']}")
    lines.append(f"Sport: {report['sport'].replace('_', ' ').title()}")
    lines.append(f"Date: {report['timestamp']}")
    
    # Evaluation
    lines.append("\n" + "-"*70)
    lines.append("TECHNIQUE EVALUATION")
    lines.append("-"*70)
    lines.append(f"Score: {report['evaluation']['ml_score']:.1f} / 100")
    lines.append(f"Grade: {report['evaluation']['technique_grade']}")
    lines.append(f"Interpretation: {report['evaluation']['score_interpretation']}")
    
    # Metrics
    lines.append("\n" + "-"*70)
    lines.append("BIOMECHANICAL METRICS")
    lines.append("-"*70)
    for metric, value in report['metrics'].items():
        if value is not None:
            lines.append(f"{metric.replace('_', ' ').title():20s}: {value:.4f}")
    
    # Strengths
    if report['insights']['strengths']:
        lines.append("\n" + "-"*70)
        lines.append("STRENGTHS")
        lines.append("-"*70)
        for i, strength in enumerate(report['insights']['strengths'], 1):
            lines.append(f"{i}. {strength}")
    
    # Weaknesses
    if report['insights']['weaknesses']:
        lines.append("\n" + "-"*70)
        lines.append("AREAS FOR IMPROVEMENT")
        lines.append("-"*70)
        for i, weakness in enumerate(report['insights']['weaknesses'], 1):
            lines.append(f"{i}. {weakness}")
    
    # Recommendations
    if report['insights']['recommendations']:
        lines.append("\n" + "-"*70)
        lines.append("TRAINING RECOMMENDATIONS")
        lines.append("-"*70)
        for i, rec in enumerate(report['insights']['recommendations'], 1):
            lines.append(f"{i}. {rec}")
    
    lines.append("\n" + "="*70)
    
    return "\n".join(lines)


def save_report_text(report: Dict, filepath: str):
    """
    Save report as formatted text file.
    
    Args:
        report: Report dictionary
        filepath: Output file path (.txt)
    """
    text = format_report_text(report)
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'w') as f:
        f.write(text)
    
    print(f"✓ Text report saved to: {filepath}")


def print_report(report: Dict):
    """
    Print formatted report to console.
    
    Args:
        report: Report dictionary
    """
    text = format_report_text(report)
    print("\n" + text)


def generate_comparison_report(reports: list) -> Dict:
    """
    Generate a comparison report for multiple athlete analyses.
    
    Args:
        reports: List of individual report dictionaries
        
    Returns:
        Comparison report dictionary
    """
    if not reports:
        return {}
    
    comparison = {
        'num_athletes': len(reports),
        'timestamp': datetime.now().isoformat(),
        'athletes': []
    }
    
    for report in reports:
        athlete_summary = {
            'athlete_id': report['athlete_id'],
            'ml_score': report['evaluation']['ml_score'],
            'technique_grade': report['evaluation']['technique_grade'],
            'key_metrics': {
                'approach_speed': report['metrics']['approach_speed'],
                'takeoff_angle': report['metrics']['takeoff_angle'],
                'jump_height': report['metrics']['jump_height']
            }
        }
        comparison['athletes'].append(athlete_summary)
    
    # Calculate statistics
    scores = [a['ml_score'] for a in comparison['athletes']]
    comparison['statistics'] = {
        'mean_score': sum(scores) / len(scores),
        'max_score': max(scores),
        'min_score': min(scores),
        'top_athlete': max(comparison['athletes'], key=lambda x: x['ml_score'])['athlete_id']
    }
    
    return comparison


if __name__ == '__main__':
    """
    Example usage
    """
    # Example report data
    example_report = create_report(
        athlete_id='ATH_0001',
        sport='long_jump',
        metrics={
            'approach_speed': 10.2,
            'takeoff_angle': 21.5,
            'jump_height': 0.95,
            'air_time': 0.85,
            'knee_angle': 165.0,
            'torso_angle': 18.0,
            'symmetry_score': 0.92
        },
        ml_score=85.5,
        technique_grade='Good',
        insights={
            'strengths': ['Excellent approach speed', 'Optimal takeoff angle'],
            'weaknesses': ['Knee extension could be improved'],
            'recommendations': ['Focus on explosive leg power', 'Practice full extension drills']
        }
    )
    
    # Print to console
    print_report(example_report)
    
    # Save as JSON
    # save_report_json(example_report, 'reports/athlete_0001_report.json')
