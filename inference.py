"""
Inference Pipeline for Real-time Athlete Analysis.

Processes video/pose data, extracts features, runs ML inference,
and generates performance insights.
"""

import numpy as np
import json
from typing import Dict, List, Optional, Tuple
import os

import config
import feature_extraction
import physics_calculations
import dataset_schema
from train_model import load_model_artifacts


def process_video_stub(video_path: str, fps: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """
    STUB: Extract pose keypoints from video using MediaPipe/OpenPose.
    
    In production, this would:
    1. Load video using cv2.VideoCapture
    2. Run MediaPipe Pose on each frame
    3. Extract COCO format keypoints
    4. Return keypoints array
    
    Args:
        video_path: Path to video file
        fps: Video FPS (if known)
        
    Returns:
        (keypoints_array, fps)
        keypoints_array shape: (num_frames, 17, 3) [x, y, confidence]
    """
    # For now, return placeholder
    # In real implementation, use MediaPipe
    print(f"[STUB] Would process video: {video_path}")
    print("Note: Integrate MediaPipe Pose here for production")
    
    # Placeholder: return synthetic keypoints
    num_frames = 60  # 2 seconds at 30fps
    num_keypoints = 17  # COCO format
    
    keypoints = np.random.rand(num_frames, num_keypoints, 3)
    detected_fps = fps or 30.0
    
    return keypoints, detected_fps


def load_keypoints_from_file(filepath: str) -> Tuple[np.ndarray, Dict]:
    """
    Load pre-extracted keypoints from numpy or JSON file.
    
    Compatible with AthletePose3D format (.npy with COCO keypoints).
    
    Args:
        filepath: Path to .npy or .json keypoints file
        
    Returns:
        (keypoints_array, metadata)
    """
    ext = os.path.splitext(filepath)[1]
    
    if ext == '.npy':
        keypoints = np.load(filepath)
        
        # Check if shape is correct
        if len(keypoints.shape) == 3 and keypoints.shape[1] == 17:
            # Correct format: (frames, 17, 3)
            pass
        elif len(keypoints.shape) == 2:
            # Might be (frames*17, 3), reshape
            keypoints = keypoints.reshape(-1, 17, 3)
        else:
            raise ValueError(f"Unexpected keypoint shape: {keypoints.shape}")
        
        metadata = {'source': filepath, 'format': 'npy'}
        
    elif ext == '.json':
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Parse JSON structure (depends on format)
        # This is a generic parser, adjust for your specific format
        if isinstance(data, list):
            keypoints = np.array(data)
        else:
            raise ValueError("Unsupported JSON keypoints format")
        
        metadata = {'source': filepath, 'format': 'json'}
    
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
    
    print(f"✓ Loaded keypoints: {keypoints.shape} from {filepath}")
    
    return keypoints, metadata


def compute_features_from_keypoints(
    keypoints: np.ndarray,
    fps: float,
    sport: str = 'long_jump'
) -> Dict[str, float]:
    """
    Extract all biomechanical features from keypoints.
    
    Args:
        keypoints: COCO format keypoints (frames, 17, 3)
        fps: Video frame rate
        sport: 'long_jump' or 'high_jump'
        
    Returns:
        Feature dictionary
    """
    print("\n" + "="*60)
    print("FEATURE EXTRACTION")
    print("="*60)
    print(f"Sport: {sport}")
    print(f"Frames: {keypoints.shape[0]}")
    print(f"FPS: {fps}")
    
    # Extract features
    features = feature_extraction.extract_all_features(keypoints, fps, sport)
    
    # Print extracted features
    print("\nExtracted Features:")
    for name in config.FEATURE_NAMES:
        value = features.get(name, 0.0)
        print(f"  {name:20s}: {value:.4f}")
    
    # Validate features
    is_valid = dataset_schema.validate_features(features)
    print(f"\nFeature validation: {'✓ PASS' if is_valid else '✗ FAIL'}")
    
    # Physics consistency check
    physics_checks = physics_calculations.validate_physics_consistency(features)
    print("\nPhysics Consistency:")
    for check, passed in physics_checks.items():
        status = '✓' if passed else '✗'
        print(f"  {status} {check}")
    
    return features


def predict_technique_score(
    features: Dict[str, float],
    models_dir: Optional[str] = None
) -> Tuple[float, str]:
    """
    Predict technique score using trained ML model.
    
    Args:
        features: Feature dictionary
        models_dir: Directory containing model artifacts
        
    Returns:
        (technique_score, technique_grade)
    """
    # Load model
    model, scaler, metrics = load_model_artifacts(models_dir)
    
    # Prepare feature array
    feature_array = dataset_schema.features_to_array(features).reshape(1, -1)
    
    # Scale features
    feature_scaled = scaler.transform(feature_array)
    
    # Predict
    score = model.predict(feature_scaled)[0]
    
    # Clip to valid range
    score = np.clip(score, 0, 100)
    
    # Convert to grade
    grade = dataset_schema.grade_from_score(score)
    
    print("\n" + "="*60)
    print("ML INFERENCE")
    print("="*60)
    print(f"Technique Score: {score:.1f} / 100")
    print(f"Grade: {grade}")
    
    return float(score), grade


def generate_insights(
    features: Dict[str, float],
    score: float,
    sport: str = 'long_jump'
) -> Dict[str, List[str]]:
    """
    Generate performance insights based on features and score.
    
    Args:
        features: Feature dictionary
        score: Technique score (0-100)
        sport: 'long_jump' or 'high_jump'
        
    Returns:
        Dictionary with 'strengths', 'weaknesses', 'recommendations'
    """
    optimal_ranges = config.LONG_JUMP_OPTIMAL if sport == 'long_jump' else config.HIGH_JUMP_OPTIMAL
    
    strengths = []
    weaknesses = []
    recommendations = []
    
    # Analyze each feature
    feature_scores = {}
    
    for feature_name in config.FEATURE_NAMES:
        value = features[feature_name]
        low, high = optimal_ranges[feature_name]
        
        # Check if in optimal range
        if low <= value <= high:
            deviation = 0
            in_range = True
        else:
            if value < low:
                deviation = (low - value) / low
                position = 'low'
            else:
                deviation = (value - high) / high
                position = 'high'
            in_range = False
        
        feature_scores[feature_name] = {
            'value': value,
            'in_range': in_range,
            'deviation': deviation if not in_range else 0,
            'position': position if not in_range else 'optimal'
        }
    
    # Identify top strengths (features within optimal range)
    optimal_features = [(name, info) for name, info in feature_scores.items() if info['in_range']]
    if optimal_features:
        for name, info in optimal_features[:2]:  # Top 2
            strengths.append(f"Excellent {name.replace('_', ' ')}: {info['value']:.2f}")
    
    # Identify top weaknesses (features with largest deviation)
    weak_features = sorted(
        [(name, info) for name, info in feature_scores.items() if not info['in_range']],
        key=lambda x: x[1]['deviation'],
        reverse=True
    )
    
    for name, info in weak_features[:2]:  # Top 2 weaknesses
        weaknesses.append(
            f"{name.replace('_', ' ').title()} is {info['position']}: "
            f"{info['value']:.2f} (optimal: {optimal_ranges[name][0]:.1f}-{optimal_ranges[name][1]:.1f})"
        )
    
    # Generate recommendations
    for name, info in weak_features[:3]:
        if name == 'approach_speed':
            if info['position'] == 'low':
                recommendations.append("Focus on building sprint speed and explosive power")
            else:
                recommendations.append("Work on controlling approach speed for better takeoff")
                
        elif name == 'takeoff_angle':
            if info['position'] == 'low':
                recommendations.append("Practice driving upward more forcefully at takeoff")
            else:
                recommendations.append("Reduce vertical emphasis to maintain horizontal speed")
                
        elif name == 'knee_angle':
            if info['position'] == 'low':
                recommendations.append("Strengthen leg extensors for fuller knee extension")
                
        elif name == 'torso_angle':
            if info['position'] == 'high':
                recommendations.append("Work on maintaining more upright posture at takeoff")
                
        elif name == 'symmetry_score':
            if info['position'] == 'low':
                recommendations.append("Improve bilateral strength balance and coordination")
    
    # If no weaknesses, add general recommendation
    if not recommendations:
        recommendations.append("Maintain current technique and focus on consistency")
        recommendations.append("Consider increasing training volume for performance gains")
    
    insights = {
        'strengths': strengths or ["Good overall technique"],
        'weaknesses': weaknesses or ["No major weaknesses detected"],
        'recommendations': recommendations[:3]  # Limit to 3
    }
    
    return insights


def run_inference(
    keypoints: np.ndarray,
    fps: float,
    sport: str = 'long_jump',
    athlete_id: str = 'unknown',
    models_dir: Optional[str] = None
) -> Dict:
    """
    End-to-end inference pipeline.
    
    Args:
        keypoints: COCO format keypoints
        fps: Video frame rate
        sport: 'long_jump' or 'high_jump'
        athlete_id: Athlete identifier
        models_dir: Model directory
        
    Returns:
        Complete analysis results dictionary
    """
    print("\n" + "="*70)
    print(f"ATHLETE PERFORMANCE ANALYSIS - {sport.upper().replace('_', ' ')}")
    print("="*70)
    
    # Step 1: Extract features
    features = compute_features_from_keypoints(keypoints, fps, sport)
    
    # Step 2: ML inference
    score, grade = predict_technique_score(features, models_dir)
    
    # Step 3: Generate insights
    insights = generate_insights(features, score, sport)
    
    # Step 4: Compile results
    results = {
        'athlete_id': athlete_id,
        'sport': sport,
        'metrics': {name: features[name] for name in config.FEATURE_NAMES},
        'ml_score': score,
        'technique_grade': grade,
        'insights': insights
    }
    
    return results


if __name__ == '__main__':
    """
    Example: Run inference on synthetic data
    """
    print("="*70)
    print("INFERENCE PIPELINE - EXAMPLE USAGE")
    print("="*70)
    
    # Generate synthetic keypoints
    print("\nGenerating synthetic keypoints...")
    num_frames = 90
    keypoints = np.random.rand(num_frames, 17, 3) * 100  # Random keypoints
    fps = 30.0
    
    # Run inference
    results = run_inference(
        keypoints=keypoints,
        fps=fps,
        sport='long_jump',
        athlete_id='DEMO_001'
    )
    
    # Print results
    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    print(json.dumps(results, indent=2))
