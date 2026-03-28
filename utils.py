"""
Utility functions for the Sports ML Pipeline.

Provides helper functions for data loading, visualization,
and common operations.
"""

import numpy as np
import json
import os
from typing import Dict, List, Optional, Tuple
import config


def load_pose_keypoints_json(filepath: str) -> np.ndarray:
    """
    Load pose keypoints from JSON file.
    
    Expected format: List of frames, each containing keypoints
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        Numpy array of shape (num_frames, num_keypoints, 3)
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    # Convert to numpy array
    keypoints = np.array(data)
    
    # Validate shape
    if len(keypoints.shape) != 3:
        raise ValueError(f"Expected 3D array, got shape {keypoints.shape}")
    
    if keypoints.shape[1] != 17:
        raise ValueError(f"Expected 17 keypoints (COCO format), got {keypoints.shape[1]}")
    
    return keypoints


def save_pose_keypoints_json(keypoints: np.ndarray, filepath: str):
    """
    Save pose keypoints to JSON file.
    
    Args:
        keypoints: Numpy array of shape (num_frames, 17, 3)
        filepath: Output JSON path
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Convert to list for JSON serialization
    keypoints_list = keypoints.tolist()
    
    with open(filepath, 'w') as f:
        json.dump(keypoints_list, f)
    
    print(f"✓ Keypoints saved to: {filepath}")


def validate_keypoints(keypoints: np.ndarray, min_confidence: float = 0.3) -> bool:
    """
    Validate keypoint array for required joints and confidence.
    
    Args:
        keypoints: Keypoints array (frames, 17, 3)
        min_confidence: Minimum confidence threshold
        
    Returns:
        True if valid, False otherwise
    """
    # Check shape
    if keypoints.shape[1] != 17:
        return False
    
    # Check critical keypoints (hips, knees, ankles)
    critical_keypoints = [
        config.COCO_KEYPOINTS['left_hip'],
        config.COCO_KEYPOINTS['right_hip'],
        config.COCO_KEYPOINTS['left_knee'],
        config.COCO_KEYPOINTS['right_knee'],
        config.COCO_KEYPOINTS['left_ankle'],
        config.COCO_KEYPOINTS['right_ankle']
    ]
    
    # Check if critical keypoints have sufficient confidence in most frames
    for idx in critical_keypoints:
        confidences = keypoints[:, idx, 2]
        valid_frames = np.sum(confidences > min_confidence)
        
        if valid_frames < len(keypoints) * 0.5:  # At least 50% valid
            return False
    
    return True


def smooth_keypoints(keypoints: np.ndarray, window_size: int = 5) -> np.ndarray:
    """
    Apply temporal smoothing to keypoints using moving average.
    
    Args:
        keypoints: Keypoints array (frames, 17, 3)
        window_size: Smoothing window size
        
    Returns:
        Smoothed keypoints array
    """
    if window_size < 2:
        return keypoints
    
    smoothed = keypoints.copy()
    
    # Apply moving average to x and y coordinates (not confidence)
    for joint_idx in range(17):
        for coord_idx in range(2):  # x, y only
            smoothed[:, joint_idx, coord_idx] = np.convolve(
                keypoints[:, joint_idx, coord_idx],
                np.ones(window_size) / window_size,
                mode='same'
            )
    
    return smoothed


def interpolate_missing_keypoints(keypoints: np.ndarray, confidence_threshold: float = 0.3) -> np.ndarray:
    """
    Interpolate missing/low-confidence keypoints.
    
    Args:
        keypoints: Keypoints array (frames, 17, 3)
        confidence_threshold: Threshold for considering a keypoint missing
        
    Returns:
        Interpolated keypoints array
    """
    interpolated = keypoints.copy()
    
    for joint_idx in range(17):
        confidences = keypoints[:, joint_idx, 2]
        
        # Find frames with low confidence
        low_conf_frames = confidences < confidence_threshold
        
        if np.any(low_conf_frames):
            # Interpolate x and y
            for coord_idx in range(2):
                values = keypoints[:, joint_idx, coord_idx].copy()
                
                # Get valid (high confidence) values
                valid_frames = ~low_conf_frames
                
                if np.sum(valid_frames) > 1:
                    # Interpolate using numpy
                    valid_indices = np.where(valid_frames)[0]
                    valid_values = values[valid_frames]
                    
                    # Linear interpolation for missing frames
                    interpolated[:, joint_idx, coord_idx] = np.interp(
                        np.arange(len(values)),
                        valid_indices,
                        valid_values
                    )
    
    return interpolated


def calculate_fps_from_metadata(video_path: Optional[str] = None, default_fps: float = 30.0) -> float:
    """
    Extract FPS from video file.
    
    Args:
        video_path: Path to video file
        default_fps: Default FPS if extraction fails
        
    Returns:
        FPS value
    """
    if video_path is None:
        return default_fps
    
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        
        if fps > 0:
            return fps
        else:
            return default_fps
    except:
        print(f"Warning: Could not extract FPS from video, using default: {default_fps}")
        return default_fps


def visualize_features_text(features: Dict[str, float], sport: str = 'long_jump'):
    """
    Print a text-based visualization of features with optimal ranges.
    
    Args:
        features: Feature dictionary
        sport: 'long_jump' or 'high_jump'
    """
    optimal_ranges = config.LONG_JUMP_OPTIMAL if sport == 'long_jump' else config.HIGH_JUMP_OPTIMAL
    
    print("\n" + "="*70)
    print(f"FEATURE ANALYSIS - {sport.upper().replace('_', ' ')}")
    print("="*70)
    
    for feature_name in config.FEATURE_NAMES:
        value = features.get(feature_name, 0.0)
        low, high = optimal_ranges[feature_name]
        
        # Determine status
        if low <= value <= high:
            status = "✓ OPTIMAL"
            marker = "█"
        elif value < low:
            status = "↓ LOW"
            marker = "▌"
        else:
            status = "↑ HIGH"
            marker = "▐"
        
        # Create simple bar
        bar_length = 30
        if value < low:
            position = int((value / low) * bar_length / 2)
        elif value > high:
            position = int(bar_length / 2 + (min(value - high, high - low) / (high - low)) * bar_length / 2)
        else:
            position = int(bar_length / 2 + ((value - low) / (high - low)) * bar_length / 2)
        
        position = max(0, min(position, bar_length - 1))
        bar = "." * position + marker + "." * (bar_length - position - 1)
        
        print(f"{feature_name:20s} {value:8.2f} [{low:6.2f} - {high:6.2f}] {bar} {status}")


def create_batch_processing_manifest(video_dir: str, output_file: str):
    """
    Create a manifest file for batch processing multiple videos.
    
    Args:
        video_dir: Directory containing videos
        output_file: Output manifest JSON path
    """
    import glob
    
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv']
    
    videos = []
    for ext in video_extensions:
        videos.extend(glob.glob(os.path.join(video_dir, ext)))
    
    manifest = {
        'video_directory': video_dir,
        'num_videos': len(videos),
        'videos': []
    }
    
    for video_path in videos:
        manifest['videos'].append({
            'path': video_path,
            'filename': os.path.basename(video_path),
            'processed': False
        })
    
    with open(output_file, 'w') as f:
        json.dump(manifest, f, indent=2)
    
    print(f"✓ Created manifest with {len(videos)} videos: {output_file}")


def merge_reports(report_files: List[str], output_file: str):
    """
    Merge multiple individual reports into a single comparison report.
    
    Args:
        report_files: List of JSON report file paths
        output_file: Output merged report path
    """
    reports = []
    
    for filepath in report_files:
        with open(filepath, 'r') as f:
            reports.append(json.load(f))
    
    from report_generator import generate_comparison_report
    comparison = generate_comparison_report(reports)
    
    with open(output_file, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"✓ Merged {len(reports)} reports into: {output_file}")


if __name__ == '__main__':
    """
    Example utility usage
    """
    # Generate example keypoints
    keypoints = np.random.rand(100, 17, 3)
    keypoints[:, :, 2] = np.random.uniform(0.5, 1.0, (100, 17))  # Add realistic confidences
    
    # Validate
    is_valid = validate_keypoints(keypoints)
    print(f"Keypoints valid: {is_valid}")
    
    # Smooth
    smoothed = smooth_keypoints(keypoints, window_size=5)
    print(f"Smoothed keypoints shape: {smoothed.shape}")
