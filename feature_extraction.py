"""
Feature Extraction Module for Sports Biomechanics Analysis.

Extracts biomechanical features from pose keypoints including:
- Velocities (horizontal & vertical)
- Angles (takeoff, knee, torso)
- Air time and jump height
- Symmetry scores

Designed for COCO format keypoints (17 keypoints).
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import config

def normalize_keypoints(keypoints: np.ndarray, athlete_height_px: Optional[float] = None) -> np.ndarray:
    """
    Normalize keypoints to be resolution-independent.
    
    Args:
        keypoints: Array of shape (num_frames, num_keypoints, 3) where last dim is [x, y, confidence]
        athlete_height_px: Athlete height in pixels for normalization. If None, estimated from keypoints.
        
    Returns:
        Normalized keypoints array
    """
    if athlete_height_px is None:
        # Estimate height as average distance from head to ankle
        head_idx = config.COCO_KEYPOINTS['nose']
        left_ankle_idx = config.COCO_KEYPOINTS['left_ankle']
        right_ankle_idx = config.COCO_KEYPOINTS['right_ankle']
        
        heights = []
        for frame in keypoints:
            head_y = frame[head_idx, 1]
            left_ankle_y = frame[left_ankle_idx, 1]
            right_ankle_y = frame[right_ankle_idx, 1]
            
            # Use average ankle position
            ankle_y = (left_ankle_y + right_ankle_y) / 2
            heights.append(abs(head_y - ankle_y))
        
        athlete_height_px = np.median(heights)
    
    # Normalize x and y coordinates
    normalized = keypoints.copy()
    normalized[:, :, 0] /= athlete_height_px  # x coordinates
    normalized[:, :, 1] /= athlete_height_px  # y coordinates
    
    return normalized


def calculate_velocities(keypoints: np.ndarray, fps: float, joint: str = 'hip_center') -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate horizontal and vertical velocities from frame-to-frame displacement.
    
    Args:
        keypoints: Normalized keypoints array (num_frames, num_keypoints, 3)
        fps: Frames per second of video
        joint: Joint to track ('hip_center', 'nose', etc.)
        
    Returns:
        (horizontal_velocities, vertical_velocities) in normalized units/second
    """
    # Get joint position over time
    if joint == 'hip_center':
        left_hip_idx = config.COCO_KEYPOINTS['left_hip']
        right_hip_idx = config.COCO_KEYPOINTS['right_hip']
        positions = (keypoints[:, left_hip_idx, :2] + keypoints[:, right_hip_idx, :2]) / 2
    else:
        joint_idx = config.COCO_KEYPOINTS[joint]
        positions = keypoints[:, joint_idx, :2]
    
    # Calculate displacement
    displacement = np.diff(positions, axis=0)
    
    # Convert to velocity (units per second)
    dt = 1.0 / fps
    velocities = displacement / dt
    
    # Pad first frame with zeros
    velocities = np.vstack([np.zeros((1, 2)), velocities])
    
    vx = velocities[:, 0]  # horizontal
    vy = velocities[:, 1]  # vertical (note: y-axis may be inverted in image coordinates)
    
    return vx, vy


def calculate_takeoff_angle(vx: float, vy: float) -> float:
    """
    Calculate takeoff angle using velocity components.
    
    Args:
        vx: Horizontal velocity component
        vy: Vertical velocity component
        
    Returns:
        Angle in degrees (0-90)
    """
    # Use arctan2 for robust angle calculation
    # Note: vy should be positive upward, may need to invert if image coords
    angle_rad = np.arctan2(abs(vy), abs(vx))
    angle_deg = np.degrees(angle_rad)
    
    return angle_deg


def detect_takeoff_landing_frames(vy: np.ndarray, threshold: float = 0.5) -> Tuple[int, int]:
    """
    Detect takeoff and landing frames based on vertical velocity.
    
    Args:
        vy: Vertical velocity array
        threshold: Velocity threshold for detecting takeoff
        
    Returns:
        (takeoff_frame, landing_frame)
    """
    # Takeoff: first significant upward velocity
    takeoff_frame = 0
    for i, v in enumerate(vy):
        if abs(v) > threshold:  # Detect significant vertical movement
            takeoff_frame = i
            break
    
    # Landing: return to low vertical velocity after takeoff
    landing_frame = len(vy) - 1
    for i in range(takeoff_frame + 1, len(vy)):
        if abs(vy[i]) < threshold * 0.5:
            landing_frame = i
            break
    
    return takeoff_frame, landing_frame


def calculate_air_time(takeoff_frame: int, landing_frame: int, fps: float) -> float:
    """
    Calculate air time in seconds.
    
    Args:
        takeoff_frame: Frame index of takeoff
        landing_frame: Frame index of landing
        fps: Frames per second
        
    Returns:
        Air time in seconds
    """
    frames_in_air = landing_frame - takeoff_frame
    return frames_in_air / fps


def calculate_joint_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """
    Calculate angle at joint p2 formed by points p1-p2-p3.
    
    Args:
        p1, p2, p3: 2D points [x, y]
        
    Returns:
        Angle in degrees (0-180)
    """
    # Vectors
    v1 = p1 - p2
    v2 = p3 - p2
    
    # Calculate angle using dot product
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    
    angle_rad = np.arccos(cos_angle)
    angle_deg = np.degrees(angle_rad)
    
    return angle_deg


def calculate_knee_angle(keypoints: np.ndarray, frame_idx: int, side: str = 'left') -> float:
    """
    Calculate knee extension angle at a specific frame.
    
    Args:
        keypoints: Keypoints array
        frame_idx: Frame index
        side: 'left' or 'right'
        
    Returns:
        Knee angle in degrees
    """
    if side == 'left':
        hip_idx = config.COCO_KEYPOINTS['left_hip']
        knee_idx = config.COCO_KEYPOINTS['left_knee']
        ankle_idx = config.COCO_KEYPOINTS['left_ankle']
    else:
        hip_idx = config.COCO_KEYPOINTS['right_hip']
        knee_idx = config.COCO_KEYPOINTS['right_knee']
        ankle_idx = config.COCO_KEYPOINTS['right_ankle']
    
    hip = keypoints[frame_idx, hip_idx, :2]
    knee = keypoints[frame_idx, knee_idx, :2]
    ankle = keypoints[frame_idx, ankle_idx, :2]
    
    return calculate_joint_angle(hip, knee, ankle)


def calculate_torso_angle(keypoints: np.ndarray, frame_idx: int) -> float:
    """
    Calculate torso lean angle from vertical.
    
    Args:
        keypoints: Keypoints array
        frame_idx: Frame index
        
    Returns:
        Torso angle from vertical in degrees
    """
    # Use shoulder center and hip center
    left_shoulder_idx = config.COCO_KEYPOINTS['left_shoulder']
    right_shoulder_idx = config.COCO_KEYPOINTS['right_shoulder']
    left_hip_idx = config.COCO_KEYPOINTS['left_hip']
    right_hip_idx = config.COCO_KEYPOINTS['right_hip']
    
    shoulder_center = (keypoints[frame_idx, left_shoulder_idx, :2] + 
                       keypoints[frame_idx, right_shoulder_idx, :2]) / 2
    hip_center = (keypoints[frame_idx, left_hip_idx, :2] + 
                  keypoints[frame_idx, right_hip_idx, :2]) / 2
    
    # Vector from hip to shoulder
    torso_vector = shoulder_center - hip_center
    
    # Vertical reference vector (pointing up in image coords, usually negative y)
    vertical_vector = np.array([0, -1])
    
    # Calculate angle from vertical
    cos_angle = np.dot(torso_vector, vertical_vector) / (np.linalg.norm(torso_vector) + 1e-6)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    
    angle_rad = np.arccos(cos_angle)
    angle_deg = np.degrees(angle_rad)
    
    return angle_deg


def calculate_symmetry_score(keypoints: np.ndarray, takeoff_frame: int) -> float:
    """
    Calculate left-right symmetry score at takeoff.
    
    Args:
        keypoints: Keypoints array
        takeoff_frame: Frame index of takeoff
        
    Returns:
        Symmetry score (0-1, where 1 is perfect symmetry)
    """
    # Compare knee angles
    left_knee_angle = calculate_knee_angle(keypoints, takeoff_frame, 'left')
    right_knee_angle = calculate_knee_angle(keypoints, takeoff_frame, 'right')
    
    # Calculate similarity (1 - normalized difference)
    angle_diff = abs(left_knee_angle - right_knee_angle)
    max_diff = 90  # Maximum expected difference
    
    symmetry = 1.0 - min(angle_diff / max_diff, 1.0)
    
    return symmetry


def calculate_maximum_hip_height(keypoints: np.ndarray, takeoff_frame: int, landing_frame: int) -> float:
    """
    Calculate maximum hip height during flight phase.
    
    Args:
        keypoints: Normalized keypoints array
        takeoff_frame: Takeoff frame index
        landing_frame: Landing frame index
        
    Returns:
        Maximum height in normalized units
    """
    left_hip_idx = config.COCO_KEYPOINTS['left_hip']
    right_hip_idx = config.COCO_KEYPOINTS['right_hip']
    
    # Get hip y-coordinates during flight
    hip_y = (keypoints[takeoff_frame:landing_frame+1, left_hip_idx, 1] + 
             keypoints[takeoff_frame:landing_frame+1, right_hip_idx, 1]) / 2
    
    # Maximum height (minimum y if image coords)
    max_height = np.max(hip_y) if np.mean(hip_y) < 0 else np.min(hip_y)
    takeoff_height = (keypoints[takeoff_frame, left_hip_idx, 1] + 
                      keypoints[takeoff_frame, right_hip_idx, 1]) / 2
    
    # Relative height gain
    height_gain = abs(max_height - takeoff_height)
    
    return height_gain


def extract_all_features(keypoints: np.ndarray, fps: float, sport: str = 'long_jump') -> Dict[str, float]:
    """
    Master function to extract all biomechanical features.
    
    Args:
        keypoints: Raw keypoints array (num_frames, 17, 3) in COCO format
        fps: Video frames per second
        sport: 'long_jump' or 'high_jump'
        
    Returns:
        Dictionary with all extracted features
    """
    # Step 1: Normalize keypoints
    normalized_kp = normalize_keypoints(keypoints)
    
    # Step 2: Calculate velocities
    vx, vy = calculate_velocities(normalized_kp, fps)
    
    # Step 3: Detect takeoff and landing
    takeoff_frame, landing_frame = detect_takeoff_landing_frames(vy)
    
    # Step 4: Calculate approach speed (average horizontal velocity before takeoff)
    if takeoff_frame > 0:
        approach_speed = np.mean(np.abs(vx[:takeoff_frame]))
    else:
        approach_speed = np.mean(np.abs(vx))
    
    # Step 5: Calculate takeoff angle
    vx_takeoff = vx[takeoff_frame]
    vy_takeoff = vy[takeoff_frame]
    takeoff_angle = calculate_takeoff_angle(vx_takeoff, vy_takeoff)
    
    # Step 6: Calculate air time
    air_time = calculate_air_time(takeoff_frame, landing_frame, fps)
    
    # Step 7: Calculate maximum jump height
    jump_height = calculate_maximum_hip_height(normalized_kp, takeoff_frame, landing_frame)
    
    # Step 8: Calculate knee angle at takeoff (use left leg)
    knee_angle = calculate_knee_angle(normalized_kp, takeoff_frame, 'left')
    
    # Step 9: Calculate torso angle at takeoff
    torso_angle = calculate_torso_angle(normalized_kp, takeoff_frame)
    
    # Step 10: Calculate symmetry score
    symmetry_score = calculate_symmetry_score(normalized_kp, takeoff_frame)
    
    # Return feature dictionary
    features = {
        'approach_speed': approach_speed,
        'takeoff_angle': takeoff_angle,
        'jump_height': jump_height,
        'air_time': air_time,
        'knee_angle': knee_angle,
        'torso_angle': torso_angle,
        'symmetry_score': symmetry_score,
        # Additional metadata
        '_takeoff_frame': takeoff_frame,
        '_landing_frame': landing_frame
    }
    
    return features


def features_to_array(features: Dict[str, float]) -> np.ndarray:
    """
    Convert feature dictionary to ordered numpy array for ML input.
    
    Args:
        features: Feature dictionary from extract_all_features()
        
    Returns:
        Numpy array of features in correct order
    """
    return np.array([
        features['approach_speed'],
        features['takeoff_angle'],
        features['jump_height'],
        features['air_time'],
        features['knee_angle'],
        features['torso_angle'],
        features['symmetry_score']
    ])
