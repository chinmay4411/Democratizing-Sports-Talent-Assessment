"""
Utility functions for sports biomechanics analysis.
"""
import numpy as np
from typing import Tuple, List, Dict


def calculate_angle(point_a: np.ndarray, point_b: np.ndarray, point_c: np.ndarray) -> float:
    """
    Calculate angle ABC using dot product formula.
    
    Args:
        point_a: First point coordinates [x, y, z]
        point_b: Vertex point coordinates [x, y, z]
        point_c: Third point coordinates [x, y, z]
    
    Returns:
        Angle in degrees (0-180)
    
    Example:
        >>> hip = np.array([0.5, 0.6, 0.0])
        >>> knee = np.array([0.5, 0.4, 0.0])
        >>> ankle = np.array([0.5, 0.2, 0.0])
        >>> angle = calculate_angle(hip, knee, ankle)
        >>> print(f"Knee angle: {angle:.1f}°")
    """
    # Create vectors BA and BC
    ba = point_a - point_b
    bc = point_c - point_b
    
    # Calculate cosine of angle using dot product
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-12:
        return 0.0
    cosine = np.dot(ba, bc) / denom
    
    # Clip to valid range to avoid numerical errors
    cosine = np.clip(cosine, -1.0, 1.0)
    
    # Convert to degrees
    angle = np.degrees(np.arccos(cosine))
    
    return angle


def calculate_velocity(point1: np.ndarray, point2: np.ndarray, time_delta: float) -> float:
    """
    Calculate velocity between two points.
    
    Args:
        point1: Starting position [x, y, z]
        point2: Ending position [x, y, z]
        time_delta: Time between points (seconds)
    
    Returns:
        Velocity magnitude (units per second)
    """
    displacement = np.linalg.norm(point2 - point1)
    velocity = displacement / (time_delta + 1e-8)
    return velocity


def get_center_of_mass(landmarks: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Calculate center of mass from key body landmarks.
    
    Args:
        landmarks: Dictionary of landmark names to [x, y, z] coordinates
    
    Returns:
        COM coordinates [x, y, z]
    """
    # Key landmarks for COM approximation
    key_points = ['left_hip', 'right_hip', 'left_shoulder', 'right_shoulder']
    
    points = []
    for name in key_points:
        val = landmarks.get(name)
        if val is not None:
            points.append(val)
    
    if not points:
        return np.array([0.0, 0.0, 0.0])
    
    # Average position
    com = np.mean(points, axis=0)
    return com


def smooth_trajectory(values: List[float], window_size: int = 5) -> np.ndarray:
    """
    Apply moving average smoothing to reduce noise.
    
    Args:
        values: List of values to smooth
        window_size: Size of smoothing window
    
    Returns:
        Smoothed values as numpy array
    """
    if len(values) < window_size:
        return np.array(values)
    
    smoothed = np.convolve(values, np.ones(window_size)/window_size, mode='valid')
    
    # Pad to original length
    padding = len(values) - len(smoothed)
    if padding > 0:
        smoothed = np.pad(smoothed, (padding//2, padding - padding//2), mode='edge')
    
    return smoothed


def pixel_to_meters(pixel_distance: float, reference_height_pixels: float, 
                    reference_height_meters: float = 1.75) -> float:
    """
    Convert pixel measurements to meters using a reference.
    
    Args:
        pixel_distance: Distance in pixels
        reference_height_pixels: Known height in pixels (e.g., athlete height)
        reference_height_meters: Actual height in meters
    
    Returns:
        Distance in meters
    """
    scale = reference_height_meters / (reference_height_pixels + 1e-8)
    return pixel_distance * scale


def detect_ground_contact(ankle_y_positions: List[float], threshold: float = 0.1) -> List[int]:
    """
    Detect frames where athlete is in contact with ground.
    
    Args:
        ankle_y_positions: Y-coordinates of ankle over time (normalized 0-1)
        threshold: Maximum height to consider as ground contact
    
    Returns:
        List of frame indices with ground contact
    """
    ground_frames = [i for i, y in enumerate(ankle_y_positions) if y > (1 - threshold)]
    return ground_frames


def calculate_curvature(points: List[np.ndarray]) -> float:
    """
    Calculate path curvature from sequence of points.
    
    Args:
        points: List of [x, y] coordinates along path
    
    Returns:
        Curvature measure (0 = straight, higher = more curved)
    """
    if len(points) < 3:
        return 0.0
    
    points = np.array(points)
    
    # Calculate total path length
    segments = np.diff(points, axis=0)
    path_length = np.sum(np.linalg.norm(segments, axis=1))
    
    # Calculate straight-line distance
    straight_distance = np.linalg.norm(points[-1] - points[0])
    
    # Curvature metric: ratio of path to straight distance
    curvature = (path_length / (straight_distance + 1e-8)) - 1.0
    
    return curvature
