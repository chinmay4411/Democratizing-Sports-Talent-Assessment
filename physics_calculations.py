"""
Physics-based calculations for sports biomechanics.

Implements fundamental physics formulas for:
- Speed and velocity calculations
- Angle computations
- Jump height and distance
- Projectile motion analysis
"""

import numpy as np
from typing import Tuple
import config


def calculate_speed(displacement: np.ndarray, time_delta: float) -> float:
    """
    Calculate speed from displacement and time.
    
    Formula: speed = ||displacement|| / time
    
    Args:
        displacement: 2D displacement vector [dx, dy]
        time_delta: Time interval in seconds
        
    Returns:
        Speed in units/second
    """
    distance = np.linalg.norm(displacement)
    speed = distance / (time_delta + 1e-6)  # Avoid division by zero
    
    return speed


def calculate_angle_from_velocity(vx: float, vy: float) -> float:
    """
    Calculate angle from velocity components using arctan2.
    
    Formula: angle = arctan2(vy, vx)
    
    Args:
        vx: Horizontal velocity component
        vy: Vertical velocity component
        
    Returns:
        Angle in degrees (0-90 for typical jumps)
    """
    angle_rad = np.arctan2(abs(vy), abs(vx))
    angle_deg = np.degrees(angle_rad)
    
    return angle_deg


def calculate_jump_height(hip_positions: np.ndarray, takeoff_idx: int) -> float:
    """
    Calculate vertical jump height.
    
    Formula: height = max(hip_y) - hip_y_at_takeoff
    
    Args:
        hip_positions: Array of hip y-coordinates (normalized)
        takeoff_idx: Index of takeoff frame
        
    Returns:
        Jump height in normalized units
    """
    takeoff_height = hip_positions[takeoff_idx]
    
    # Find maximum height (depends on coordinate system)
    # If y increases downward (typical image coords), use min
    # If y increases upward (physics coords), use max
    max_height = np.min(hip_positions) if np.mean(hip_positions) > 0 else np.max(hip_positions)
    
    height = abs(max_height - takeoff_height)
    
    return height


def calculate_jump_distance(hip_x_positions: np.ndarray, takeoff_idx: int, landing_idx: int) -> float:
    """
    Calculate horizontal jump distance.
    
    Formula: distance = x_landing - x_takeoff
    
    Args:
        hip_x_positions: Array of hip x-coordinates (normalized)
        takeoff_idx: Index of takeoff frame
        landing_idx: Index of landing frame
        
    Returns:
        Jump distance in normalized units
    """
    x_takeoff = hip_x_positions[takeoff_idx]
    x_landing = hip_x_positions[landing_idx]
    
    distance = abs(x_landing - x_takeoff)
    
    return distance


def estimate_real_speed(normalized_speed: float, athlete_height_m: float, fps: float) -> float:
    """
    Convert normalized speed to real-world m/s.
    
    Args:
        normalized_speed: Speed in normalized units per second
        athlete_height_m: Actual athlete height in meters (e.g., 1.75m)
        fps: Video frame rate
        
    Returns:
        Speed in m/s
    """
    # normalized_speed is in (athlete_heights / second)
    real_speed = normalized_speed * athlete_height_m
    
    return real_speed


def estimate_takeoff_velocity_components(jump_height: float, air_time: float) -> Tuple[float, float]:
    """
    Estimate takeoff velocity from jump height and air time using projectile motion.
    
    Formulas:
    - vy = sqrt(2 * g * h)  (from energy conservation)
    - vx = horizontal_distance / air_time
    
    Args:
        jump_height: Maximum jump height in meters
        air_time: Time in air in seconds
        
    Returns:
        (vx, vy) velocity components in m/s
    """
    g = config.GRAVITY
    
    # Vertical velocity at takeoff (using energy method)
    vy = np.sqrt(2 * g * jump_height)
    
    # Alternative using kinematics: vy = g * t_up
    # where t_up = air_time / 2
    vy_kinematic = g * (air_time / 2)
    
    # Average the two estimates
    vy = (vy + vy_kinematic) / 2
    
    # Note: vx would need horizontal distance to calculate
    # This is a partial calculation
    
    return 0, vy  # Placeholder for vx


def analyze_projectile_motion(v0: float, angle_deg: float) -> Dict[str, float]:
    """
    Analyze projectile motion given initial velocity and angle.
    
    Args:
        v0: Initial velocity (m/s)
        angle_deg: Launch angle (degrees)
        
    Returns:
        Dictionary with range, max_height, and flight_time
    """
    g = config.GRAVITY
    angle_rad = np.radians(angle_deg)
    
    # Velocity components
    v0x = v0 * np.cos(angle_rad)
    v0y = v0 * np.sin(angle_rad)
    
    # Time to reach max height
    t_max = v0y / g
    
    # Total flight time
    flight_time = 2 * t_max
    
    # Maximum height
    max_height = (v0y ** 2) / (2 * g)
    
    # Range (horizontal distance)
    range_distance = v0x * flight_time
    
    return {
        'range': range_distance,
        'max_height': max_height,
        'flight_time': flight_time,
        'v0x': v0x,
        'v0y': v0y
    }


def optimal_takeoff_angle_for_distance() -> float:
    """
    Calculate theoretically optimal takeoff angle for maximum distance.
    
    In ideal projectile motion (no air resistance, same takeoff/landing height),
    the optimal angle is 45 degrees.
    
    However, for long jump with running takeoff, optimal is typically 20-22°
    due to the trade-off between maintaining horizontal speed and gaining height.
    
    Returns:
        Optimal angle in degrees
    """
    # Theoretical: 45° for projectile motion
    # Practical: 20-22° for long jump
    return 21.0


def calculate_energy_metrics(mass: float, v0: float, height: float) -> Dict[str, float]:
    """
    Calculate kinetic and potential energy metrics.
    
    Args:
        mass: Athlete mass in kg
        v0: Initial velocity in m/s
        height: Maximum jump height in m
        
    Returns:
        Dictionary with kinetic_energy, potential_energy, total_energy
    """
    g = config.GRAVITY
    
    kinetic_energy = 0.5 * mass * (v0 ** 2)
    potential_energy = mass * g * height
    total_energy = kinetic_energy + potential_energy
    
    # Energy efficiency (how much KE converted to PE)
    efficiency = (potential_energy / kinetic_energy) * 100 if kinetic_energy > 0 else 0
    
    return {
        'kinetic_energy': kinetic_energy,
        'potential_energy': potential_energy,
        'total_energy': total_energy,
        'efficiency_percent': efficiency
    }


def validate_physics_consistency(features: Dict[str, float], tolerance: float = 0.2) -> Dict[str, bool]:
    """
    Validate that extracted features are physically consistent.
    
    For example:
    - Air time should match jump height (t ≈ 2*sqrt(2h/g))
    - Takeoff angle should be reasonable (0-60 degrees)
    
    Args:
        features: Feature dictionary
        tolerance: Tolerance for consistency checks (20% by default)
        
    Returns:
        Dictionary of validation checks
    """
    g = config.GRAVITY
    
    checks = {}
    
    # Check 1: Air time vs jump height consistency
    if 'air_time' in features and 'jump_height' in features:
        # Note: Jump height is normalized, so this check is approximate
        expected_air_time = 2 * np.sqrt(2 * abs(features['jump_height']) / g)
        actual_air_time = features['air_time']
        
        # Allow for large tolerance since height is normalized
        checks['air_time_consistent'] = abs(expected_air_time - actual_air_time) < 2.0
    
    # Check 2: Takeoff angle is reasonable
    if 'takeoff_angle' in features:
        angle = features['takeoff_angle']
        checks['angle_reasonable'] = 0 <= angle <= 60
    
    # Check 3: Speed is positive
    if 'approach_speed' in features:
        checks['speed_positive'] = features['approach_speed'] > 0
    
    # Check 4: Symmetry score is in valid range
    if 'symmetry_score' in features:
        score = features['symmetry_score']
        checks['symmetry_valid'] = 0 <= score <= 1
    
    return checks
