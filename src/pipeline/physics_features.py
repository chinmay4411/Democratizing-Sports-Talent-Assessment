"""
Physics-based feature engineering for 3D pose sequences.

Computes velocity, speed, acceleration, flight angle, distance traveled,
center-of-mass trajectory, knee angle, hip extension, arm swing velocity.
"""
import numpy as np
from typing import Dict, Optional
import logging

from . import config

logger = logging.getLogger(__name__)


def compute_velocity(poses: np.ndarray, fps: float = None) -> np.ndarray:
    """
    Per-joint velocity: V = Δposition / Δtime.

    Args:
        poses: (T, J, 3) joint positions
        fps: Frames per second

    Returns:
        (T-1, J, 3) velocity vectors
    """
    if fps is None:
        fps = config.DEFAULT_FPS
    dt = 1.0 / fps
    return np.diff(poses, axis=0) / dt


def compute_speed(velocity: np.ndarray) -> np.ndarray:
    """
    Per-joint speed: ||V|| = sqrt(Vx² + Vy² + Vz²).

    Args:
        velocity: (T-1, J, 3) velocity vectors

    Returns:
        (T-1, J) speed magnitudes
    """
    return np.linalg.norm(velocity, axis=2)


def compute_acceleration(velocity: np.ndarray, fps: float = None) -> np.ndarray:
    """
    Per-joint acceleration: A = ΔV / Δt.

    Args:
        velocity: (T-1, J, 3) velocity vectors
        fps: Frames per second

    Returns:
        (T-2, J, 3) acceleration vectors
    """
    if fps is None:
        fps = config.DEFAULT_FPS
    dt = 1.0 / fps
    return np.diff(velocity, axis=0) / dt


def compute_com_trajectory(poses: np.ndarray) -> np.ndarray:
    """
    Center-of-mass trajectory approximated from hip, spine, shoulders.

    Args:
        poses: (T, J, 3) joint positions

    Returns:
        (T, 3) COM positions
    """
    com_joints = poses[:, config.COM_JOINT_INDICES, :]
    return np.mean(com_joints, axis=1)


def compute_flight_angle(velocity: np.ndarray, takeoff_frame: int) -> float:
    """
    Flight angle = arctan(Vy / Vx) at takeoff for COM.

    Args:
        velocity: (T-1, J, 3) velocity vectors
        takeoff_frame: Index of takeoff frame

    Returns:
        Flight angle in degrees
    """
    # Ensure valid index
    idx = min(takeoff_frame, velocity.shape[0] - 1)
    idx = max(0, idx)

    # COM velocity at takeoff (average over COM joints)
    com_vel = np.mean(velocity[idx, config.COM_JOINT_INDICES, :], axis=0)

    vx = com_vel[0]  # Forward
    vy = com_vel[1]  # Vertical

    angle_rad = np.arctan2(vy, vx + 1e-8)
    angle_deg = float(np.degrees(angle_rad))

    return angle_deg


def compute_distance(poses: np.ndarray) -> float:
    """
    Distance traveled: total COM displacement from start to end.

    Args:
        poses: (T, J, 3) joint positions

    Returns:
        Distance in the same units as input (meters if calibrated)
    """
    com = compute_com_trajectory(poses)
    displacement = com[-1] - com[0]
    # Horizontal distance (XZ plane)
    horizontal_dist = np.sqrt(displacement[0] ** 2 + displacement[2] ** 2)
    return float(horizontal_dist)


def compute_peak_speed(poses: np.ndarray, fps: float = None) -> float:
    """
    Peak COM speed during the sequence.

    Args:
        poses: (T, J, 3) joint positions
        fps: Frames per second

    Returns:
        Peak speed value
    """
    if fps is None:
        fps = config.DEFAULT_FPS
    com = compute_com_trajectory(poses)
    vel = np.diff(com, axis=0) * fps
    speeds = np.linalg.norm(vel, axis=1)
    return float(np.max(speeds)) if len(speeds) > 0 else 0.0


def compute_knee_angle(poses: np.ndarray, frame: int = -1) -> float:
    """
    Knee flexion angle at a specific frame (average of both knees).

    Args:
        poses: (T, J, 3) joint positions
        frame: Frame index (-1 for last frame)

    Returns:
        Knee angle in degrees
    """
    if frame < 0:
        frame = poses.shape[0] + frame

    # Left knee angle (hip-knee-ankle)
    left_angle = _angle_3pts(
        poses[frame, config.LEFT_HIP_INDEX],
        poses[frame, config.LEFT_KNEE_INDEX],
        poses[frame, config.LEFT_ANKLE_INDEX]
    )

    # Right knee angle
    right_angle = _angle_3pts(
        poses[frame, config.RIGHT_HIP_INDEX],
        poses[frame, config.RIGHT_KNEE_INDEX],
        poses[frame, config.RIGHT_ANKLE_INDEX]
    )

    return float((left_angle + right_angle) / 2.0)


def compute_hip_extension(poses: np.ndarray, frame: int = -1) -> float:
    """
    Hip extension angle at a specific frame.

    Args:
        poses: (T, J, 3) joint positions
        frame: Frame index

    Returns:
        Hip extension angle in degrees
    """
    if frame < 0:
        frame = poses.shape[0] + frame

    # Left hip extension (spine-hip-knee)
    left_ext = _angle_3pts(
        poses[frame, config.SPINE_INDEX],
        poses[frame, config.LEFT_HIP_INDEX],
        poses[frame, config.LEFT_KNEE_INDEX]
    )

    # Right hip extension
    right_ext = _angle_3pts(
        poses[frame, config.SPINE_INDEX],
        poses[frame, config.RIGHT_HIP_INDEX],
        poses[frame, config.RIGHT_KNEE_INDEX]
    )

    return float((left_ext + right_ext) / 2.0)


def compute_arm_swing_velocity(poses: np.ndarray, fps: float = None) -> float:
    """
    Peak arm swing velocity (average of both wrists).

    Args:
        poses: (T, J, 3) joint positions
        fps: Frames per second

    Returns:
        Peak arm swing speed
    """
    if fps is None:
        fps = config.DEFAULT_FPS
    dt = 1.0 / fps

    left_vel = np.linalg.norm(np.diff(poses[:, config.LEFT_WRIST_INDEX], axis=0), axis=1) / dt
    right_vel = np.linalg.norm(np.diff(poses[:, config.RIGHT_WRIST_INDEX], axis=0), axis=1) / dt

    avg_vel = (left_vel + right_vel) / 2.0
    return float(np.max(avg_vel)) if len(avg_vel) > 0 else 0.0


def compute_acceleration_efficiency(poses: np.ndarray, fps: float = None,
                                      takeoff_frame: int = 0) -> float:
    """
    Acceleration efficiency: ratio of launch speed to peak acceleration.

    Args:
        poses: (T, J, 3) joint positions
        fps: Frames per second
        takeoff_frame: Takeoff frame index

    Returns:
        Efficiency ratio (higher is better)
    """
    if fps is None:
        fps = config.DEFAULT_FPS

    com = compute_com_trajectory(poses)
    vel = np.diff(com, axis=0) * fps
    speeds = np.linalg.norm(vel, axis=1)

    # Launch speed (at takeoff)
    tk_idx = min(takeoff_frame, len(speeds) - 1)
    tk_idx = max(0, tk_idx)
    launch_speed = speeds[tk_idx]

    # Peak acceleration
    if len(vel) > 1:
        acc = np.diff(vel, axis=0) * fps
        acc_mag = np.linalg.norm(acc, axis=1)
        peak_acc = np.max(acc_mag)
    else:
        peak_acc = 1.0

    return float(launch_speed / (peak_acc + 1e-8))


def extract_all_features(poses: np.ndarray, fps: float = None,
                          takeoff_frame: int = 0) -> np.ndarray:
    """
    Extract complete physics feature vector for one sequence.

    Returns feature vector of length PHYSICS_FEATURE_DIM (15):
        [0] distance_traveled
        [1] peak_com_speed
        [2] mean_com_speed
        [3] flight_angle (degrees)
        [4] takeoff_knee_angle
        [5] takeoff_hip_extension
        [6] peak_arm_swing_velocity
        [7] max_com_height
        [8] acceleration_efficiency
        [9] mean_vertical_velocity
        [10] peak_vertical_velocity
        [11] horizontal_speed_at_takeoff
        [12] vertical_speed_at_takeoff
        [13] approach_speed (before takeoff)
        [14] landing_deceleration
    """
    if fps is None:
        fps = config.DEFAULT_FPS

    features = np.zeros(config.PHYSICS_FEATURE_DIM, dtype=np.float32)

    try:
        vel = compute_velocity(poses, fps)
        speed_per_joint = compute_speed(vel)
        com = compute_com_trajectory(poses)
        com_vel = np.diff(com, axis=0) * fps
        com_speeds = np.linalg.norm(com_vel, axis=1)

        # [0] Distance traveled
        features[0] = compute_distance(poses)

        # [1] Peak COM speed
        features[1] = float(np.max(com_speeds)) if len(com_speeds) > 0 else 0.0

        # [2] Mean COM speed
        features[2] = float(np.mean(com_speeds)) if len(com_speeds) > 0 else 0.0

        # [3] Flight angle
        features[3] = compute_flight_angle(vel, takeoff_frame)

        # [4] Knee angle at takeoff
        tk = min(takeoff_frame, poses.shape[0] - 1)
        features[4] = compute_knee_angle(poses, tk)

        # [5] Hip extension at takeoff
        features[5] = compute_hip_extension(poses, tk)

        # [6] Peak arm swing velocity
        features[6] = compute_arm_swing_velocity(poses, fps)

        # [7] Max COM height (Y axis)
        features[7] = float(np.max(com[:, 1]))

        # [8] Acceleration efficiency
        features[8] = compute_acceleration_efficiency(poses, fps, takeoff_frame)

        # [9] Mean vertical velocity
        features[9] = float(np.mean(com_vel[:, 1])) if len(com_vel) > 0 else 0.0

        # [10] Peak vertical velocity
        features[10] = float(np.max(com_vel[:, 1])) if len(com_vel) > 0 else 0.0

        # COM velocity at takeoff
        tk_vel_idx = min(takeoff_frame, len(com_vel) - 1)
        tk_vel_idx = max(0, tk_vel_idx)
        if len(com_vel) > 0:
            # [11] Horizontal speed at takeoff
            features[11] = float(np.sqrt(com_vel[tk_vel_idx, 0]**2 +
                                          com_vel[tk_vel_idx, 2]**2))
            # [12] Vertical speed at takeoff
            features[12] = float(com_vel[tk_vel_idx, 1])

        # [13] Approach speed (mean before takeoff)
        if takeoff_frame > 1 and len(com_speeds) > 0:
            approach_end = min(takeoff_frame, len(com_speeds))
            features[13] = float(np.mean(com_speeds[:approach_end]))

        # [14] Landing deceleration (speed drop after flight)
        if len(com_speeds) > 5:
            last_quarter = com_speeds[int(len(com_speeds) * 0.75):]
            features[14] = float(np.max(com_speeds) - np.mean(last_quarter))

    except Exception as e:
        logger.warning(f"Feature extraction error: {e}")

    # Replace any NaN/Inf
    features = np.nan_to_num(features, nan=0.0, posinf=100.0, neginf=-100.0)
    return features


def _angle_3pts(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at vertex b formed by points a-b-c, in degrees."""
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))
