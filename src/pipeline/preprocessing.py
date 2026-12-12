"""
Preprocessing pipeline for 3D pose sequences.

- Normalize skeletons relative to hip joint
- Scale by torso length
- Savitzky-Golay temporal smoothing
- Interpolate missing joints
- Segment motion phases (run-up, takeoff, flight, landing)
- Detect takeoff frame
"""
import numpy as np
from scipy.signal import savgol_filter
from typing import Dict, List, Tuple, Optional
import logging

from . import config

logger = logging.getLogger(__name__)


def normalize_skeleton(poses: np.ndarray) -> np.ndarray:
    """
    Center skeleton at hip joint and scale by torso length.

    Args:
        poses: (T, J, 3) array of joint positions

    Returns:
        Normalized poses (T, J, 3) centered at hip, scaled by torso length
    """
    T, J, C = poses.shape
    normalized = poses.copy()

    for t in range(T):
        # Center at hip
        hip = normalized[t, config.HIP_INDEX].copy()
        normalized[t] -= hip

        # Scale by torso length (hip to neck/thorax)
        torso_vec = normalized[t, config.THORAX_INDEX] - normalized[t, config.HIP_INDEX]
        torso_len = np.linalg.norm(torso_vec)
        if torso_len > 0.01:  # Avoid division by near-zero
            normalized[t] /= torso_len

    return normalized


def temporal_smooth(poses: np.ndarray, window: int = None,
                    polyorder: int = None) -> np.ndarray:
    """
    Apply Savitzky-Golay smoothing along the temporal axis.

    Args:
        poses: (T, J, 3) joint positions
        window: Filter window length (must be odd)
        polyorder: Polynomial order

    Returns:
        Smoothed poses (T, J, 3)
    """
    if window is None:
        window = config.SAVGOL_WINDOW
    if polyorder is None:
        polyorder = config.SAVGOL_POLYORDER

    T = poses.shape[0]
    if T < window:
        window = max(3, T if T % 2 == 1 else T - 1)
    if polyorder >= window:
        polyorder = window - 1

    smoothed = poses.copy()
    J, C = poses.shape[1], poses.shape[2]

    for j in range(J):
        for c in range(C):
            signal = poses[:, j, c]
            if np.any(np.isnan(signal)):
                continue
            try:
                smoothed[:, j, c] = savgol_filter(signal, window, polyorder)
            except Exception:
                pass  # Keep original if filter fails

    return smoothed


def interpolate_missing(poses: np.ndarray) -> np.ndarray:
    """
    Fill missing joints (NaN or zero) via linear interpolation.

    Args:
        poses: (T, J, 3) joint positions with possible NaN/zero entries

    Returns:
        Poses with missing joints interpolated
    """
    result = poses.copy()
    T, J, C = result.shape

    for j in range(J):
        for c in range(C):
            signal = result[:, j, c]

            # Treat exact zeros as missing (all 3 coords = 0)
            is_missing = np.isnan(signal)
            if not np.any(is_missing):
                # Check for zero-joints (all coords = 0)
                joint_norms = np.linalg.norm(result[:, j, :], axis=1)
                zero_mask = joint_norms < 1e-8
                if np.all(zero_mask) or not np.any(zero_mask):
                    continue
                is_missing = zero_mask

            valid_idx = np.where(~is_missing)[0]
            missing_idx = np.where(is_missing)[0]

            if len(valid_idx) < 2:
                continue

            # Linear interpolation
            result[missing_idx, j, c] = np.interp(
                missing_idx, valid_idx, signal[valid_idx]
            )

    return result


def detect_takeoff(poses: np.ndarray, fps: float = None) -> int:
    """
    Detect the takeoff frame using vertical acceleration spike
    and foot contact loss.

    Strategy:
    1. Compute vertical (Y) acceleration of COM
    2. Compute average ankle height
    3. Takeoff = frame where both vertical accel peaks AND ankles leave ground

    Args:
        poses: (T, J, 3) normalized joint positions
        fps: Frames per second

    Returns:
        Takeoff frame index
    """
    if fps is None:
        fps = config.DEFAULT_FPS
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    T = poses.shape[0]
    if T < 5:
        return T // 3

    dt = 1.0 / fps

    # COM vertical position (Y axis)
    com_y = np.mean(poses[:, config.COM_JOINT_INDICES, 1], axis=1)

    # Vertical velocity and acceleration
    vel_y = np.gradient(com_y, dt)
    acc_y = np.gradient(vel_y, dt)

    # Average ankle height
    ankle_y = (poses[:, config.LEFT_ANKLE_INDEX, 1] +
               poses[:, config.RIGHT_ANKLE_INDEX, 1]) / 2.0

    # Ankle velocity (upward movement = leaving ground)
    ankle_vel = np.gradient(ankle_y, dt)

    # Score each frame: high vertical acceleration + ankle leaving ground
    # Only consider frames in the expected takeoff region (20-60% of sequence)
    start_search = max(2, int(T * 0.15))
    end_search = min(T - 3, int(T * 0.65))

    if start_search >= end_search:
        return T // 3

    # Combine signals
    acc_score = acc_y[start_search:end_search]
    ankle_score = ankle_vel[start_search:end_search]

    # Normalize each signal
    acc_range = np.ptp(acc_score) + 1e-8
    ankle_range = np.ptp(ankle_score) + 1e-8
    combined = (acc_score / acc_range) + (ankle_score / ankle_range)

    takeoff_local = np.argmax(combined)
    takeoff_frame = start_search + takeoff_local

    return int(takeoff_frame)


def segment_phases(poses: np.ndarray, fps: float = None,
                   takeoff_frame: Optional[int] = None
                   ) -> Dict[str, Tuple[int, int]]:
    """
    Segment motion into run-up, takeoff, flight, and landing phases.

    Args:
        poses: (T, J, 3) joint positions
        fps: Frames per second
        takeoff_frame: Pre-detected takeoff frame (auto-detected if None)

    Returns:
        Dict mapping phase name to (start_frame, end_frame) tuple
    """
    if fps is None:
        fps = config.DEFAULT_FPS
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    T = poses.shape[0]

    if takeoff_frame is None:
        takeoff_frame = detect_takeoff(poses, fps)

    dt = 1.0 / fps

    # COM vertical position for flight detection
    com_y = np.mean(poses[:, config.COM_JOINT_INDICES, 1], axis=1)

    # Flight phase: after takeoff, while COM is above starting height
    takeoff_height = com_y[takeoff_frame]
    flight_end = takeoff_frame

    for t in range(takeoff_frame + 1, T):
        if com_y[t] < takeoff_height * 0.5:  # Descended significantly
            flight_end = t
            break
    else:
        flight_end = min(T - 1, int(T * 0.85))

    # Takeoff phase: small window around takeoff frame
    takeoff_window = max(2, int(fps * 0.1))  # ~100ms
    takeoff_start = max(0, takeoff_frame - takeoff_window)

    phases = {
        "run_up": (0, takeoff_start),
        "takeoff": (takeoff_start, min(takeoff_frame + takeoff_window, T)),
        "flight": (takeoff_frame + takeoff_window, flight_end),
        "landing": (flight_end, T),
    }

    return phases


def pad_or_truncate(poses: np.ndarray, target_len: int = None) -> np.ndarray:
    """
    Pad (with edge replication) or truncate sequence to fixed length.

    Args:
        poses: (T, J, 3) joint positions
        target_len: Target sequence length

    Returns:
        (target_len, J, 3) poses
    """
    if target_len is None:
        target_len = config.SEQ_LEN

    T = poses.shape[0]

    if T == target_len:
        return poses
    elif T > target_len:
        # Center-crop
        start = (T - target_len) // 2
        return poses[start:start + target_len]
    else:
        # Pad with edge replication
        pad_before = (target_len - T) // 2
        pad_after = target_len - T - pad_before
        return np.pad(poses, ((pad_before, pad_after), (0, 0), (0, 0)),
                      mode='edge')


def preprocess_pipeline(poses: np.ndarray, fps: float = None) -> Dict:
    """
    Full preprocessing pipeline for a single sequence.

    Args:
        poses: (T, J, 3) raw joint positions
        fps: Frames per second

    Returns:
        Dict with:
            "poses": preprocessed (SEQ_LEN, J, 3) poses
            "poses_raw": original normalized poses (variable length)
            "takeoff_frame": detected takeoff frame index
            "phases": phase boundaries dict
    """
    if fps is None:
        fps = config.DEFAULT_FPS
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    # 1. Handle missing joints
    poses = interpolate_missing(poses)

    # 2. Normalize (hip-center + scale)
    poses = normalize_skeleton(poses)

    # 3. Temporal smoothing
    poses = temporal_smooth(poses)

    # 4. Detect takeoff
    takeoff = detect_takeoff(poses, fps)

    # 5. Segment phases
    phases = segment_phases(poses, fps, takeoff)

    # 6. Pad/truncate to fixed length
    poses_fixed = pad_or_truncate(poses)

    return {
        "poses": poses_fixed,
        "poses_raw": poses,
        "takeoff_frame": takeoff,
        "phases": phases,
    }
