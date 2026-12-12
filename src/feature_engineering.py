"""
Biomechanical feature extraction for Long Jump and High Jump analysis.
"""
import numpy as np
import json
from typing import List, Dict, Tuple
from pathlib import Path
try:
    from src.logger import get_logger
    from src.utils import (
        calculate_angle, calculate_velocity, get_center_of_mass,
        smooth_trajectory, detect_ground_contact, calculate_curvature
    )
except ImportError:
    from logger import get_logger
    from utils import (
        calculate_angle, calculate_velocity, get_center_of_mass,
        smooth_trajectory, detect_ground_contact, calculate_curvature
    )

logger = get_logger(__name__)


class BiomechanicalFeatureExtractor:
    """Extract sport-specific biomechanical features from pose keypoints."""
    
    def __init__(self, fps: float = 30.0):
        """
        Initialize feature extractor.
        
        Args:
            fps: Video frames per second (must be > 0)
        """
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"fps must be a positive finite number, got {fps}")
        self.fps = float(fps)
        self.frame_time = 1.0 / self.fps
    
    def extract_long_jump_features(self, keypoints_data: List[Dict]) -> np.ndarray:
        """
        Extract Long Jump biomechanical features.
        
        Features:
            1. Takeoff angle (degrees)
            2. Horizontal velocity (normalized units/s)
            3. Flight time (seconds)
            4. Knee power index (0-1)
            5. COM max height (normalized)
            6. Landing stability (variance measure)
        
        Args:
            keypoints_data: List of frame data with landmarks
        
        Returns:
            Feature vector [6 elements]
        """
        if len(keypoints_data) < 5:
            logger.warning("Insufficient frames for analysis")
            return np.zeros(6)
        
        # Extract key trajectories
        hip_trajectory = []
        knee_angles = []
        ankle_y_positions = []
        com_trajectory = []
        
        for frame in keypoints_data:
            # Get landmark coordinates
            left_hip = self._get_landmark(frame, 'left_hip')
            right_hip = self._get_landmark(frame, 'right_hip')
            left_knee = self._get_landmark(frame, 'left_knee')
            left_ankle = self._get_landmark(frame, 'left_ankle')
            left_shoulder = self._get_landmark(frame, 'left_shoulder')
            right_shoulder = self._get_landmark(frame, 'right_shoulder')
            
            if all(x is not None for x in [left_hip, right_hip, left_knee, left_ankle]):
                # Hip center
                hip_center = (left_hip + right_hip) / 2
                hip_trajectory.append(hip_center)
                
                # Knee angle
                knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
                knee_angles.append(knee_angle)
                
                # Ankle height (for flight detection)
                ankle_y_positions.append(left_ankle[1])
                
                # Center of mass (include available non-None upper/lower body landmarks)
                landmarks_dict = {
                    'left_hip': left_hip,
                    'right_hip': right_hip,
                }
                if left_shoulder is not None:
                    landmarks_dict['left_shoulder'] = left_shoulder
                if right_shoulder is not None:
                    landmarks_dict['right_shoulder'] = right_shoulder
                com = get_center_of_mass(landmarks_dict)
                com_trajectory.append(com)
        
        # Feature 1: Takeoff Angle
        takeoff_angle = self._calculate_takeoff_angle(hip_trajectory, ankle_y_positions)
        
        # Feature 2: Horizontal Velocity
        horizontal_velocity = self._calculate_horizontal_velocity(hip_trajectory)
        
        # Feature 3: Flight Time
        flight_time = self._calculate_flight_time(ankle_y_positions)
        
        # Feature 4: Knee Power Index
        knee_power_index = self._calculate_knee_power(knee_angles)
        
        # Feature 5: COM Max Height
        com_max_height = self._calculate_max_height(com_trajectory)
        
        # Feature 6: Landing Stability
        landing_stability = self._calculate_landing_stability(com_trajectory, ankle_y_positions)
        
        features = np.array([
            takeoff_angle,
            horizontal_velocity,
            flight_time,
            knee_power_index,
            com_max_height,
            landing_stability
        ])
        
        logger.info(f"Long Jump Features: {features}")
        return features
    
    def extract_high_jump_features(self, keypoints_data: List[Dict]) -> np.ndarray:
        """
        Extract High Jump biomechanical features.
        
        Features:
            1. Takeoff angle (degrees)
            2. Vertical velocity (normalized units/s)
            3. COM peak height (normalized)
            4. Back arch angle (degrees)
            5. Arm swing speed (normalized units/s)
            6. Curve efficiency (0-1)
        
        Args:
            keypoints_data: List of frame data with landmarks
        
        Returns:
            Feature vector [6 elements]
        """
        if len(keypoints_data) < 5:
            logger.warning("Insufficient frames for analysis")
            return np.zeros(6)
        
        hip_trajectory = []
        wrist_trajectory = []
        spine_angles = []
        ankle_y_positions = []
        
        for frame in keypoints_data:
            left_hip = self._get_landmark(frame, 'left_hip')
            right_hip = self._get_landmark(frame, 'right_hip')
            left_knee = self._get_landmark(frame, 'left_knee')
            left_ankle = self._get_landmark(frame, 'left_ankle')
            left_shoulder = self._get_landmark(frame, 'left_shoulder')
            right_shoulder = self._get_landmark(frame, 'right_shoulder')
            left_wrist = self._get_landmark(frame, 'left_wrist')
            
            if all(x is not None for x in [left_hip, right_hip]) and (left_shoulder is not None or right_shoulder is not None):
                hip_center = (left_hip + right_hip) / 2
                if left_shoulder is not None and right_shoulder is not None:
                    shoulder_center = (left_shoulder + right_shoulder) / 2
                else:
                    shoulder_center = left_shoulder if left_shoulder is not None else right_shoulder
                hip_trajectory.append(hip_center)
                
                # Spine angle (for arch measurement)
                if left_knee is not None:
                    spine_angle = calculate_angle(shoulder_center, hip_center, left_knee)
                    spine_angles.append(spine_angle)
                
                # Wrist for arm swing
                if left_wrist is not None:
                    wrist_trajectory.append(left_wrist)
                
                ankle_y_positions.append(left_ankle[1] if left_ankle is not None else 0.5)
        
        # Feature 1: Takeoff Angle
        takeoff_angle = self._calculate_takeoff_angle(hip_trajectory, ankle_y_positions)
        
        # Feature 2: Vertical Velocity
        vertical_velocity = self._calculate_vertical_velocity(hip_trajectory)
        
        # Feature 3: COM Peak Height
        com_peak_height = self._calculate_max_height(hip_trajectory)
        
        # Feature 4: Back Arch Angle
        arch_angle = self._calculate_arch_angle(spine_angles)
        
        # Feature 5: Arm Swing Speed
        arm_swing_speed = self._calculate_arm_swing(wrist_trajectory)
        
        # Feature 6: Curve Efficiency
        curve_efficiency = self._calculate_curve_efficiency(hip_trajectory)
        
        features = np.array([
            takeoff_angle,
            vertical_velocity,
            com_peak_height,
            arch_angle,
            arm_swing_speed,
            curve_efficiency
        ])
        
        logger.info(f"High Jump Features: {features}")
        return features
    
    # Helper methods
    
    def _get_landmark(self, frame_data: Dict, landmark_name: str) -> np.ndarray:
        """Extract landmark coordinates from frame."""
        for lm in frame_data['landmarks']:
            if lm['name'] == landmark_name:
                return np.array([lm['x'], lm['y'], lm['z']])
        return None
    
    def _calculate_takeoff_angle(self, hip_trajectory: List[np.ndarray], 
                                  ankle_positions: List[float]) -> float:
        """Calculate takeoff projection angle."""
        if len(hip_trajectory) < 3:
            return 20.0  # Default
        
        # Find takeoff frame (last ground contact before flight)
        ground_frames = detect_ground_contact(ankle_positions, threshold=0.15)
        
        if len(ground_frames) < 2:
            return 20.0
        
        takeoff_idx = ground_frames[-1]
        
        if takeoff_idx < 2 or takeoff_idx >= len(hip_trajectory) - 1:
            return 20.0
        
        # Calculate velocity vector at takeoff
        pre_takeoff = hip_trajectory[takeoff_idx - 2]
        post_takeoff = hip_trajectory[min(takeoff_idx + 2, len(hip_trajectory) - 1)]
        
        velocity_vector = post_takeoff - pre_takeoff
        
        # Angle from horizontal
        angle = np.degrees(np.arctan2(-velocity_vector[1], abs(velocity_vector[0])))
        
        return max(0, min(90, angle))
    
    def _calculate_horizontal_velocity(self, trajectory: List[np.ndarray]) -> float:
        """Calculate average horizontal velocity."""
        if len(trajectory) < 2:
            return 0.0
        
        horizontal_displacements = []
        for i in range(1, len(trajectory)):
            dx = abs(trajectory[i][0] - trajectory[i-1][0])
            horizontal_displacements.append(dx)
        
        avg_velocity = np.mean(horizontal_displacements) * self.fps
        return float(avg_velocity)
    
    def _calculate_vertical_velocity(self, trajectory: List[np.ndarray]) -> float:
        """Calculate peak vertical velocity."""
        if len(trajectory) < 2:
            return 0.0
        
        vertical_velocities = []
        for i in range(1, len(trajectory)):
            dy = -(trajectory[i][1] - trajectory[i-1][1])  # Negative because Y increases downward
            vertical_velocities.append(dy)
        
        max_velocity = max(vertical_velocities) * self.fps if vertical_velocities else 0.0
        return float(max_velocity)
    
    def _calculate_flight_time(self, ankle_positions: List[float]) -> float:
        """Calculate time spent in flight."""
        ground_frames = detect_ground_contact(ankle_positions, threshold=0.15)
        airborne_frames = len(ankle_positions) - len(ground_frames)
        flight_time = airborne_frames * self.frame_time
        return float(flight_time)
    
    def _calculate_knee_power(self, knee_angles: List[float]) -> float:
        """Calculate knee extension power proxy."""
        if len(knee_angles) < 3:
            return 0.5
        
        # Find maximum angular velocity
        angular_velocities = np.diff(knee_angles)
        max_extension_rate = np.max(np.abs(angular_velocities))
        
        # Normalize to 0-1 range (assume max ~50 degrees per frame)
        power_index = min(1.0, max_extension_rate / 50.0)
        return float(power_index)
    
    def _calculate_max_height(self, trajectory: List[np.ndarray]) -> float:
        """Calculate maximum height of COM."""
        if not trajectory:
            return 0.0
        
        y_positions = [point[1] for point in trajectory]
        max_height = 1.0 - min(y_positions)  # Invert because Y increases downward
        return float(max_height)
    
    def _calculate_landing_stability(self, com_trajectory: List[np.ndarray],
                                     ankle_positions: List[float]) -> float:
        """Calculate landing phase stability."""
        if len(com_trajectory) < 5:
            return 0.3
        
        # Find landing phase (last 20% of frames)
        landing_start = int(len(com_trajectory) * 0.8)
        landing_com = com_trajectory[landing_start:]
        
        if len(landing_com) < 2:
            return 0.3
        
        # Calculate COM movement variance during landing
        positions = np.array(landing_com)
        variance = np.mean(np.var(positions, axis=0))
        
        return float(min(1.0, variance * 10))  # Scale to 0-1
    
    def _calculate_arch_angle(self, spine_angles: List[float]) -> float:
        """Calculate maximum back arch angle."""
        if not spine_angles:
            return 150.0  # Default neutral
        
        return float(min(spine_angles))  # Minimum spine angle = maximum arch
    
    def _calculate_arm_swing(self, wrist_trajectory: List[np.ndarray]) -> float:
        """Calculate arm swing velocity."""
        if len(wrist_trajectory) < 3:
            return 0.0
        
        # Last 3 frames before takeoff
        recent_wrist = wrist_trajectory[-3:]
        
        vertical_movement = abs(recent_wrist[-1][1] - recent_wrist[0][1])
        swing_speed = vertical_movement * self.fps / 3
        
        return float(swing_speed)
    
    def _calculate_curve_efficiency(self, hip_trajectory: List[np.ndarray]) -> float:
        """Calculate curved approach efficiency."""
        if len(hip_trajectory) < 5:
            return 0.5
        
        # Use last 10 frames for approach analysis
        approach_path = hip_trajectory[-10:]
        
        # Calculate curvature
        xy_points = [(p[0], p[1]) for p in approach_path]
        curvature = calculate_curvature(xy_points)
        
        # Optimal curvature is around 0.1-0.3 for high jump
        if 0.1 <= curvature <= 0.3:
            efficiency = 1.0 - abs(0.2 - curvature) / 0.2
        else:
            efficiency = max(0.0, 1.0 - abs(curvature - 0.2))
        
        return float(min(1.0, efficiency))


def extract_features_from_json(json_path: str, sport: str, fps: float = 30.0) -> np.ndarray:
    """
    Convenience function to extract features from saved JSON.
    
    Args:
        json_path: Path to keypoints JSON file
        sport: 'long_jump' or 'high_jump'
        fps: Video frame rate
    
    Returns:
        Feature vector
    """
    with open(json_path, 'r') as f:
        keypoints_data = json.load(f)
    
    extractor = BiomechanicalFeatureExtractor(fps=fps)
    
    if sport == 'long_jump':
        return extractor.extract_long_jump_features(keypoints_data)
    elif sport == 'high_jump':
        return extractor.extract_high_jump_features(keypoints_data)
    else:
        raise ValueError(f"Unknown sport: {sport}. Use 'long_jump' or 'high_jump'")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract biomechanical features from keypoints")
    parser.add_argument("--keypoints", required=True, help="Path to keypoints JSON")
    parser.add_argument("--sport", required=True, choices=['long_jump', 'high_jump'])
    parser.add_argument("--fps", type=float, default=30.0, help="Video FPS")
    parser.add_argument("--output", default=None, help="Output feature vector path")
    
    args = parser.parse_args()
    
    features = extract_features_from_json(args.keypoints, args.sport, args.fps)
    
    print(f"\n[OK] Extracted {args.sport} features:")
    feature_names = {
        'long_jump': ['Takeoff Angle', 'Horizontal Velocity', 'Flight Time', 
                      'Knee Power', 'COM Max Height', 'Landing Stability'],
        'high_jump': ['Takeoff Angle', 'Vertical Velocity', 'COM Peak Height',
                      'Arch Angle', 'Arm Swing Speed', 'Curve Efficiency']
    }
    
    for name, value in zip(feature_names[args.sport], features):
        print(f"  {name}: {value:.3f}")
    
    if args.output:
        np.save(args.output, features)
        print(f"\n[OK] Saved to: {args.output}")


def extract_advanced_long_jump_features(keypoints: List[Dict], fps: float = 30.0) -> Dict[str, float]:
    """
    Step 4: Multi-frame biomechanical feature dictionary for Long Jump covering
    posture, movement kinematics, jump-specific phases, and signal reliability.
    Operates in normalized image coordinates unless calibrated externally.
    """
    if not keypoints:
        return {}

    vis_vals = [float(f.get("avg_visibility", 0.0)) for f in keypoints]
    missing_pct = float(np.mean([sum(1 for lm in f["landmarks"] if lm["visibility"] < 0.5) / len(f["landmarks"]) * 100.0 for f in keypoints]))

    knee_angles, hip_angles, ankle_angles, trunk_leans, sym_diffs, com_y, com_x = [], [], [], [], [], [], []
    for f in keypoints:
        lms = {lm["name"]: np.array([lm["x"], lm["y"], lm["z"]]) for lm in f["landmarks"]}
        if all(k in lms for k in ("left_hip", "left_knee", "left_ankle", "left_shoulder", "right_hip", "right_knee", "right_ankle", "right_shoulder")):
            lk = calculate_angle(lms["left_hip"], lms["left_knee"], lms["left_ankle"])
            rk = calculate_angle(lms["right_hip"], lms["right_knee"], lms["right_ankle"])
            knee_angles.append(lk)
            sym_diffs.append(abs(lk - rk))
            hip_angles.append(calculate_angle(lms["left_shoulder"], lms["left_hip"], lms["left_knee"]))
            if "left_foot_index" in lms:
                ankle_angles.append(calculate_angle(lms["left_knee"], lms["left_ankle"], lms["left_foot_index"]))
            mid_sh = 0.5 * (lms["left_shoulder"] + lms["right_shoulder"])
            mid_hp = 0.5 * (lms["left_hip"] + lms["right_hip"])
            trunk_vec = mid_sh - mid_hp
            trunk_leans.append(float(np.degrees(np.arctan2(trunk_vec[0], -trunk_vec[1]))))
            com = get_center_of_mass(lms)
            com_x.append(float(com[0]))
            com_y.append(float(com[1]))

    horiz_disp = float(abs(com_x[-1] - com_x[0])) if len(com_x) >= 2 else 0.0
    vert_disp = float(max(com_y) - min(com_y)) if len(com_y) >= 2 else 0.0
    vels = [abs(com_x[i] - com_x[i - 1]) * fps for i in range(1, len(com_x))]
    accs = [abs(vels[i] - vels[i - 1]) * fps for i in range(1, len(vels))]
    ang_vels = [abs(knee_angles[i] - knee_angles[i - 1]) * fps for i in range(1, len(knee_angles))]

    return {
        "mean_knee_angle_deg": round(float(np.mean(knee_angles)), 2) if knee_angles else 0.0,
        "min_knee_angle_deg": round(float(np.min(knee_angles)), 2) if knee_angles else 0.0,
        "mean_hip_angle_deg": round(float(np.mean(hip_angles)), 2) if hip_angles else 0.0,
        "mean_ankle_angle_deg": round(float(np.mean(ankle_angles)), 2) if ankle_angles else 0.0,
        "mean_trunk_lean_deg": round(float(np.mean(trunk_leans)), 2) if trunk_leans else 0.0,
        "left_right_knee_asymmetry_deg": round(float(np.mean(sym_diffs)), 2) if sym_diffs else 0.0,
        "horizontal_displacement_norm": round(horiz_disp, 4),
        "vertical_displacement_norm": round(vert_disp, 4),
        "mean_approach_velocity_norm_s": round(float(np.mean(vels)), 4) if vels else 0.0,
        "peak_acceleration_norm_s2": round(float(np.max(accs)), 4) if accs else 0.0,
        "peak_knee_angular_vel_deg_s": round(float(np.max(ang_vels)), 2) if ang_vels else 0.0,
        "mean_landmark_visibility": round(float(np.mean(vis_vals)), 4),
        "missing_landmark_pct": round(missing_pct, 2),
        "frames_analyzed": len(keypoints),
        "fps": float(fps),
    }
