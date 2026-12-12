"""
Visualization module for trajectory plotting and pose overlays.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from pathlib import Path
from typing import List, Dict, Optional
import json
try:
    from src.logger import get_logger
except ImportError:
    from logger import get_logger

logger = get_logger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class TrajectoryVisualizer:
    """Visualize center of mass trajectory and biomechanical metrics."""
    
    def __init__(self, sport: str):
        """
        Initialize visualizer.
        
        Args:
            sport: 'long_jump' or 'high_jump'
        """
        self.sport = sport
    
    def plot_com_trajectory(self, keypoints_data: List[Dict], 
                           output_path: str,
                           show_phases: bool = True):
        """
        Plot center of mass trajectory with phase markers.
        
        Args:
            keypoints_data: List of frame data with landmarks
            output_path: Where to save plot
            show_phases: Whether to mark takeoff/peak/landing phases
        """
        # Extract COM positions
        com_trajectory = []
        
        for frame in keypoints_data:
            left_hip = self._get_landmark(frame, 'left_hip')
            right_hip = self._get_landmark(frame, 'right_hip')
            left_shoulder = self._get_landmark(frame, 'left_shoulder')
            right_shoulder = self._get_landmark(frame, 'right_shoulder')
            
            if all(x is not None for x in [left_hip, right_hip, left_shoulder, right_shoulder]):
                com = (left_hip + right_hip + left_shoulder + right_shoulder) / 4
                com_trajectory.append(com)
        
        if len(com_trajectory) < 3:
            logger.warning("Insufficient data for trajectory plot")
            return
        
        # Convert to arrays
        com_array = np.array(com_trajectory)
        x_pos = com_array[:, 0]
        y_pos = 1 - com_array[:, 1]  # Invert Y axis
        
        # Create plot
        fig, ax = plt.subplots(figsize=(14, 7))
        
        # Plot trajectory
        ax.plot(x_pos, y_pos, 'b-', linewidth=2.5, label='COM Trajectory', alpha=0.7)
        ax.scatter(x_pos, y_pos, c=range(len(x_pos)), cmap='viridis', 
                  s=30, alpha=0.6, label='Frame positions')
        
        # Mark key phases
        if show_phases and len(com_trajectory) > 5:
            # Takeoff (first frame)
            ax.scatter(x_pos[0], y_pos[0], c='green', s=200, marker='^', 
                      edgecolors='black', linewidth=2, label='Takeoff', zorder=5)
            
            # Peak (highest point)
            peak_idx = np.argmax(y_pos)
            ax.scatter(x_pos[peak_idx], y_pos[peak_idx], c='red', s=200, marker='*',
                      edgecolors='black', linewidth=2, label='Peak', zorder=5)
            
            # Landing (last frame)
            ax.scatter(x_pos[-1], y_pos[-1], c='blue', s=200, marker='v',
                      edgecolors='black', linewidth=2, label='Landing', zorder=5)
        
        # Formatting
        ax.set_xlabel('Horizontal Distance (normalized)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Height (normalized)', fontsize=12, fontweight='bold')
        ax.set_title(f'Center of Mass Trajectory - {self.sport.replace("_", " ").title()}',
                    fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Save
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"[OK] Trajectory plot saved to {output_path}")
    
    def plot_feature_radar(self, features: np.ndarray, feature_names: List[str],
                          output_path: str):
        """
        Create radar chart of biomechanical features.
        
        Args:
            features: Feature vector
            feature_names: Names of features
            output_path: Output file path
        """
        # Normalize features to 0-1 scale for visualization
        normalized = (features - features.min()) / (features.max() - features.min() + 1e-8)
        
        # Setup radar chart
        angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False).tolist()
        normalized = normalized.tolist()
        
        # Close the plot
        angles += angles[:1]
        normalized += normalized[:1]
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        
        ax.plot(angles, normalized, 'o-', linewidth=2, color='#1f77b4', label='Performance')
        ax.fill(angles, normalized, alpha=0.25, color='#1f77b4')
        
        # Add optimal range reference (0.7)
        optimal = [0.7] * len(angles)
        ax.plot(angles, optimal, '--', linewidth=1.5, color='green', 
               alpha=0.6, label='Target Range')
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(feature_names, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_title(f'Biomechanical Profile - {self.sport.replace("_", " ").title()}',
                    fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"[OK] Radar chart saved to {output_path}")
    
    def plot_angle_timeline(self, keypoints_data: List[Dict], output_path: str):
        """
        Plot key joint angles over time.
        
        Args:
            keypoints_data: Frame data
            output_path: Output path
        """
        from utils import calculate_angle
        
        knee_angles = []
        hip_angles = []
        frame_ids = []
        
        for frame in keypoints_data:
            left_hip = self._get_landmark(frame, 'left_hip')
            left_knee = self._get_landmark(frame, 'left_knee')
            left_ankle = self._get_landmark(frame, 'left_ankle')
            left_shoulder = self._get_landmark(frame, 'left_shoulder')
            
            if all(x is not None for x in [left_hip, left_knee, left_ankle, left_shoulder]):
                # Knee angle
                knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
                knee_angles.append(knee_angle)
                
                # Hip angle
                hip_angle = calculate_angle(left_shoulder, left_hip, left_knee)
                hip_angles.append(hip_angle)
                
                frame_ids.append(frame['frame_id'])
        
        if not knee_angles:
            logger.warning("No angle data available")
            return
        
        # Plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Knee angle
        ax1.plot(frame_ids, knee_angles, 'b-', linewidth=2, label='Knee Angle')
        ax1.axhline(y=180, color='r', linestyle='--', alpha=0.5, label='Full Extension')
        ax1.set_xlabel('Frame', fontsize=11)
        ax1.set_ylabel('Angle (degrees)', fontsize=11)
        ax1.set_title('Knee Angle Over Time', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Hip angle
        ax2.plot(frame_ids, hip_angles, 'g-', linewidth=2, label='Hip Angle')
        ax2.axhline(y=180, color='r', linestyle='--', alpha=0.5, label='Neutral')
        ax2.set_xlabel('Frame', fontsize=11)
        ax2.set_ylabel('Angle (degrees)', fontsize=11)
        ax2.set_title('Hip Angle Over Time', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"[OK] Angle timeline saved to {output_path}")
    
    def _get_landmark(self, frame_data: Dict, landmark_name: str) -> Optional[np.ndarray]:
        """Extract landmark from frame data."""
        for lm in frame_data['landmarks']:
            if lm['name'] == landmark_name:
                return np.array([lm['x'], lm['y'], lm['z']])
        return None


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Visualize biomechanical data")
    parser.add_argument("--keypoints", required=True, help="Path to keypoints JSON")
    parser.add_argument("--sport", required=True, choices=['long_jump', 'high_jump'])
    parser.add_argument("--output-dir", default="output/visualizations")
    parser.add_argument("--features", default=None, help="Feature vector (comma-separated)")
    
    args = parser.parse_args()
    
    # Load keypoints
    with open(args.keypoints, 'r') as f:
        keypoints = json.load(f)
    
    visualizer = TrajectoryVisualizer(args.sport)
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # 1. COM trajectory
    traj_path = f"{args.output_dir}/trajectory.png"
    visualizer.plot_com_trajectory(keypoints, traj_path)
    print(f"[OK] Trajectory: {traj_path}")
    
    # 2. Angle timeline
    angle_path = f"{args.output_dir}/angles.png"
    visualizer.plot_angle_timeline(keypoints, angle_path)
    print(f"[OK] Angles: {angle_path}")
    
    # 3. Feature radar (if provided)
    if args.features:
        features = np.array([float(x) for x in args.features.split(',')])
        feature_names = {
            'long_jump': ['Takeoff\nAngle', 'Horizontal\nVelocity', 'Flight\nTime',
                         'Knee\nPower', 'COM\nHeight', 'Landing\nStability'],
            'high_jump': ['Takeoff\nAngle', 'Vertical\nVelocity', 'COM\nPeak',
                         'Arch\nAngle', 'Arm\nSwing', 'Curve\nEfficiency']
        }
        
        radar_path = f"{args.output_dir}/radar.png"
        visualizer.plot_feature_radar(features, feature_names[args.sport], radar_path)
        print(f"[OK] Radar: {radar_path}")
    
    print("\n[OK] All visualizations complete!")
