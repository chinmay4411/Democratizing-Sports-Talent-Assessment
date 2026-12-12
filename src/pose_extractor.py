"""
MediaPipe BlazePose integration for extracting body keypoints from video.
"""
import cv2
import mediapipe as mp
import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Optional

try:
    from src.logger import get_logger
except ImportError:
    from logger import get_logger

logger = get_logger(__name__)


class PoseExtractor:
    """Extract 33 body landmarks from sports performance videos."""
    
    # MediaPipe landmark indices
    LANDMARK_NAMES = {
        0: 'nose', 1: 'left_eye_inner', 2: 'left_eye', 3: 'left_eye_outer',
        4: 'right_eye_inner', 5: 'right_eye', 6: 'right_eye_outer',
        7: 'left_ear', 8: 'right_ear', 9: 'mouth_left', 10: 'mouth_right',
        11: 'left_shoulder', 12: 'right_shoulder',
        13: 'left_elbow', 14: 'right_elbow',
        15: 'left_wrist', 16: 'right_wrist',
        17: 'left_pinky', 18: 'right_pinky',
        19: 'left_index', 20: 'right_index',
        21: 'left_thumb', 22: 'right_thumb',
        23: 'left_hip', 24: 'right_hip',
        25: 'left_knee', 26: 'right_knee',
        27: 'left_ankle', 28: 'right_ankle',
        29: 'left_heel', 30: 'right_heel',
        31: 'left_foot_index', 32: 'right_foot_index'
    }
    
    def __init__(self, min_detection_confidence: float = 0.5, 
                 min_tracking_confidence: float = 0.5,
                 visibility_threshold: float = 0.5,
                 model_complexity: int = 2,
                 max_width: Optional[int] = None,
                 frame_stride: int = 1):
        """
        Initialize pose extractor with MediaPipe.
        
        Args:
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
            visibility_threshold: Minimum average visibility to keep frame
            model_complexity: MediaPipe complexity (0, 1, or 2)
            max_width: Optional max frame width for downscaling before inference
            frame_stride: Process every N-th frame (1 = every frame)
        """
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.visibility_threshold = visibility_threshold
        self.max_width = max_width
        self.frame_stride = max(1, int(frame_stride))
        
    def extract_from_video(self, video_path: str, output_json: Optional[str] = None) -> List[Dict]:
        """
        Extract pose keypoints from entire video.
        
        Args:
            video_path: Path to input MP4 video
            output_json: Optional path to save keypoints JSON
        
        Returns:
            List of frame data with landmarks
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
        raw_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        has_valid_count = 0 < raw_frame_count < 10_000_000
        frame_count_label = str(raw_frame_count) if has_valid_count else "unknown"
        
        logger.info(f"Processing video: {video_path}")
        logger.info(f"FPS: {fps}, Total frames: {frame_count_label}")
        
        all_frames = []
        frame_id = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if self.frame_stride > 1 and (frame_id % self.frame_stride != 0):
                frame_id += 1
                continue

            if self.max_width and frame.shape[1] > self.max_width:
                scale = self.max_width / float(frame.shape[1])
                frame = cv2.resize(frame, (self.max_width, int(frame.shape[0] * scale)))
            
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = self.pose.process(image_rgb)
            
            if results.pose_landmarks:
                # Extract landmarks
                landmarks = self._extract_landmarks(results.pose_landmarks)
                
                # Calculate average visibility
                avg_visibility = np.mean([lm['visibility'] for lm in landmarks])
                
                # Only keep frames with sufficient visibility
                if avg_visibility >= self.visibility_threshold:
                    frame_data = {
                        'frame_id': frame_id,
                        'timestamp': frame_id / fps,
                        'landmarks': landmarks,
                        'avg_visibility': float(avg_visibility)
                    }
                    all_frames.append(frame_data)
            
            frame_id += 1
            
            if frame_id % 30 == 0:
                logger.info(f"Processed {frame_id}/{frame_count_label} frames")
        
        cap.release()
        
        actual_total = raw_frame_count if has_valid_count else frame_id
        logger.info(f"Extracted {len(all_frames)} valid frames from {actual_total} total")
        
        # Save to JSON if requested
        if output_json:
            self._save_json(all_frames, output_json)
        
        return all_frames
    
    def _extract_landmarks(self, pose_landmarks) -> List[Dict]:
        """Convert MediaPipe landmarks to structured format."""
        landmarks = []
        
        for idx, landmark in enumerate(pose_landmarks.landmark):
            landmarks.append({
                'id': idx,
                'name': self.LANDMARK_NAMES.get(idx, f'landmark_{idx}'),
                'x': float(landmark.x),
                'y': float(landmark.y),
                'z': float(landmark.z),
                'visibility': float(landmark.visibility)
            })
        
        return landmarks
    
    def _save_json(self, data: List[Dict], output_path: str):
        """Save keypoints to JSON file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Saved keypoints to {output_path}")
    
    def get_landmark_by_name(self, frame_data: Dict, landmark_name: str) -> Optional[np.ndarray]:
        """
        Get specific landmark coordinates from frame data.
        
        Args:
            frame_data: Single frame dictionary
            landmark_name: Name of landmark (e.g., 'left_hip')
        
        Returns:
            NumPy array [x, y, z] or None if not found
        """
        for lm in frame_data['landmarks']:
            if lm['name'] == landmark_name:
                return np.array([lm['x'], lm['y'], lm['z']])
        return None
    
    def visualize_pose(self, video_path: str, output_path: str):
        """
        Create annotated video with pose overlay.
        
        Args:
            video_path: Input video path
            output_path: Output annotated video path
        """
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        mp_drawing = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles
        
        logger.info("Generating annotated video...")
        
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(image_rgb)
            
            # Draw pose landmarks
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
                )
            
            out.write(frame)
            frame_count += 1
            
            if frame_count % 30 == 0:
                logger.info(f"Annotated {frame_count} frames")
        
        cap.release()
        out.release()
        
        logger.info(f"Saved annotated video to {output_path}")
    
    def __del__(self):
        """Cleanup MediaPipe resources."""
        if hasattr(self, 'pose'):
            self.pose.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract pose keypoints from sports video")
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--output", default=None, help="Output JSON path")
    parser.add_argument("--visualize", action="store_true", help="Create annotated video")
    parser.add_argument("--vis-output", default="output/annotated_video.mp4", help="Annotated video path")
    
    args = parser.parse_args()
    
    # Initialize extractor
    extractor = PoseExtractor()
    
    # Extract keypoints
    if args.output is None:
        args.output = f"data/keypoints_cache/{Path(args.video).stem}_keypoints.json"
    
    keypoints = extractor.extract_from_video(args.video, args.output)
    
    print(f"\n[OK] Extracted {len(keypoints)} frames")
    print(f"[OK] Saved to: {args.output}")
    
    # Visualize if requested
    if args.visualize:
        extractor.visualize_pose(args.video, args.vis_output)
        print(f"[OK] Annotated video: {args.vis_output}")
