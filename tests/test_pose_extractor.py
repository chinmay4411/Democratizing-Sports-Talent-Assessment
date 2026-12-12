"""
Comprehensive unit tests for src/pose_extractor.py.
Covers:
- Landmark mappings & constants
- PoseExtractor initialization with various configs
- Landmark extraction from MediaPipe data structures
- Landmark lookup by name
- JSON export serialization
- Error handling for invalid/missing video files
- Video extraction with mocked cv2 VideoCapture & MediaPipe Pose
"""
import json
import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

from src.pose_extractor import PoseExtractor


class MockLandmark:
    """Mock individual MediaPipe landmark."""
    def __init__(self, x=0.5, y=0.5, z=0.0, visibility=0.9):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


class MockPoseLandmarks:
    """Mock MediaPipe pose_landmarks container with 33 landmarks."""
    def __init__(self, visibility=0.9):
        self.landmark = [MockLandmark(x=i * 0.02, y=i * 0.03, z=0.0, visibility=visibility) for i in range(33)]


# ─── 1. Constants & Initialization ───────────────────────────────────────────

class TestPoseExtractorConstants:
    def test_landmark_names_count(self):
        """MediaPipe BlazePose must have 33 landmarks."""
        assert len(PoseExtractor.LANDMARK_NAMES) == 33

    def test_key_landmarks_present(self):
        """Essential biomechanical landmarks must be mapped."""
        names = PoseExtractor.LANDMARK_NAMES
        assert names[0] == 'nose'
        assert names[11] == 'left_shoulder'
        assert names[12] == 'right_shoulder'
        assert names[23] == 'left_hip'
        assert names[24] == 'right_hip'
        assert names[25] == 'left_knee'
        assert names[26] == 'right_knee'
        assert names[27] == 'left_ankle'
        assert names[28] == 'right_ankle'

    def test_initialization_defaults(self):
        """Verify default parameters are stored correctly."""
        with patch('mediapipe.solutions.pose.Pose') as mock_pose:
            extractor = PoseExtractor()
            assert extractor.visibility_threshold == 0.5
            mock_pose.assert_called_once()

    def test_initialization_custom(self):
        """Verify custom confidence and visibility thresholds."""
        with patch('mediapipe.solutions.pose.Pose') as mock_pose:
            extractor = PoseExtractor(
                min_detection_confidence=0.8,
                min_tracking_confidence=0.7,
                visibility_threshold=0.65
            )
            assert extractor.visibility_threshold == 0.65


# ─── 2. Landmark Extraction & Formatting ──────────────────────────────────────

class TestLandmarkFormatting:
    def test_extract_landmarks_structure(self):
        """Check the returned dictionary structure for 33 landmarks."""
        with patch('mediapipe.solutions.pose.Pose'):
            extractor = PoseExtractor()
            mock_pl = MockPoseLandmarks(visibility=0.85)
            extracted = extractor._extract_landmarks(mock_pl)

            assert len(extracted) == 33
            first = extracted[0]
            assert first['id'] == 0
            assert first['name'] == 'nose'
            assert 'x' in first and 'y' in first and 'z' in first
            assert isinstance(first['visibility'], float)
            assert pytest.approx(first['visibility']) == 0.85

    def test_extract_landmarks_preserves_coordinates(self):
        """Ensure landmark numerical coordinates are accurately converted to float."""
        with patch('mediapipe.solutions.pose.Pose'):
            extractor = PoseExtractor()
            mock_pl = MockPoseLandmarks()
            mock_pl.landmark[11].x = 0.42
            mock_pl.landmark[11].y = 0.73
            mock_pl.landmark[11].z = -0.15

            extracted = extractor._extract_landmarks(mock_pl)
            shoulder = extracted[11]
            assert shoulder['name'] == 'left_shoulder'
            assert pytest.approx(shoulder['x']) == 0.42
            assert pytest.approx(shoulder['y']) == 0.73
            assert pytest.approx(shoulder['z']) == -0.15


# ─── 3. get_landmark_by_name Helper ───────────────────────────────────────────

class TestGetLandmarkByName:
    def test_existing_landmark(self):
        """Lookup an existing landmark by string name."""
        with patch('mediapipe.solutions.pose.Pose'):
            extractor = PoseExtractor()
            frame_data = {
                'frame_id': 0,
                'landmarks': [
                    {'id': 23, 'name': 'left_hip', 'x': 0.5, 'y': 0.6, 'z': 0.1, 'visibility': 0.95},
                    {'id': 24, 'name': 'right_hip', 'x': 0.55, 'y': 0.6, 'z': 0.1, 'visibility': 0.95}
                ]
            }
            coords = extractor.get_landmark_by_name(frame_data, 'left_hip')
            assert coords is not None
            assert isinstance(coords, np.ndarray)
            np.testing.assert_allclose(coords, np.array([0.5, 0.6, 0.1]))

    def test_missing_landmark_returns_none(self):
        """Return None if requested landmark is not in frame."""
        with patch('mediapipe.solutions.pose.Pose'):
            extractor = PoseExtractor()
            frame_data = {
                'frame_id': 0,
                'landmarks': [
                    {'id': 0, 'name': 'nose', 'x': 0.5, 'y': 0.2, 'z': 0.0, 'visibility': 0.9}
                ]
            }
            assert extractor.get_landmark_by_name(frame_data, 'left_ankle') is None


# ─── 4. JSON Serialization ───────────────────────────────────────────────────

class TestSaveJson:
    def test_save_json_writes_valid_file(self, tmp_path):
        """Verify _save_json writes parseable, indented JSON."""
        with patch('mediapipe.solutions.pose.Pose'):
            extractor = PoseExtractor()
            output_file = tmp_path / "subdir" / "keypoints.json"
            sample_data = [{'frame_id': 0, 'landmarks': [{'name': 'nose', 'x': 0.5}]}]

            extractor._save_json(sample_data, str(output_file))

            assert output_file.exists()
            with open(output_file, 'r') as f:
                loaded = json.load(f)
            assert loaded == sample_data


# ─── 5. Video Processing & Error Handling ────────────────────────────────────

class TestVideoProcessing:
    def test_invalid_video_path_raises(self):
        """Raise ValueError when video cannot be opened."""
        with patch('mediapipe.solutions.pose.Pose'):
            extractor = PoseExtractor()
            with pytest.raises(ValueError, match="Cannot open video"):
                extractor.extract_from_video("nonexistent_video_path_12345.mp4")

    def test_extract_from_video_mocked(self, tmp_path):
        """Verify video reading loop correctly filters by visibility threshold."""
        with patch('mediapipe.solutions.pose.Pose') as mock_pose_cls:
            mock_pose_inst = MagicMock()
            mock_pose_cls.return_value = mock_pose_inst

            # Return landmarks on frame 0 (high visibility) and frame 1 (low visibility)
            res_high = MagicMock()
            res_high.pose_landmarks = MockPoseLandmarks(visibility=0.9)

            res_low = MagicMock()
            res_low.pose_landmarks = MockPoseLandmarks(visibility=0.2)

            mock_pose_inst.process.side_effect = [res_high, res_low]

            with patch('cv2.VideoCapture') as mock_cap_cls:
                mock_cap = MagicMock()
                mock_cap_cls.return_value = mock_cap
                mock_cap.isOpened.side_effect = [True, True, True, False]
                mock_cap.get.side_effect = lambda prop: 30.0 if prop == 5 else 2  # FPS=30, frame_count=2
                fake_frame = np.zeros((100, 100, 3), dtype=np.uint8)
                mock_cap.read.side_effect = [(True, fake_frame), (True, fake_frame), (False, None)]

                extractor = PoseExtractor(visibility_threshold=0.5)
                out_json = tmp_path / "out.json"
                frames = extractor.extract_from_video("mock_video.mp4", output_json=str(out_json))

                # Frame 0 had visibility 0.9 (>= 0.5), Frame 1 had visibility 0.2 (< 0.5)
                assert len(frames) == 1
                assert frames[0]['frame_id'] == 0
                assert out_json.exists()
