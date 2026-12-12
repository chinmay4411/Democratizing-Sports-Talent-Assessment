"""
Data loaders for SportsPose, AthletePose3D, and synthetic datasets.

Each loader returns a list of dicts:
    {
        "subject_id": str,
        "action": str,
        "poses": np.ndarray (T, J, 3),   # 3D joint positions in meters
        "fps": float,
    }
"""
import numpy as np
import json
import pickle
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from . import config

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
#  AthletePose3D Loader
# ═══════════════════════════════════════════════════════════════════

class AthletePose3DLoader:
    """
    Load 3D poses from AthletePose3D dataset.

    Expected structure:
        athletepose3d/
            data/
                train_set/ S1/ *.npy, *.json
                valid_set/ ...
                test_set/  ...
            pose_3d/
                frame_81/
                    train.pkl
                    valid.pkl
            cam_param.json
    """

    # Mapping from AthletePose3D H3.6M indices to our unified 17-joint format
    # AthletePose3D already uses H3.6M 17-joint — direct mapping
    H36M_JOINT_MAP = list(range(17))

    def __init__(self, root_dir: Optional[str] = None):
        self.root = Path(root_dir) if root_dir else config.ATHLETEPOSE3D_DIR
        self.cam_params = self._load_camera_params()

    def _load_camera_params(self) -> dict:
        """Load camera calibration parameters."""
        cam_file = self.root / "cam_param.json"
        if cam_file.exists():
            with open(cam_file, "r") as f:
                return json.load(f)
        # Also check parent / sibling paths
        for candidate in [self.root / "pose_3d" / "cam_param.json",
                          self.root / "data" / "cam_param.json"]:
            if candidate.exists():
                with open(candidate, "r") as f:
                    return json.load(f)
        logger.warning("Camera params not found, using identity scaling")
        return {}

    def load_pose3d_pkl(self) -> List[Dict]:
        """Load preprocessed 3D pose pickle files (frame_81 format)."""
        samples = []
        pkl_dir = self.root / "pose_3d" / "frame_81"
        if not pkl_dir.exists():
            pkl_dir = self.root / "pose_3d"

        for split_name in ["train", "valid", "test"]:
            pkl_path = pkl_dir / f"{split_name}.pkl"
            if not pkl_path.exists():
                logger.info(f"Skipping {pkl_path} (not found)")
                continue

            with open(pkl_path, "rb") as f:
                data = pickle.load(f)

            # Expected format: list of dicts or structured array
            if isinstance(data, dict):
                samples.extend(self._parse_pkl_dict(data, split_name))
            elif isinstance(data, list):
                samples.extend(self._parse_pkl_list(data, split_name))
            else:
                logger.warning(f"Unknown pkl format in {pkl_path}: {type(data)}")

        logger.info(f"Loaded {len(samples)} sequences from AthletePose3D pkl files")
        return samples

    def _parse_pkl_dict(self, data: dict, split: str) -> List[Dict]:
        """Parse dictionary-format pickle data."""
        samples = []
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                poses = self._normalize_to_unified(value)
                if poses is not None:
                    # Extract subject and action from key
                    parts = str(key).split("_") if isinstance(key, str) else [str(key)]
                    subject = parts[0] if len(parts) > 0 else f"S_{split}"
                    action = "_".join(parts[1:]) if len(parts) > 1 else "unknown"
                    samples.append({
                        "subject_id": subject,
                        "action": action,
                        "poses": poses,
                        "fps": config.DEFAULT_FPS,
                        "source": "athletepose3d",
                        "split": split,
                    })
        return samples

    def _parse_pkl_list(self, data: list, split: str) -> List[Dict]:
        """Parse list-format pickle data."""
        samples = []
        for i, item in enumerate(data):
            if isinstance(item, dict):
                poses_raw = item.get("joint_3d", item.get("poses",
                             item.get("keypoints_3d", None)))
                if poses_raw is not None:
                    poses = self._normalize_to_unified(np.array(poses_raw))
                    if poses is not None:
                        samples.append({
                            "subject_id": item.get("subject", f"S{i}"),
                            "action": item.get("action", "unknown"),
                            "poses": poses,
                            "fps": item.get("fps", config.DEFAULT_FPS),
                            "source": "athletepose3d",
                            "split": split,
                        })
            elif isinstance(item, np.ndarray):
                poses = self._normalize_to_unified(item)
                if poses is not None:
                    samples.append({
                        "subject_id": f"S{i}",
                        "action": "unknown",
                        "poses": poses,
                        "fps": config.DEFAULT_FPS,
                        "source": "athletepose3d",
                        "split": split,
                    })
        return samples

    def load_npy_files(self) -> List[Dict]:
        """Load raw .npy files from data/{train,valid,test}_set/S*/ directories."""
        samples = []
        data_dir = self.root / "data"
        if not data_dir.exists():
            data_dir = self.root

        for split_name in ["train_set", "valid_set", "test_set"]:
            split_dir = data_dir / split_name
            if not split_dir.exists():
                continue

            for subject_dir in sorted(split_dir.iterdir()):
                if not subject_dir.is_dir():
                    continue
                subject_id = subject_dir.name

                # Find h36m keypoint files
                for npy_file in sorted(subject_dir.glob("*_h36m.npy")):
                    try:
                        poses_raw = np.load(str(npy_file))
                        poses = self._normalize_to_unified(poses_raw)
                        if poses is not None:
                            action = npy_file.stem.replace("_h36m", "")
                            # Load companion JSON for metadata
                            meta = self._load_meta(npy_file)
                            samples.append({
                                "subject_id": subject_id,
                                "action": action,
                                "poses": poses,
                                "fps": meta.get("fps", config.DEFAULT_FPS),
                                "source": "athletepose3d",
                                "split": split_name.replace("_set", ""),
                            })
                    except Exception as e:
                        logger.warning(f"Failed to load {npy_file}: {e}")

        logger.info(f"Loaded {len(samples)} sequences from AthletePose3D npy files")
        return samples

    def _load_meta(self, npy_file: Path) -> dict:
        """Load companion JSON metadata for a .npy file."""
        json_file = npy_file.with_name(
            npy_file.stem.replace("_h36m", "").replace("_coco", "") + ".json"
        )
        if json_file.exists():
            with open(json_file, "r") as f:
                return json.load(f)
        return {}

    def _normalize_to_unified(self, poses: np.ndarray) -> Optional[np.ndarray]:
        """
        Convert raw poses to unified (T, 17, 3) format.
        Handles shapes: (T, 17, 3), (T, 51), (17, 3), (T, J, 3) where J != 17.
        """
        if poses.ndim == 1:
            if len(poses) == 51:
                poses = poses.reshape(1, 17, 3)
            else:
                return None

        if poses.ndim == 2:
            if poses.shape[-1] == 51:
                poses = poses.reshape(-1, 17, 3)
            elif poses.shape == (17, 3):
                poses = poses.reshape(1, 17, 3)
            else:
                return None

        if poses.ndim != 3:
            return None

        T, J, C = poses.shape
        if C != 3:
            return None

        if J == 17:
            return poses.astype(np.float32)
        elif J > 17:
            # Take first 17 joints (H3.6M standard order)
            return poses[:, :17, :].astype(np.float32)
        else:
            # Pad with zeros
            padded = np.zeros((T, 17, 3), dtype=np.float32)
            padded[:, :J, :] = poses
            return padded

    def load_all(self) -> List[Dict]:
        """Load all available data, preferring pkl then npy."""
        samples = self.load_pose3d_pkl()
        if not samples:
            samples = self.load_npy_files()
        return samples


# ═══════════════════════════════════════════════════════════════════
#  SportsPose Loader
# ═══════════════════════════════════════════════════════════════════

class SportsPoseLoader:
    """
    Load 3D poses from SportsPose dataset.

    Expected structure:
        sportspose/
            *.npz or *.npy files with 3D poses
            calibration/ or camera params
    """

    def __init__(self, root_dir: Optional[str] = None):
        self.root = Path(root_dir) if root_dir else config.SPORTSPOSE_DIR
        self.calibration = self._load_calibration()

    def _load_calibration(self) -> dict:
        """Load camera calibration for real-world scaling."""
        for candidate in [
            self.root / "calibration.json",
            self.root / "calibration" / "calib.json",
            self.root / "camera_params.json",
        ]:
            if candidate.exists():
                with open(candidate, "r") as f:
                    return json.load(f)
        logger.info("No SportsPose calibration found, using identity scaling")
        return {}

    def _apply_calibration(self, poses: np.ndarray, cam_id: str = "0") -> np.ndarray:
        """Apply camera calibration to convert to real-world coordinates (meters)."""
        if not self.calibration:
            return poses

        cam_params = self.calibration.get(cam_id, self.calibration.get("default", {}))
        scale = cam_params.get("scale", 1.0)
        translation = np.array(cam_params.get("translation", [0, 0, 0]), dtype=np.float32)

        return (poses * scale) + translation

    def load_all(self) -> List[Dict]:
        """Load all SportsPose sequences."""
        samples = []
        if not self.root.exists():
            logger.warning(f"SportsPose directory not found: {self.root}")
            return samples

        # Try loading .npz files
        for npz_file in sorted(self.root.glob("**/*.npz")):
            try:
                data = np.load(str(npz_file), allow_pickle=True)
                samples.extend(self._parse_npz(data, npz_file))
            except Exception as e:
                logger.warning(f"Failed to load {npz_file}: {e}")

        # Try loading .npy files
        for npy_file in sorted(self.root.glob("**/*.npy")):
            try:
                poses = np.load(str(npy_file))
                poses = self._to_unified(poses)
                if poses is not None:
                    subject = npy_file.parent.name
                    action = npy_file.stem
                    poses = self._apply_calibration(poses)
                    samples.append({
                        "subject_id": subject,
                        "action": action,
                        "poses": poses,
                        "fps": config.DEFAULT_FPS,
                        "source": "sportspose",
                    })
            except Exception as e:
                logger.warning(f"Failed to load {npy_file}: {e}")

        logger.info(f"Loaded {len(samples)} sequences from SportsPose")
        return samples

    def _parse_npz(self, data, filepath: Path) -> List[Dict]:
        """Parse an .npz archive which may contain multiple sequences."""
        samples = []
        # Common key names in pose datasets
        pose_keys = ["poses", "keypoints_3d", "joints_3d", "positions_3d",
                     "reconstruction", "joint_positions"]

        for key in pose_keys:
            if key in data:
                raw = data[key]
                if isinstance(raw, np.ndarray):
                    poses = self._to_unified(raw)
                    if poses is not None:
                        poses = self._apply_calibration(poses)
                        subject = data.get("subject", filepath.parent.name)
                        action = data.get("action", filepath.stem)
                        fps = float(data.get("fps", config.DEFAULT_FPS))
                        if isinstance(subject, np.ndarray):
                            subject = str(subject)
                        if isinstance(action, np.ndarray):
                            action = str(action)
                        samples.append({
                            "subject_id": str(subject),
                            "action": str(action),
                            "poses": poses,
                            "fps": fps,
                            "source": "sportspose",
                        })
                        break
        return samples

    def _to_unified(self, poses: np.ndarray) -> Optional[np.ndarray]:
        """Convert to (T, 17, 3) float32."""
        if poses.ndim == 2:
            if poses.shape[-1] == 51:
                poses = poses.reshape(-1, 17, 3)
            elif poses.shape == (17, 3):
                poses = poses.reshape(1, 17, 3)
            else:
                return None
        if poses.ndim == 3:
            T, J, C = poses.shape
            if C != 3:
                return None
            if J >= 17:
                return poses[:, :17, :].astype(np.float32)
            else:
                padded = np.zeros((T, 17, 3), dtype=np.float32)
                padded[:, :J, :] = poses
                return padded
        return None


# ═══════════════════════════════════════════════════════════════════
#  Synthetic Data Generator
# ═══════════════════════════════════════════════════════════════════

class SyntheticDataGenerator:
    """
    Generate biomechanically plausible synthetic 3D pose sequences
    simulating long-jump-style motions. Used for pipeline testing
    and training when real datasets are unavailable.
    """

    def __init__(self, fps: float = 30.0, seed: int = 42):
        self.fps = fps
        self.rng = np.random.RandomState(seed)

    def generate(self, n_samples: int = 200) -> List[Dict]:
        """Generate n synthetic long-jump sequences with labels."""
        samples = []
        for i in range(n_samples):
            seq_len = self.rng.randint(40, 90)
            ability = self.rng.uniform(0.3, 1.0)  # Athlete ability factor

            poses, labels = self._generate_jump_sequence(seq_len, ability)

            samples.append({
                "subject_id": f"synth_S{i % 20}",
                "action": "long_jump",
                "poses": poses,
                "fps": self.fps,
                "source": "synthetic",
                "labels": labels,
            })
        return samples

    def _generate_jump_sequence(self, seq_len: int, ability: float
                                 ) -> Tuple[np.ndarray, Dict]:
        """
        Generate one jump sequence with 4 phases:
        run-up → takeoff → flight → landing.
        """
        dt = 1.0 / self.fps
        T = seq_len
        J = config.NUM_JOINTS

        # Phase boundaries
        runup_end = int(T * 0.4)
        takeoff_frame = runup_end
        flight_end = int(T * 0.8)

        # Base skeleton (standing T-pose in meters)
        base = self._standing_skeleton()

        poses = np.zeros((T, J, 3), dtype=np.float32)

        # Physics parameters based on ability
        approach_speed = 7.0 + ability * 4.0          # 7-11 m/s
        takeoff_angle_deg = 18 + ability * 8           # 18-26 degrees
        takeoff_angle = np.radians(takeoff_angle_deg)
        vx = approach_speed * np.cos(takeoff_angle)
        vy = approach_speed * np.sin(takeoff_angle)
        g = 9.81

        # Ground-truth labels
        flight_time = 2 * vy / g
        distance = vx * flight_time + self.rng.normal(0, 0.2)
        distance = max(2.0, distance)
        speed = approach_speed + self.rng.normal(0, 0.3)

        for t in range(T):
            skeleton = base.copy()

            if t < runup_end:
                # Run-up phase: forward motion with arm/leg swing
                progress = t / runup_end
                x_offset = progress * approach_speed * runup_end * dt
                skeleton[:, 0] += x_offset

                # Leg swing
                swing = np.sin(2 * np.pi * 3 * progress) * 0.1
                skeleton[config.LEFT_ANKLE_INDEX, 1] += swing
                skeleton[config.RIGHT_ANKLE_INDEX, 1] -= swing

                # Arm swing
                skeleton[config.LEFT_WRIST_INDEX, 1] += swing * 0.5
                skeleton[config.RIGHT_WRIST_INDEX, 1] -= swing * 0.5

            elif t < flight_end:
                # Flight phase: parabolic trajectory
                t_flight = (t - takeoff_frame) * dt
                x_offset = (approach_speed * runup_end * dt +
                           vx * t_flight)
                y_offset = vy * t_flight - 0.5 * g * t_flight ** 2
                y_offset = max(0.0, y_offset)

                skeleton[:, 0] += x_offset
                skeleton[:, 1] += y_offset

                # Tuck position during flight
                tuck = np.sin(np.pi * (t - takeoff_frame) / (flight_end - takeoff_frame))
                skeleton[config.LEFT_KNEE_INDEX, 1] += tuck * 0.15
                skeleton[config.RIGHT_KNEE_INDEX, 1] += tuck * 0.15

            else:
                # Landing phase
                landing_progress = (t - flight_end) / max(1, T - flight_end)
                x_final = (approach_speed * runup_end * dt +
                          vx * (flight_end - takeoff_frame) * dt)
                skeleton[:, 0] += x_final + landing_progress * 0.3
                # Decrease height rapidly
                skeleton[:, 1] *= (1 - landing_progress * 0.3)

            # Add realistic noise
            skeleton += self.rng.normal(0, 0.005, skeleton.shape)
            poses[t] = skeleton

        labels = {
            "distance": float(distance),
            "speed": float(speed),
            "angle": float(takeoff_angle_deg),
            "takeoff_frame": takeoff_frame,
        }
        return poses.astype(np.float32), labels

    def _standing_skeleton(self) -> np.ndarray:
        """Return a standing skeleton in meters (17 joints, H3.6M order)."""
        skeleton = np.zeros((config.NUM_JOINTS, 3), dtype=np.float32)
        # Y-axis is up, X is forward, Z is lateral

        # Hip (root) at origin
        skeleton[config.HIP_INDEX] = [0, 0.9, 0]
        skeleton[config.LEFT_HIP_INDEX] = [0, 0.88, 0.1]
        skeleton[config.RIGHT_HIP_INDEX] = [0, 0.88, -0.1]
        skeleton[config.LEFT_KNEE_INDEX] = [0, 0.48, 0.1]
        skeleton[config.RIGHT_KNEE_INDEX] = [0, 0.48, -0.1]
        skeleton[config.LEFT_ANKLE_INDEX] = [0, 0.05, 0.1]
        skeleton[config.RIGHT_ANKLE_INDEX] = [0, 0.05, -0.1]
        skeleton[config.SPINE_INDEX] = [0, 1.1, 0]
        skeleton[config.THORAX_INDEX] = [0, 1.3, 0]
        skeleton[config.NECK_INDEX] = [0, 1.45, 0]
        skeleton[config.HEAD_INDEX] = [0, 1.6, 0]
        skeleton[config.LEFT_SHOULDER_INDEX] = [0, 1.4, 0.2]
        skeleton[config.RIGHT_SHOULDER_INDEX] = [0, 1.4, -0.2]
        skeleton[config.LEFT_ELBOW_INDEX] = [0, 1.15, 0.25]
        skeleton[config.RIGHT_ELBOW_INDEX] = [0, 1.15, -0.25]
        skeleton[config.LEFT_WRIST_INDEX] = [0, 0.9, 0.25]
        skeleton[config.RIGHT_WRIST_INDEX] = [0, 0.9, -0.25]

        return skeleton


# ═══════════════════════════════════════════════════════════════════
#  Unified Loader
# ═══════════════════════════════════════════════════════════════════

def load_all_data(use_synthetic_if_empty: bool = True) -> List[Dict]:
    """
    Load data from all available sources.
    Falls back to synthetic data if no real datasets found.
    """
    all_samples = []

    # Try AthletePose3D
    try:
        ap3d = AthletePose3DLoader()
        ap3d_data = ap3d.load_all()
        all_samples.extend(ap3d_data)
    except Exception as e:
        logger.warning(f"AthletePose3D loading failed: {e}")

    # Try SportsPose
    try:
        sp = SportsPoseLoader()
        sp_data = sp.load_all()
        all_samples.extend(sp_data)
    except Exception as e:
        logger.warning(f"SportsPose loading failed: {e}")

    if not all_samples and use_synthetic_if_empty:
        logger.info("No real datasets found. Generating synthetic data...")
        gen = SyntheticDataGenerator()
        all_samples = gen.generate(n_samples=300)

    logger.info(f"Total sequences loaded: {len(all_samples)}")
    return all_samples
