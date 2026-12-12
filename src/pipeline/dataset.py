"""
PyTorch Dataset and DataLoader creation for the athlete performance pipeline.

Handles:
- Wrapping preprocessed sequences into torch Datasets
- Subject-wise 70/15/15 split
- Padding/truncation to fixed length
- Optional data augmentation (noise, mirroring)
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional
import logging

from . import config
from .preprocessing import preprocess_pipeline, pad_or_truncate
from .physics_features import extract_all_features

logger = logging.getLogger(__name__)


class PoseDataset(Dataset):
    """
    PyTorch Dataset for (pose_sequence, physics_features, targets).

    Each item returns:
        pose_seq: (SEQ_LEN, J*3) flattened pose tensor
        physics:  (PHYSICS_FEATURE_DIM,) feature tensor
        targets:  (4,) tensor [distance, speed, angle, score]
    """

    def __init__(self, samples: List[Dict], augment: bool = False):
        """
        Args:
            samples: List of preprocessed sample dicts with keys:
                     "poses", "physics_features", "labels"
            augment: Whether to apply data augmentation
        """
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]

        poses = sample["poses"].copy()           # (SEQ_LEN, J, 3)
        physics = sample["physics_features"].copy()  # (F,)
        labels = sample["labels"]

        # Data augmentation
        if self.augment:
            poses, physics = self._augment(poses, physics)

        # Flatten poses: (T, J, 3) → (T, J*3)
        T, J, C = poses.shape
        pose_flat = poses.reshape(T, J * C)

        # Build target vector
        targets = np.array([
            labels.get("distance", 0.0),
            labels.get("speed", 0.0),
            labels.get("angle", 0.0),
            labels.get("score", 0.0),
        ], dtype=np.float32)

        return (
            torch.from_numpy(pose_flat).float(),
            torch.from_numpy(physics).float(),
            torch.from_numpy(targets).float(),
        )

    def _augment(self, poses: np.ndarray, physics: np.ndarray
                 ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply random augmentations."""
        # Gaussian noise on joints
        if np.random.rand() < 0.5:
            noise = np.random.normal(0, config.AUGMENT_NOISE_STD, poses.shape)
            poses = poses + noise.astype(np.float32)

        # Left-right mirroring (swap left/right joints, negate Z)
        if np.random.rand() < config.AUGMENT_MIRROR_PROB:
            poses = self._mirror_skeleton(poses)

        return poses, physics

    def _mirror_skeleton(self, poses: np.ndarray) -> np.ndarray:
        """Mirror skeleton left-right by swapping joints and negating Z."""
        mirrored = poses.copy()
        # Negate Z axis (lateral)
        mirrored[:, :, 2] *= -1

        # Swap left/right joint pairs
        swap_pairs = [
            (config.LEFT_HIP_INDEX, config.RIGHT_HIP_INDEX),
            (config.LEFT_KNEE_INDEX, config.RIGHT_KNEE_INDEX),
            (config.LEFT_ANKLE_INDEX, config.RIGHT_ANKLE_INDEX),
            (config.LEFT_SHOULDER_INDEX, config.RIGHT_SHOULDER_INDEX),
            (config.LEFT_ELBOW_INDEX, config.RIGHT_ELBOW_INDEX),
            (config.LEFT_WRIST_INDEX, config.RIGHT_WRIST_INDEX),
        ]
        for left, right in swap_pairs:
            mirrored[:, [left, right]] = mirrored[:, [right, left]]

        return mirrored


def prepare_samples(raw_data: List[Dict]) -> List[Dict]:
    """
    Convert raw loaded data into preprocessed samples ready for the Dataset.

    Each raw item should have:
        "poses": (T, J, 3) array
        "fps": float
        "labels" (optional): dict with distance/speed/angle

    Returns:
        List of dicts with "poses", "physics_features", "labels" keys
    """
    processed = []

    for i, item in enumerate(raw_data):
        try:
            poses_raw = item["poses"]
            fps = item.get("fps", config.DEFAULT_FPS)

            # Preprocess
            result = preprocess_pipeline(poses_raw, fps)
            poses = result["poses"]           # (SEQ_LEN, J, 3)
            takeoff = result["takeoff_frame"]

            # Extract physics features
            physics = extract_all_features(result["poses_raw"], fps, takeoff)

            # Labels: use provided or compute from physics
            if "labels" in item and item["labels"]:
                labels = item["labels"].copy()
            else:
                # Compute pseudo-labels from physics features
                labels = {
                    "distance": physics[0],    # distance traveled
                    "speed": physics[1],       # peak COM speed
                    "angle": physics[3],       # flight angle
                }

            # Compute performance score if not provided
            if "score" not in labels:
                labels["score"] = _compute_score(labels, physics)

            processed.append({
                "poses": poses,
                "physics_features": physics,
                "labels": labels,
                "subject_id": item.get("subject_id", f"unknown_{i}"),
                "action": item.get("action", "unknown"),
            })
        except Exception as e:
            logger.warning(f"Failed to process sample {i}: {e}")

    logger.info(f"Prepared {len(processed)} / {len(raw_data)} samples")
    return processed


def _compute_score(labels: Dict, physics: np.ndarray) -> float:
    """
    Compute performance score from labels and physics features.
    Score = 0.4×Distance + 0.3×Speed + 0.2×AngleScore + 0.1×AccelEfficiency
    """
    # Normalize each component (rough normalization for training)
    dist_norm = min(labels.get("distance", 0) / 10.0, 1.0)
    speed_norm = min(labels.get("speed", 0) / 15.0, 1.0)

    # Angle score: Gaussian penalty centered at optimal angle
    angle = labels.get("angle", 0)
    angle_diff = abs(angle - config.OPTIMAL_FLIGHT_ANGLE)
    angle_score = np.exp(-(angle_diff ** 2) / (2 * config.ANGLE_TOLERANCE ** 2))

    accel_eff = min(physics[8] / 2.0, 1.0)  # Acceleration efficiency

    score = (config.SCORE_WEIGHT_DISTANCE * dist_norm +
             config.SCORE_WEIGHT_SPEED * speed_norm +
             config.SCORE_WEIGHT_ANGLE * angle_score +
             config.SCORE_WEIGHT_ACCELERATION * accel_eff)

    return float(score * 100.0)  # Scale to 0-100


def subject_wise_split(samples: List[Dict]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Split samples into train/val/test sets by subject ID.
    70% / 15% / 15% split.
    """
    # Group by subject
    subjects = {}
    for s in samples:
        sid = s.get("subject_id", "unknown")
        if sid not in subjects:
            subjects[sid] = []
        subjects[sid].append(s)

    subject_ids = sorted(subjects.keys())
    n_subjects = len(subject_ids)

    # Shuffle deterministically
    rng = np.random.RandomState(42)
    rng.shuffle(subject_ids)

    n_train = max(1, int(n_subjects * config.TRAIN_RATIO))
    n_val = max(1, int(n_subjects * config.VAL_RATIO))

    train_subjects = subject_ids[:n_train]
    val_subjects = subject_ids[n_train:n_train + n_val]
    test_subjects = subject_ids[n_train + n_val:]

    # If no test subjects, take from train
    if not test_subjects and n_train > 2:
        test_subjects = [train_subjects.pop()]

    train = [s for sid in train_subjects for s in subjects[sid]]
    val = [s for sid in val_subjects for s in subjects[sid]]
    test = [s for sid in test_subjects for s in subjects[sid]]

    logger.info(f"Split: {len(train)} train ({len(train_subjects)} subjects), "
                f"{len(val)} val ({len(val_subjects)} subjects), "
                f"{len(test)} test ({len(test_subjects)} subjects)")

    return train, val, test


def create_dataloaders(samples: List[Dict],
                       batch_size: int = None
                       ) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train/val/test DataLoaders with subject-wise split.

    Args:
        samples: Preprocessed samples
        batch_size: Batch size (default from config)

    Returns:
        (train_loader, val_loader, test_loader)
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE

    train_data, val_data, test_data = subject_wise_split(samples)

    train_ds = PoseDataset(train_data, augment=True)
    val_ds = PoseDataset(val_data, augment=False)
    test_ds = PoseDataset(test_data, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=0, drop_last=False)

    return train_loader, val_loader, test_loader
