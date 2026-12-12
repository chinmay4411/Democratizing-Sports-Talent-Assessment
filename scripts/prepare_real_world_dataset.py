"""
Reproducible Real-World Video Ingestion & Biomechanical Feature Extraction Pipeline.

Reads a verified ground-truth manifest CSV, processes each athlete video with OpenCV +
MediaPipe Pose (33 landmarks), handles low-confidence/missing landmarks, extracts
sport-specific biomechanical features, and writes a structured CSV dataset with
anonymized athlete_id and trial_id.

Usage:
    python scripts/prepare_real_world_dataset.py --manifest data/real_world_manifest_template.csv --output-dir data
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pose_extractor import PoseExtractor
from src.feature_engineering import BiomechanicalFeatureExtractor
from src.utils import pixel_to_meters


REQUIRED_MANIFEST_COLUMNS = [
    "video_path",
    "athlete_id",
    "trial_id",
    "sport",
    "ground_truth_value",
    "athlete_height_m",
    "camera_fps",
    "consent_verified",
]


def anonymize_id(raw_id: str, salt: str = "sports_ai_2026") -> str:
    """Deterministic SHA-256 anonymization for athlete identifiers."""
    digest = hashlib.sha256(f"{salt}:{raw_id}".encode("utf-8")).hexdigest()[:10]
    return f"ATH_{digest.upper()}"


def interpolate_low_confidence_frames(
    keypoints_sequence: List[Dict], min_visibility: float = 0.5
) -> Tuple[List[Dict], Dict[str, float]]:
    """
    Assess landmark visibility and linearly interpolate x,y,z for landmarks below
    min_visibility across valid neighboring frames.
    """
    if not keypoints_sequence:
        return keypoints_sequence, {"total_frames": 0, "valid_frames": 0, "mean_visibility": 0.0}

    visibilities = [float(f.get("avg_visibility", 0.0)) for f in keypoints_sequence]
    n_frames = len(keypoints_sequence)
    n_landmarks = len(keypoints_sequence[0]["landmarks"])

    # Build (T, L, 4) array: x, y, z, visibility
    arr = np.zeros((n_frames, n_landmarks, 4), dtype=np.float64)
    for t, frame in enumerate(keypoints_sequence):
        for lm in frame["landmarks"]:
            idx = int(lm["id"])
            arr[t, idx, 0] = lm["x"]
            arr[t, idx, 1] = lm["y"]
            arr[t, idx, 2] = lm["z"]
            arr[t, idx, 3] = lm["visibility"]

    interpolated_count = 0
    for idx in range(n_landmarks):
        vis = arr[:, idx, 3]
        valid_mask = vis >= min_visibility
        if valid_mask.sum() >= 2 and (~valid_mask).any():
            valid_t = np.where(valid_mask)[0]
            invalid_t = np.where(~valid_mask)[0]
            for coord in range(3):
                arr[invalid_t, idx, coord] = np.interp(invalid_t, valid_t, arr[valid_t, idx, coord])
            interpolated_count += int((~valid_mask).sum())

    # Write interpolated coordinates back
    for t, frame in enumerate(keypoints_sequence):
        for lm in frame["landmarks"]:
            idx = int(lm["id"])
            lm["x"] = float(arr[t, idx, 0])
            lm["y"] = float(arr[t, idx, 1])
            lm["z"] = float(arr[t, idx, 2])

    stats = {
        "total_frames": n_frames,
        "valid_frames": int(sum(v >= min_visibility for v in visibilities)),
        "mean_visibility": float(np.mean(visibilities)) if visibilities else 0.0,
        "interpolated_landmark_frames": interpolated_count,
    }
    return keypoints_sequence, stats


def estimate_metric_scale(keypoints_sequence: List[Dict], athlete_height_m: Optional[float]) -> Optional[float]:
    """
    Estimate normalized-unit-to-meter scale factor from median standing nose-to-ankle
    span if athlete_height_m is provided.
    """
    if not athlete_height_m or athlete_height_m <= 0 or not keypoints_sequence:
        return None
    spans = []
    for frame in keypoints_sequence:
        lms = {lm["name"]: lm for lm in frame["landmarks"]}
        if "nose" in lms and "left_ankle" in lms and "right_ankle" in lms:
            ankle_y = 0.5 * (lms["left_ankle"]["y"] + lms["right_ankle"]["y"])
            span = abs(ankle_y - lms["nose"]["y"])
            if span > 0.1:
                spans.append(span)
    if not spans:
        return None
    median_span = float(np.median(spans))
    return float(athlete_height_m) / median_span


def process_manifest(manifest_path: Path, output_dir: Path, min_visibility: float = 0.5) -> Dict[str, Path]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df_manifest = pd.read_csv(manifest_path)
    missing_cols = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in df_manifest.columns]
    if missing_cols:
        raise ValueError(f"Manifest missing required columns: {missing_cols}")

    extractor = PoseExtractor(min_detection_confidence=0.5, min_tracking_confidence=0.5, visibility_threshold=0.3)
    records_by_sport: Dict[str, List[Dict]] = {"long_jump": [], "high_jump": []}
    audit_log: List[Dict] = []

    for _, row in df_manifest.iterrows():
        video_path = Path(row["video_path"])
        if not video_path.is_absolute():
            video_path = PROJECT_ROOT / video_path

        sport = str(row["sport"]).strip().lower()
        anon_athlete = anonymize_id(str(row["athlete_id"]))
        trial_id = str(row["trial_id"])

        if str(row.get("consent_verified", "")).strip().lower() not in ("true", "1", "yes"):
            audit_log.append({"trial_id": trial_id, "status": "REJECTED", "reason": "Consent not verified"})
            continue

        if not video_path.exists():
            audit_log.append({"trial_id": trial_id, "status": "REJECTED", "reason": f"Missing video: {video_path}"})
            continue

        cap = cv2.VideoCapture(str(video_path))
        fps = float(row["camera_fps"]) if pd.notna(row["camera_fps"]) and float(row["camera_fps"]) > 0 else cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()

        keypoints = extractor.extract_from_video(str(video_path))
        if len(keypoints) < 10:
            audit_log.append({"trial_id": trial_id, "status": "REJECTED", "reason": f"Insufficient pose frames ({len(keypoints)})"})
            continue

        keypoints, vis_stats = interpolate_low_confidence_frames(keypoints, min_visibility=min_visibility)
        feat_extractor = BiomechanicalFeatureExtractor(fps=fps)

        if sport == "long_jump":
            feats = feat_extractor.extract_long_jump_features(keypoints)
            feat_names = [
                "takeoff_angle", "horizontal_velocity", "flight_time",
                "knee_power_index", "com_max_height", "landing_stability",
            ]
            target_col = "distance"
        elif sport == "high_jump":
            feats = feat_extractor.extract_high_jump_features(keypoints)
            feat_names = [
                "takeoff_angle", "vertical_velocity", "com_peak_height",
                "arch_angle", "arm_swing_speed", "curve_efficiency",
            ]
            target_col = "height"
        else:
            audit_log.append({"trial_id": trial_id, "status": "REJECTED", "reason": f"Unsupported sport: {sport}"})
            continue

        athlete_h = float(row["athlete_height_m"]) if pd.notna(row["athlete_height_m"]) else None
        scale_m_per_norm = estimate_metric_scale(keypoints, athlete_h)

        rec = {
            "athlete_id": anon_athlete,
            "trial_id": trial_id,
            "data_source": "real_world",
            "fps": fps,
            "frames_extracted": vis_stats["total_frames"],
            "mean_visibility": round(vis_stats["mean_visibility"], 4),
            "metric_scale_m_per_norm": round(scale_m_per_norm, 4) if scale_m_per_norm else np.nan,
        }
        for name, val in zip(feat_names, feats):
            rec[name] = float(val)
        rec[target_col] = float(row["ground_truth_value"])
        records_by_sport[sport].append(rec)
        audit_log.append({"trial_id": trial_id, "status": "ACCEPTED", "frames": vis_stats["total_frames"]})

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for sport, recs in records_by_sport.items():
        if recs:
            out_csv = output_dir / f"real_world_{sport}.csv"
            pd.DataFrame(recs).to_csv(out_csv, index=False)
            outputs[sport] = out_csv

    audit_path = output_dir / "real_world_ingestion_audit.json"
    audit_path.write_text(json.dumps(audit_log, indent=2), encoding="utf-8")
    outputs["audit"] = audit_path
    return outputs


def create_manifest_template(path: Path) -> None:
    cols = REQUIRED_MANIFEST_COLUMNS + [
        "takeoff_position_m",
        "landing_position_m",
        "bar_cleared",
        "camera_angle",
        "lighting_condition",
        "notes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=cols).to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description="Prepare labeled real-world sports video dataset.")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "real_world_manifest_template.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--init-template", action="store_true", help="Create empty manifest template and exit.")
    args = parser.parse_args()

    if args.init_template:
        create_manifest_template(args.manifest)
        print(f"Created manifest template at: {args.manifest}")
        return

    outputs = process_manifest(args.manifest, args.output_dir)
    print("Pipeline completed. Outputs:", {k: str(v) for k, v in outputs.items()})


if __name__ == "__main__":
    main()

