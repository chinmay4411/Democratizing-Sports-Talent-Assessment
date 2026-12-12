"""
MP4 Video analysis for athlete performance prediction.

Processes an input video frame-by-frame using MediaPipe PoseLandmarker
(Tasks API), extracts biomechanical features, predicts performance with
trained models, and saves an annotated output video + JSON report.

Usage:
    python run_video.py --video path/to/video.mp4 --sport long_jump
    python run_video.py --video path/to/video.mp4 --sport high_jump --output output_analyzed.mp4
"""
import cv2
import mediapipe as mp
import numpy as np
import pickle
import argparse
import json
import sys
import time
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.feature_engineering import BiomechanicalFeatureExtractor
from train_models import engineer_features

import pandas as pd

# ---------- MediaPipe Tasks API ----------
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# 33 landmark names in MediaPipe order
LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

# ---------- Constants ----------
MODELS_DIR = Path("models")
MODEL_PATH = MODELS_DIR / "pose_landmarker_heavy.task"
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

LONG_JUMP_FEATURES = [
    "takeoff_angle", "horizontal_velocity", "flight_time",
    "knee_power_index", "com_max_height", "landing_stability",
]
HIGH_JUMP_FEATURES = [
    "takeoff_angle", "vertical_velocity", "com_peak_height",
    "arch_angle", "arm_swing_speed", "curve_efficiency",
]

CATEGORY_COLORS = {
    "Olympic/Elite": (0, 255, 100),
    "National": (0, 220, 255),
    "College": (255, 200, 0),
    "High School": (0, 150, 255),
    "Amateur": (100, 100, 255),
}


def load_model(sport: str):
    """Load trained ensemble model and scaler."""
    model_path = MODELS_DIR / f"{sport}_ensemble.pkl"
    scaler_path = MODELS_DIR / f"{sport}_scaler.pkl"

    if not model_path.exists():
        model_path = MODELS_DIR / f"{sport}_xgboost.pkl"
        scaler_path = None

    if not model_path.exists():
        print(f"[ERROR] No model found for {sport}. Run train_models.py first.")
        sys.exit(1)

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    scaler = None
    if scaler_path and scaler_path.exists():
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)

    print(f"[OK] Loaded model: {model_path.name}")
    return model, scaler


def predict_performance(features_raw: np.ndarray, sport: str, model, scaler):
    """Run prediction from raw 6-feature vector."""
    feature_cols = LONG_JUMP_FEATURES if sport == "long_jump" else HIGH_JUMP_FEATURES
    df = pd.DataFrame([features_raw], columns=feature_cols)
    df_eng = engineer_features(df, feature_cols, sport)

    target_col = "distance" if sport == "long_jump" else "height"
    drop_cols = [target_col, "athlete_category"]
    X = df_eng.drop(columns=[c for c in drop_cols if c in df_eng.columns]).values

    if scaler is not None:
        X = scaler.transform(X)

    return model.predict(X)[0]


def categorize_athlete(sport: str, value: float) -> str:
    """Classify athlete level."""
    if sport == "long_jump":
        if value >= 7.8: return "Olympic/Elite"
        elif value >= 7.0: return "National"
        elif value >= 6.0: return "College"
        elif value >= 5.0: return "High School"
        else: return "Amateur"
    else:
        if value >= 2.25: return "Olympic/Elite"
        elif value >= 2.05: return "National"
        elif value >= 1.85: return "College"
        elif value >= 1.65: return "High School"
        else: return "Amateur"


def landmarks_to_frame_data(pose_landmarks):
    """Convert PoseLandmarkerResult landmarks to frame data dict.

    Returns format expected by BiomechanicalFeatureExtractor._get_landmark:
        {"landmarks": [{"name": "left_hip", "x": ..., "y": ..., "z": ...}, ...]}
    """
    landmarks_list = []
    for idx, name in enumerate(LANDMARK_NAMES):
        lm = pose_landmarks[idx]
        landmarks_list.append({
            "name": name,
            "x": lm.x,
            "y": lm.y,
            "z": lm.z,
        })
    return {"landmarks": landmarks_list}


def draw_landmarks_on_frame(frame, pose_landmarks):
    """Draw pose landmarks and connections on the frame using OpenCV."""
    h, w = frame.shape[:2]

    connections = [
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (24, 26), (26, 28),
        (27, 29), (27, 31), (28, 30), (28, 32),
        (0, 1), (0, 4), (1, 2), (2, 3), (4, 5), (5, 6),
        (9, 10),
    ]
    for start_idx, end_idx in connections:
        p1 = pose_landmarks[start_idx]
        p2 = pose_landmarks[end_idx]
        x1, y1 = int(p1.x * w), int(p1.y * h)
        x2, y2 = int(p2.x * w), int(p2.y * h)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 128), 2)

    for lm in pose_landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 4, (0, 200, 255), -1)


def draw_results_on_frame(frame, sport, features, prediction, category,
                          frame_num, total_frames, progress):
    """Draw analysis results on frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    panel_w = 340
    cv2.rectangle(overlay, (0, 0), (panel_w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    label = sport.upper().replace("_", " ")
    cv2.putText(frame, f"[{label}] ANALYSIS", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 200, 255), 2)

    bar_x, bar_y, bar_w, bar_h = 10, 55, panel_w - 20, 12
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + int(bar_w * progress), bar_y + bar_h), (0, 200, 255), -1)
    cv2.putText(frame, f"Frame {frame_num}/{total_frames}",
                (bar_x, bar_y + bar_h + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

    if features is not None and prediction is not None:
        y_pos = 110
        feature_names = LONG_JUMP_FEATURES if sport == "long_jump" else HIGH_JUMP_FEATURES
        target_name = "Distance" if sport == "long_jump" else "Height"

        cv2.putText(frame, "BIOMECHANICAL FEATURES:", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        y_pos += 25

        for name, val in zip(feature_names, features):
            short = name.replace("_", " ").title()[:20]
            cv2.putText(frame, f"  {short}: {val:.3f}", (10, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 220, 255), 1)
            y_pos += 22

        y_pos += 20
        cv2.putText(frame, "PREDICTION:", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 2)
        y_pos += 30
        cv2.putText(frame, f"  {target_name}: {prediction:.2f} m", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y_pos += 30

        cat_color = CATEGORY_COLORS.get(category, (200, 200, 200))
        cv2.putText(frame, f"  Level: {category}", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, cat_color, 2)

    return frame


def generate_feedback(sport: str, features: np.ndarray, prediction: float) -> list:
    """Generate coaching feedback based on features."""
    feedback = []
    if sport == "long_jump":
        names = ["Takeoff Angle", "Horiz. Velocity", "Flight Time",
                 "Knee Power", "COM Height", "Landing Stability"]
        ideals = [(18, 22), (9.5, 11.5), (0.85, 1.05), (0.75, 0.95), (0.75, 0.90), (0.05, 0.25)]
    else:
        names = ["Takeoff Angle", "Vert. Velocity", "COM Peak Height",
                 "Arch Angle", "Arm Swing", "Curve Efficiency"]
        ideals = [(65, 75), (3.5, 4.5), (0.80, 0.95), (135, 145), (2.5, 3.5), (0.70, 0.90)]

    for i, (name, (lo, hi)) in enumerate(zip(names, ideals)):
        val = features[i]
        if val < lo:
            feedback.append(f"{name} is LOW ({val:.2f}) - target range: {lo}-{hi}")
        elif val > hi:
            feedback.append(f"{name} is HIGH ({val:.2f}) - target range: {lo}-{hi}")
        else:
            feedback.append(f"{name} is GOOD ({val:.2f})")
    return feedback


def main():
    parser = argparse.ArgumentParser(description="Analyze athlete performance from MP4 video")
    parser.add_argument("--video", required=True, help="Path to input MP4 video")
    parser.add_argument("--sport", choices=["long_jump", "high_jump"],
                        required=True, help="Sport to analyze")
    parser.add_argument("--output", default=None,
                        help="Path for annotated output video (default: output/<name>_analyzed.mp4)")
    parser.add_argument("--report", default=None,
                        help="Path for JSON report (default: output/<name>_report.json)")
    parser.add_argument("--show", action="store_true",
                        help="Display video while processing")
    parser.add_argument("--fps", type=float, default=None,
                        help="Override video FPS for feature extraction")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"[ERROR] Video not found: {video_path}")
        sys.exit(1)

    # Check model file
    if not MODEL_PATH.exists():
        print(f"[ERROR] Pose model not found: {MODEL_PATH}")
        print("  Download it first (see run_camera.py for instructions).")
        sys.exit(1)

    stem = video_path.stem
    output_video = Path(args.output) if args.output else OUTPUT_DIR / f"{stem}_analyzed.mp4"
    report_path = Path(args.report) if args.report else OUTPUT_DIR / f"{stem}_report.json"

    print(f"\n{'='*60}")
    print(f"  VIDEO ANALYSIS - {args.sport.upper().replace('_', ' ')}")
    print(f"{'='*60}")
    print(f"  Input:  {video_path}")
    print(f"  Output: {output_video}")
    print(f"  Report: {report_path}")

    # Load ML model
    model, scaler = load_model(args.sport)

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        sys.exit(1)

    vid_fps = args.fps if args.fps else cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"  Resolution: {width}x{height} @ {vid_fps:.1f} FPS")
    print(f"  Total frames: {total_frames}")
    print(f"  Duration: {total_frames / vid_fps:.1f}s")

    # Feature extractor
    extractor = BiomechanicalFeatureExtractor(fps=vid_fps)

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video), fourcc, vid_fps, (width, height))

    # --- Phase 1: Extract poses from all frames ---
    print(f"\n  [PHASE 1] Extracting poses from {total_frames} frames...")

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = PoseLandmarker.create_from_options(options)

    all_keypoints = []
    frame_num = 0
    t0 = time.time()
    frame_interval_ms = int(1000 / vid_fps)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_num += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = frame_num * frame_interval_ms

        results = landmarker.detect_for_video(mp_image, timestamp_ms)

        if results.pose_landmarks and len(results.pose_landmarks) > 0:
            frame_data = landmarks_to_frame_data(results.pose_landmarks[0])
            all_keypoints.append(frame_data)

        if frame_num % 50 == 0 or frame_num == total_frames:
            pct = frame_num / total_frames * 100
            elapsed = time.time() - t0
            print(f"    {frame_num}/{total_frames} ({pct:.0f}%) - {elapsed:.1f}s elapsed")

    extract_time = time.time() - t0
    print(f"  [DONE] Extracted {len(all_keypoints)} pose frames in {extract_time:.1f}s")
    landmarker.close()

    # --- Phase 2: Extract features ---
    print(f"\n  [PHASE 2] Computing biomechanical features...")
    if len(all_keypoints) < 5:
        print("[ERROR] Not enough pose frames detected (need >= 5)")
        cap.release()
        writer.release()
        sys.exit(1)

    if args.sport == "long_jump":
        features = extractor.extract_long_jump_features(all_keypoints)
    else:
        features = extractor.extract_high_jump_features(all_keypoints)

    feature_names = LONG_JUMP_FEATURES if args.sport == "long_jump" else HIGH_JUMP_FEATURES
    target_name = "Distance" if args.sport == "long_jump" else "Height"

    print(f"  Features:")
    for name, val in zip(feature_names, features):
        print(f"    {name:25s}: {val:.4f}")

    # --- Phase 3: Predict ---
    print(f"\n  [PHASE 3] Running prediction...")
    prediction = predict_performance(features, args.sport, model, scaler)
    category = categorize_athlete(args.sport, prediction)

    print(f"\n  {'='*45}")
    print(f"  PREDICTION: {target_name} = {prediction:.2f} m")
    print(f"  LEVEL:      {category}")
    print(f"  {'='*45}")

    # --- Phase 4: Generate annotated video ---
    print(f"\n  [PHASE 4] Writing annotated video...")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_num = 0

    options2 = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker2 = PoseLandmarker.create_from_options(options2)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_num += 1
        progress = frame_num / total_frames

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = frame_num * frame_interval_ms
        results = landmarker2.detect_for_video(mp_image, timestamp_ms)

        if results.pose_landmarks and len(results.pose_landmarks) > 0:
            draw_landmarks_on_frame(frame, results.pose_landmarks[0])

        frame = draw_results_on_frame(
            frame, args.sport, features, prediction, category,
            frame_num, total_frames, progress
        )

        writer.write(frame)

        if args.show:
            cv2.imshow("Video Analysis", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    landmarker2.close()
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"  [SAVED] Annotated video: {output_video}")

    # --- Phase 5: Generate report ---
    print(f"\n  [PHASE 5] Generating analysis report...")
    feedback = generate_feedback(args.sport, features, prediction)

    report = {
        "analysis": {
            "sport": args.sport,
            "input_video": str(video_path),
            "timestamp": datetime.now().isoformat(),
            "video_fps": vid_fps,
            "total_frames": total_frames,
            "pose_frames_detected": len(all_keypoints),
            "duration_seconds": round(total_frames / vid_fps, 2),
        },
        "features": {
            name: round(float(val), 6)
            for name, val in zip(feature_names, features)
        },
        "prediction": {
            target_name.lower(): round(float(prediction), 3),
            "athlete_category": category,
        },
        "feedback": feedback,
        "output_files": {
            "annotated_video": str(output_video),
            "report": str(report_path),
        },
    }

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  [SAVED] Report: {report_path}")

    print(f"\n  {'='*45}")
    print(f"  COACHING FEEDBACK")
    print(f"  {'='*45}")
    for fb in feedback:
        status = "[+]" if "GOOD" in fb else "[-]"
        print(f"    {status} {fb}")
    print(f"  {'='*45}")

    print(f"\n  [COMPLETE]")
    print(f"    Video:  {output_video}")
    print(f"    Report: {report_path}")
    print()


if __name__ == "__main__":
    main()
