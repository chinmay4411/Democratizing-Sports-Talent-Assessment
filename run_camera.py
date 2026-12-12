"""
Live webcam inference for athlete performance analysis.

Uses MediaPipe PoseLandmarker (Tasks API) for real-time pose extraction,
extracts biomechanical features, and predicts performance using trained
ensemble models.

Usage:
    python run_camera.py --sport long_jump
    python run_camera.py --sport high_jump
    python run_camera.py --sport long_jump --camera 1

Controls:
    q     - Quit
    s     - Toggle sport (long_jump <-> high_jump)
    r     - Reset collected frames
    SPACE - Capture/analyze current buffer
"""
import cv2
import mediapipe as mp
import numpy as np
import pickle
import argparse
import sys
import time
from pathlib import Path
from collections import deque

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
PoseLandmarksConnections = mp.tasks.vision.PoseLandmarksConnections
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

LONG_JUMP_FEATURES = [
    "takeoff_angle", "horizontal_velocity", "flight_time",
    "knee_power_index", "com_max_height", "landing_stability",
]
HIGH_JUMP_FEATURES = [
    "takeoff_angle", "vertical_velocity", "com_peak_height",
    "arch_angle", "arm_swing_speed", "curve_efficiency",
]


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
    """Classify athlete level based on predicted performance."""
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
    landmarks = pose_landmarks

    # Draw connections
    connections = [
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # arms
        (11, 23), (12, 24), (23, 24),  # torso
        (23, 25), (25, 27), (24, 26), (26, 28),  # legs
        (27, 29), (27, 31), (28, 30), (28, 32),  # feet
        (0, 1), (0, 4), (1, 2), (2, 3), (4, 5), (5, 6),  # face
        (9, 10),  # mouth
    ]
    for start_idx, end_idx in connections:
        p1 = landmarks[start_idx]
        p2 = landmarks[end_idx]
        x1, y1 = int(p1.x * w), int(p1.y * h)
        x2, y2 = int(p2.x * w), int(p2.y * h)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 128), 2)

    # Draw landmarks
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 4, (0, 200, 255), -1)


def color_for_category(cat: str):
    """Color code by athlete category."""
    return {
        "Olympic/Elite": (0, 255, 100),
        "National": (0, 220, 255),
        "College": (255, 200, 0),
        "High School": (0, 150, 255),
        "Amateur": (100, 100, 255),
    }.get(cat, (200, 200, 200))


def draw_overlay(frame, sport, features, prediction, category, fps_val, collecting):
    """Draw analysis overlay on camera frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    panel_w = 340
    cv2.rectangle(overlay, (0, 0), (panel_w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    color_title = (0, 200, 255)
    label = sport.upper().replace("_", " ")
    cv2.putText(frame, f"[{label}]", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color_title, 2)

    cv2.putText(frame, f"FPS: {fps_val:.0f}", (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    status_color = (0, 255, 100) if collecting else (100, 100, 255)
    status_text = "RECORDING..." if collecting else "Press SPACE to analyze"
    cv2.putText(frame, status_text, (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 1)

    if features is not None and prediction is not None:
        y_pos = 130
        feature_names = LONG_JUMP_FEATURES if sport == "long_jump" else HIGH_JUMP_FEATURES
        target_name = "Distance" if sport == "long_jump" else "Height"

        cv2.putText(frame, "FEATURES:", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        y_pos += 25

        for name, val in zip(feature_names, features):
            short_name = name.replace("_", " ").title()[:18]
            cv2.putText(frame, f"  {short_name}: {val:.3f}", (10, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 255), 1)
            y_pos += 22

        y_pos += 15
        cv2.putText(frame, f"PREDICTION:", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 2)
        y_pos += 30
        cv2.putText(frame, f"  {target_name}: {prediction:.2f} m", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y_pos += 30
        cv2.putText(frame, f"  Level: {category}", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_for_category(category), 2)

    y_bot = h - 20
    cv2.putText(frame, "Q:Quit  S:Switch Sport  SPACE:Analyze  R:Reset",
                (10, y_bot), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)

    return frame


def main():
    parser = argparse.ArgumentParser(description="Live camera athlete analysis")
    parser.add_argument("--sport", choices=["long_jump", "high_jump"],
                        default="long_jump", help="Sport to analyze")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (default: 0)")
    parser.add_argument("--buffer-size", type=int, default=90,
                        help="Frame buffer size for analysis (default: 90)")
    args = parser.parse_args()

    sport = args.sport
    print(f"\n{'='*55}")
    print(f"  LIVE CAMERA - {sport.upper().replace('_', ' ')} ANALYSIS")
    print(f"{'='*55}")

    # Check model file
    if not MODEL_PATH.exists():
        print(f"[ERROR] Pose model not found: {MODEL_PATH}")
        print("  Download it with:")
        print("  python -c \"import urllib.request; urllib.request.urlretrieve("
              "'https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
              "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task', "
              "'models/pose_landmarker_heavy.task')\"")
        sys.exit(1)

    # Load ML model
    model, scaler = load_model(sport)

    # Feature extractor
    fps = 30.0
    extractor = BiomechanicalFeatureExtractor(fps=fps)

    # Open camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.camera}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print(f"\n  Camera opened: index {args.camera}")
    print(f"  Sport: {sport}")
    print(f"  Buffer size: {args.buffer_size} frames")
    print(f"\n  Controls:")
    print(f"    SPACE - Capture + analyze")
    print(f"    S     - Switch sport")
    print(f"    R     - Reset buffer")
    print(f"    Q     - Quit")
    print()

    frame_buffer = deque(maxlen=args.buffer_size)
    features = None
    prediction = None
    category = None
    collecting = False
    prev_time = time.time()
    fps_val = 0.0

    # Create PoseLandmarker (VIDEO mode for frame-by-frame)
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = PoseLandmarker.create_from_options(options)
    timestamp_ms = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # FPS calculation
        now = time.time()
        fps_val = 0.9 * fps_val + 0.1 * (1.0 / (now - prev_time + 1e-8))
        prev_time = now

        # Process pose with MediaPipe Tasks API
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms += 33  # ~30fps
        results = landmarker.detect_for_video(mp_image, timestamp_ms)

        # Draw pose skeleton
        if results.pose_landmarks and len(results.pose_landmarks) > 0:
            pose_landmarks = results.pose_landmarks[0]
            draw_landmarks_on_frame(frame, pose_landmarks)

            # Collect landmark data if recording
            if collecting:
                frame_data = landmarks_to_frame_data(pose_landmarks)
                frame_buffer.append(frame_data)

                if len(frame_buffer) >= args.buffer_size:
                    collecting = False
                    print(f"  [ANALYZE] Processing {len(frame_buffer)} frames...")

                    keypoints_data = list(frame_buffer)
                    if sport == "long_jump":
                        features = extractor.extract_long_jump_features(keypoints_data)
                    else:
                        features = extractor.extract_high_jump_features(keypoints_data)

                    prediction = predict_performance(features, sport, model, scaler)
                    category = categorize_athlete(sport, prediction)
                    target_name = "Distance" if sport == "long_jump" else "Height"
                    print(f"  [RESULT] {target_name}: {prediction:.2f}m | Level: {category}")

        frame = draw_overlay(frame, sport, features, prediction, category, fps_val, collecting)
        cv2.imshow("Athlete Performance Analyzer", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            sport = "high_jump" if sport == "long_jump" else "long_jump"
            model, scaler = load_model(sport)
            features, prediction, category = None, None, None
            frame_buffer.clear()
            print(f"  [SWITCH] Sport: {sport}")
        elif key == ord(" "):
            if not collecting:
                collecting = True
                frame_buffer.clear()
                features, prediction, category = None, None, None
                print(f"  [RECORDING] Collecting frames...")
            else:
                collecting = False
                if len(frame_buffer) >= 5:
                    print(f"  [ANALYZE] Processing {len(frame_buffer)} frames...")
                    keypoints_data = list(frame_buffer)
                    if sport == "long_jump":
                        features = extractor.extract_long_jump_features(keypoints_data)
                    else:
                        features = extractor.extract_high_jump_features(keypoints_data)
                    prediction = predict_performance(features, sport, model, scaler)
                    category = categorize_athlete(sport, prediction)
                    target_name = "Distance" if sport == "long_jump" else "Height"
                    print(f"  [RESULT] {target_name}: {prediction:.2f}m | Level: {category}")
                else:
                    print(f"  [WARN] Need at least 5 frames, got {len(frame_buffer)}")
        elif key == ord("r"):
            frame_buffer.clear()
            features, prediction, category = None, None, None
            collecting = False
            print("  [RESET] Buffer cleared")

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("\n[DONE] Camera released.")


if __name__ == "__main__":
    main()
