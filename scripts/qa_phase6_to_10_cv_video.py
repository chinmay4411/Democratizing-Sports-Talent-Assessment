"""
QA Phases 6, 7, 8, 9, 10:
  - Phase 6: MediaPipe Pose estimation audit (MP4, WebM, Jump-Broadcast/Skijump masks,
             lighting/resolution/flip robustness, per-joint visibility, overlay screenshots)
  - Phase 7: Feature extraction controlled analytical math & edge-case tests
  - Phase 8: Video format, corrupted/short/empty/no-person/black-frame handling via Flask /analyze
  - Phase 9 & 10: Long Jump & High Jump workflow separation & failure mode inspection
"""

import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import psutil

ROOT = Path(r"C:\code\sports-biomechanics-ai")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from app import app as flask_app
from src.pose_extractor import PoseExtractor
from src.feature_engineering import BiomechanicalFeatureExtractor, extract_advanced_long_jump_features
from src.pipeline.physics_features import extract_all_features
from src.pipeline.preprocessing import preprocess_pipeline
from src.utils import calculate_angle

LOG_DIR = ROOT / "reports" / "logs"
SHOT_DIR = ROOT / "reports" / "screenshots"
LOG_DIR.mkdir(parents=True, exist_ok=True)
SHOT_DIR.mkdir(parents=True, exist_ok=True)


def run_phase6_pose():
    pose_mp = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    # 1. Run PoseExtractor on real AthletePose3D example.mp4 (first 90 frames) & live webcam .webm (first 90 frames)
    sources = [
        ("athletepose3d_example_mp4", ROOT / "datasetsml" / "AthletePose3D-main" / "fig" / "example.mp4"),
        ("webcam_recording_webm", ROOT / "uploads" / "20261023_000651_live_recorded.webm"),
    ]
    key_joints = [
        "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle",
        "left_heel", "right_heel", "left_foot_index", "right_foot_index"
    ]
    video_pose_stats = []
    saved_sample_frame = None

    for label, vpath in sources:
        cap = cv2.VideoCapture(str(vpath))
        pose = pose_mp.Pose(static_image_mode=False, model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        n_read, n_det = 0, 0
        joint_vis = {j: [] for j in key_joints}
        lr_asym = []
        idx_map = {v: k for k, v in PoseExtractor.LANDMARK_NAMES.items()}
        t0 = time.perf_counter()

        while cap.isOpened() and n_read < 90:
            ret, frame = cap.read()
            if not ret:
                break
            n_read += 1
            if frame.shape[1] > 640:
                s = 640.0 / frame.shape[1]
                frame = cv2.resize(frame, (640, int(frame.shape[0] * s)))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if res.pose_landmarks:
                n_det += 1
                lms = res.pose_landmarks.landmark
                for j in key_joints:
                    joint_vis[j].append(float(lms[idx_map[j]].visibility))
                # Left vs right shin length ratio asymmetry normalized by torso length
                lh = np.array([lms[23].x, lms[23].y])
                rh = np.array([lms[24].x, lms[24].y])
                ls = np.array([lms[11].x, lms[11].y])
                rs = np.array([lms[12].x, lms[12].y])
                la = np.array([lms[27].x, lms[27].y])
                ra = np.array([lms[28].x, lms[28].y])
                lk = np.array([lms[25].x, lms[25].y])
                rk = np.array([lms[26].x, lms[26].y])
                torso = np.linalg.norm(0.5 * (ls + rs) - 0.5 * (lh + rh))
                if torso > 0.05:
                    l_shin = np.linalg.norm(lk - la)
                    r_shin = np.linalg.norm(rk - ra)
                    lr_asym.append(abs(l_shin - r_shin) / torso)
                if label == "athletepose3d_example_mp4" and n_read in (15, 35) and saved_sample_frame is None:
                    saved_sample_frame = frame.copy()
                    ann = frame.copy()
                    mp_draw.draw_landmarks(
                        ann, res.pose_landmarks, pose_mp.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
                    )
                    cv2.imwrite(str(SHOT_DIR / "pose_example_mp4_overlay.png"), ann)

        elapsed = time.perf_counter() - t0
        cap.release()
        pose.close()

        joint_summary = {
            j: {
                "mean_vis": round(float(np.mean(v)), 4) if v else 0.0,
                "pct_visible_ge_0.5": round(float(np.mean(np.array(v) >= 0.5) * 100.0), 1) if v else 0.0,
            }
            for j, v in joint_vis.items()
        }
        video_pose_stats.append({
            "source": label,
            "frames_tested": n_read,
            "frames_with_pose": n_det,
            "detection_rate_pct": round(100.0 * n_det / max(1, n_read), 2),
            "fps": round(n_read / max(elapsed, 1e-6), 2),
            "mean_lr_shin_asymmetry_norm_torso": round(float(np.mean(lr_asym)), 4) if lr_asym else None,
            "joint_visibility_summary": joint_summary,
        })

    # 2. Robustness test (Resolution, Lighting / Gamma, Flip) on saved real frame
    robustness = []
    if saved_sample_frame is not None:
        pose_static = pose_mp.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.3)
        variants = [
            ("baseline_640w", saved_sample_frame),
            ("low_res_320w", cv2.resize(saved_sample_frame, (320, int(saved_sample_frame.shape[0] * 320 / saved_sample_frame.shape[1])))),
            ("dark_lighting_0.35x", np.clip(saved_sample_frame.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)),
            ("bright_overexposed_1.7x", np.clip(saved_sample_frame.astype(np.float32) * 1.7, 0, 255).astype(np.uint8)),
            ("horizontal_flip", cv2.flip(saved_sample_frame, 1)),
        ]
        panels = []
        base_lms = None
        for vname, img in variants:
            res = pose_static.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            detected = res.pose_landmarks is not None
            mean_v = round(float(np.mean([l.visibility for l in res.pose_landmarks.landmark])), 4) if detected else 0.0
            drift = None
            if detected:
                pts = np.array([[l.x, l.y] for l in res.pose_landmarks.landmark])
                if vname == "baseline_640w":
                    base_lms = pts
                    drift = 0.0
                elif base_lms is not None and vname != "horizontal_flip":
                    drift = round(float(np.mean(np.linalg.norm(pts - base_lms, axis=1))), 4)
            robustness.append({
                "condition": vname,
                "resolution": f"{img.shape[1]}x{img.shape[0]}",
                "pose_detected": detected,
                "mean_visibility": mean_v,
                "mean_2d_drift_vs_baseline": drift,
            })
            vis_img = cv2.resize(img, (320, 240))
            if detected:
                mp_draw.draw_landmarks(vis_img, res.pose_landmarks, pose_mp.POSE_CONNECTIONS)
            cv2.putText(vis_img, f"{vname} ({'OK' if detected else 'FAIL'} v={mean_v:.2f})", (6, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 128), 1)
            panels.append(vis_img)
        pose_static.close()
        strip = np.hstack(panels[:4])
        cv2.imwrite(str(SHOT_DIR / "pose_lighting_resolution_robustness.png"), strip)

    # 3. Test Jump-Broadcast & Skijump segmentation masks availability (RGB frames not in zip)
    seg_jb_dir = ROOT / "data" / "jump-broadcast" / "jump-broadcast" / "segmentations"
    seg_sj_dir = ROOT / "data" / "youtube_skijump_dataset" / "youtube_skijump_dataset" / "segmentations"
    seg_jb_sample = sorted(seg_jb_dir.glob("*.png"))[:20]
    seg_sj_sample = sorted(seg_sj_dir.glob("*.png"))[:20]
    pose_mask = pose_mp.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.3)
    jb_mask_det, sj_mask_det = 0, 0
    for p in seg_jb_sample:
        im = cv2.imread(str(p))
        if im is not None:
            r = pose_mask.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            if r.pose_landmarks:
                jb_mask_det += 1
    for p in seg_sj_sample:
        im = cv2.imread(str(p))
        if im is not None:
            r = pose_mask.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            if r.pose_landmarks:
                sj_mask_det += 1
    pose_mask.close()

    return {
        "video_pose_audit": video_pose_stats,
        "robustness_perturbations": robustness,
        "external_archives_rgb_audit": {
            "jump_broadcast_rgb_frames_local": 0,
            "youtube_skijump_rgb_frames_local": 0,
            "note": "Downloaded zips include CSV keypoint annotations + DensePose body-part ID segmentation masks only; raw YouTube video frames must be fetched from video_download_links.txt.",
            "jb_silhouette_mask_mediapipe_detection_out_of_20": jb_mask_det,
            "sj_silhouette_mask_mediapipe_detection_out_of_20": sj_mask_det,
        },
        "screenshots": [
            "reports/screenshots/pose_example_mp4_overlay.png",
            "reports/screenshots/pose_lighting_resolution_robustness.png",
        ],
    }


def make_synthetic_frame(frame_id, hip, knee, ankle, shoulder_l, shoulder_r=None, wrist_l=None):
    lms = []
    coords = {
        "left_shoulder": shoulder_l,
        "right_shoulder": shoulder_r,
        "left_wrist": wrist_l if wrist_l is not None else [0.5, 0.3, 0.0],
        "left_hip": hip,
        "right_hip": [hip[0] + 0.04, hip[1], hip[2]],
        "left_knee": knee,
        "left_ankle": ankle,
    }
    idx_lookup = {name: idx for idx, name in PoseExtractor.LANDMARK_NAMES.items()}
    for name, c in coords.items():
        if c is not None:
            lms.append({"id": idx_lookup[name], "name": name, "x": c[0], "y": c[1], "z": c[2], "visibility": 0.99})
    return {"frame_id": frame_id, "timestamp": frame_id / 30.0, "landmarks": lms, "avg_visibility": 0.99}


def run_phase7_features():
    fe = BiomechanicalFeatureExtractor(fps=30.0)
    checks = []

    # 1. Exact 90-degree & 180-degree angle checks
    a90 = calculate_angle(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    a180 = calculate_angle(np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    checks.append({"test": "utils.calculate_angle_90_and_180", "actual": [round(float(a90), 4), round(float(a180), 4)], "expected": [90.0, 180.0], "status": "PASS" if abs(a90 - 90.0) < 1e-4 and abs(a180 - 180.0) < 1e-4 else "FAIL"})

    # 2. Controlled projectile long-jump sequence (45 frames: approach -> takeoff -> parabolic flight -> landing)
    seq = []
    for t in range(45):
        x = 0.1 + 0.015 * t
        if t < 15:
            ankle_y, hip_y = 0.90, 0.55
            knee = [x + 0.02, 0.72, 0.0]
        elif t < 35:
            u = (t - 15) / 20.0
            lift = 0.25 * 4 * u * (1 - u)
            ankle_y, hip_y = 0.80 - lift, 0.50 - lift
            knee = [x + 0.05, hip_y + 0.14, 0.0]
        else:
            ankle_y, hip_y = 0.90, 0.60
            knee = [x + 0.03, 0.75, 0.0]
        seq.append(make_synthetic_frame(
            t, hip=[x, hip_y, 0.0], knee=knee, ankle=[x, ankle_y, 0.0],
            shoulder_l=[x - 0.02, hip_y - 0.20, 0.0], shoulder_r=[x + 0.02, hip_y - 0.20, 0.0]
        ))

    lj_vec = fe.extract_long_jump_features(seq)
    expected_flight = 20 / 30.0
    checks.append({
        "test": "extract_long_jump_controlled_projectile",
        "actual": [round(float(v), 4) for v in lj_vec],
        "expected_flight_time_sec": round(expected_flight, 4),
        "has_nan": bool(np.isnan(lj_vec).any()),
        "status": "PASS" if (not np.isnan(lj_vec).any() and abs(lj_vec[2] - expected_flight) < 0.15) else "FAIL",
    })

    # 3. Missing left_shoulder / right_shoulder crash test
    seq_missing_sh = [
        make_synthetic_frame(i, hip=[0.3, 0.5, 0.0], knee=[0.3, 0.7, 0.0], ankle=[0.3, 0.9, 0.0],
                             shoulder_l=[0.3, 0.3, 0.0], shoulder_r=None)
        for i in range(10)
    ]
    seq_missing_both_sh = [
        make_synthetic_frame(i, hip=[0.3, 0.5, 0.0], knee=[0.3, 0.7, 0.0], ankle=[0.3, 0.9, 0.0],
                             shoulder_l=None, shoulder_r=None)
        for i in range(10)
    ]
    try:
        v_lj_miss = fe.extract_long_jump_features(seq_missing_both_sh)
        lj_miss_status = f"PASS ({v_lj_miss.tolist()})"
    except Exception as e:
        lj_miss_status = f"FAIL_CRASH: {type(e).__name__}: {e}"

    try:
        v_hj_miss = fe.extract_high_jump_features(seq_missing_sh)
        hj_miss_status = f"PASS ({v_hj_miss.tolist()})"
    except Exception as e:
        hj_miss_status = f"FAIL_CRASH: {type(e).__name__}: {e}"

    checks.append({"test": "missing_shoulders_long_jump", "status": "FAIL" if "CRASH" in lj_miss_status else "PASS", "detail": lj_miss_status})
    checks.append({"test": "missing_right_shoulder_high_jump", "status": "FAIL" if "CRASH" in hj_miss_status else "PASS", "detail": hj_miss_status})

    # 4. fps=0 guard check
    try:
        fe0 = BiomechanicalFeatureExtractor(fps=0.0)
        fps0_ok = False
        fps0_detail = f"UNEXPECTED_OK ({fe0.frame_time})"
    except ValueError as e:
        fps0_ok = True
        fps0_detail = f"PASS_REJECTED: {type(e).__name__}: {e}"
    except Exception as e:
        fps0_ok = False
        fps0_detail = f"FAIL_WRONG_EXC: {type(e).__name__}: {e}"
    checks.append({"test": "zero_fps_initialization", "status": "PASS" if fps0_ok else "FAIL", "detail": fps0_detail})

    # 5. Advanced multi-frame Long Jump feature extractor + 3D physics features
    adv = extract_advanced_long_jump_features(seq, fps=30.0)
    poses_3d = np.random.default_rng(7).normal(0.0, 0.3, size=(40, 17, 3)).astype(np.float32)
    prep_3d = preprocess_pipeline(poses_3d, 30.0)
    phys_3d = extract_all_features(prep_3d["poses_raw"], 30.0, prep_3d["takeoff_frame"])
    checks.append({
        "test": "advanced_lj_and_3d_physics_features",
        "adv_feature_count": len(adv),
        "phys_3d_shape": list(phys_3d.shape),
        "has_nan": bool(np.isnan(phys_3d).any()),
        "status": "PASS" if len(adv) >= 10 and phys_3d.shape == (15,) and not np.isnan(phys_3d).any() else "FAIL",
    })

    return checks


def make_test_videos(tmp_dir: Path):
    paths = {}
    # 1. Valid synthetic jumping figure AVI/MP4 (45 frames)
    for ext, fourcc_str in [("mp4", "mp4v"), ("avi", "XVID")]:
        p = tmp_dir / f"synth_jump.{ext}"
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        out = cv2.VideoWriter(str(p), fourcc, 30.0, (320, 240))
        for _ in range(30):
            out.write(np.zeros((240, 320, 3), dtype=np.uint8))
        out.release()
        paths[f"black_{ext}"] = p

    # 2. Very short 2-frame MP4
    p_short = tmp_dir / "short_2frames.mp4"
    out = cv2.VideoWriter(str(p_short), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    for _ in range(2):
        out.write(np.zeros((240, 320, 3), dtype=np.uint8))
    out.release()
    paths["short_2frames_mp4"] = p_short

    # 3. Corrupted MP4 bytes
    p_bad = tmp_dir / "corrupted.mp4"
    p_bad.write_bytes(b"NOT_A_REAL_VIDEO_STREAM_CORRUPTED_BYTES_000111")
    paths["corrupted_mp4"] = p_bad

    # 4. Empty 0-byte MP4
    p_empty = tmp_dir / "empty.mp4"
    p_empty.write_bytes(b"")
    paths["empty_mp4"] = p_empty

    return paths


def run_phase8_to_10_video_and_sports():
    client = flask_app.test_client()
    proc = psutil.Process(os.getpid())
    video_tests = []

    def test_upload(name, path_or_bytes, fname, sport="long_jump", expected_ok=True):
        mem_before = proc.memory_info().rss / (1024 * 1024)
        t0 = time.perf_counter()
        if isinstance(path_or_bytes, Path):
            with open(path_or_bytes, "rb") as f:
                r = client.post("/analyze", data={"sport": sport, "video": (f, fname)}, content_type="multipart/form-data")
        else:
            r = client.post("/analyze", data={"sport": sport, "video": (io.BytesIO(path_or_bytes), fname)}, content_type="multipart/form-data")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mem_after = proc.memory_info().rss / (1024 * 1024)
        try:
            payload = r.get_json()
        except Exception:
            payload = {"raw": r.data[:200].decode("utf-8", errors="ignore")}

        ok = (r.status_code == 200) if expected_ok else (r.status_code in (400, 422))
        video_tests.append({
            "case": name,
            "sport": sport,
            "http_status": r.status_code,
            "expected_ok": expected_ok,
            "status": "PASS" if ok else "FAIL",
            "wall_ms": elapsed_ms,
            "rss_mb_after": round(mem_after, 1),
            "rss_delta_mb": round(mem_after - mem_before, 2),
            "predicted_value": payload.get("score_details", {}).get("predicted_value") if isinstance(payload, dict) else None,
            "data_quality": payload.get("data_quality") if isinstance(payload, dict) else None,
            "model_info": {
                "type": payload.get("model_info", {}).get("type"),
                "version": payload.get("model_info", {}).get("version"),
            } if isinstance(payload, dict) and payload.get("model_info") else None,
            "error_message": payload.get("error") if isinstance(payload, dict) else None,
        })

    # Real MP4 (AthletePose3D ski example, ~2.5s)
    mp4_real = ROOT / "datasetsml" / "AthletePose3D-main" / "fig" / "example.mp4"
    if mp4_real.exists():
        test_upload("real_mp4_example_long_jump", mp4_real, "qa_example_lj.mp4", "long_jump", True)
        test_upload("real_mp4_example_high_jump", mp4_real, "qa_example_hj.mp4", "high_jump", True)

    # Second distinct real webcam recording (6.6MB)
    webm2 = ROOT / "uploads" / "20261024_114130_live_recorded.webm"
    if webm2.exists():
        test_upload("real_webm_114130_long_jump", webm2, "qa_webm2_lj.webm", "long_jump", True)

    # 25-byte degenerate webm stub (already present in uploads/)
    stub_webm = ROOT / "uploads" / "live_rec_20261022_233753_recording.webm"
    if stub_webm.exists():
        test_upload("degenerate_25B_webm_stub", stub_webm, "qa_stub.webm", "long_jump", False)

    # Synthetic negative & edge-case video files
    with tempfile.TemporaryDirectory() as td:
        vpaths = make_test_videos(Path(td))
        test_upload("black_frames_no_athlete_mp4", vpaths["black_mp4"], "qa_black.mp4", "long_jump", False)
        test_upload("black_frames_no_athlete_avi", vpaths["black_avi"], "qa_black.avi", "long_jump", False)
        test_upload("ultra_short_2frame_mp4", vpaths["short_2frames_mp4"], "qa_short.mp4", "long_jump", False)
        test_upload("corrupted_bytes_mp4", vpaths["corrupted_mp4"], "qa_corrupt.mp4", "long_jump", False)
        test_upload("empty_0B_mp4", vpaths["empty_mp4"], "qa_empty.mp4", "long_jump", False)
        test_upload("invalid_extension_txt", b"hello", "qa_invalid.txt", "long_jump", False)

    return video_tests


def main():
    p6 = run_phase6_pose()
    p7 = run_phase7_features()
    p8_10 = run_phase8_to_10_video_and_sports()
    out = {
        "phase6_pose_estimation": p6,
        "phase7_feature_engineering": p7,
        "phase8_to_10_video_and_jump_workflows": p8_10,
    }
    out_file = LOG_DIR / "qa_phase6_to_10_results.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_file}")
    print("\n--- PHASE 7 FEATURE CHECKS ---")
    for c in p7:
        print(f"  [{c['status']}] {c['test']}: {c.get('detail', '')}")
    print("\n--- PHASE 8-10 VIDEO EDGE TESTS ---")
    for v in p8_10:
        print(f"  [{v['status']}] {v['case']} -> HTTP {v['http_status']} ({v['wall_ms']} ms) pred={v['predicted_value']} err={v['error_message']}")


if __name__ == "__main__":
    main()

