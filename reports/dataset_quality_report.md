# Dataset Quality & Integrity Report

**Evidence Logs:** [qa_phase2_to_5_results.json](file:///C:/code/sports-biomechanics-ai/reports/logs/qa_phase2_to_5_results.json), [qa_phase6_to_10_results.json](file:///C:/code/sports-biomechanics-ai/reports/logs/qa_phase6_to_10_results.json), [qa_phase6_robustness.json](file:///C:/code/sports-biomechanics-ai/reports/logs/qa_phase6_robustness.json)

---

## 1. Structured Dataset Inventory & Quality Checks

| Dataset | Source / Category | Rows | Cols | Missing | Duplicates | Inf Values | Split / Athlete Overlap | Target / Notes |
|---|---|---:|---:|---:|---:|---:|---|---|
| [long_jump_training_data.csv](file:///C:/code/sports-biomechanics-ai/data/long_jump_training_data.csv) | Synthetic tabular (`35,249 B`) | 250 | 8 | 0 | 0 | 0 | Canonical 174 / 38 / 38 (`seed=42`) | `distance` `[5.819, 8.80] m` (mean `7.5062`, std `0.594`); classes `{National: 117, Olympic/Elite: 83, College: 48, High School: 2}`; `1` 3-SD outlier in `landing_stability` |
| [high_jump_training_data.csv](file:///C:/code/sports-biomechanics-ai/data/high_jump_training_data.csv) | Synthetic tabular (`34,988 B`) | 250 | 8 | 0 | 0 | 0 | Canonical 174 / 38 / 38 (`seed=42`) | `height` `[1.9304, 2.50] m` (mean `2.2136`, std `0.1222`); classes `{National: 137, Olympic/Elite: 91, College: 22}`; `0` 3-SD outliers |
| [unified_jump_broadcast_keypoints.csv](file:///C:/code/sports-biomechanics-ai/data/unified_jump_broadcast_keypoints.csv) | External real broadcast pose CSV (`354,045 B`) | 1,927 | 45 | 0 | 0 | 0 | `146` train / `8` val athletes; **0 athlete overlap, 0 frame overlap** | `1,805` train / `122` val frames; no distance labels |
| [unified_skijump_body_keypoints.csv](file:///C:/code/sports-biomechanics-ai/data/unified_skijump_body_keypoints.csv) | External real broadcast pose CSV (`426,702 B`) | 2,307 | 45 | 0 | 0 | 0 | `110` train / `7` val athletes; **0 athlete overlap, 0 frame overlap** | `2,159` train / `148` val frames; ski jumping, no long-jump distance labels |
| [skijump_equipment_keypoints.csv](file:///C:/code/sports-biomechanics-ai/data/skijump_equipment_keypoints.csv) | External ski equipment keypoints (`218,692 B`) | 2,307 | 17 | 0 | 0 | 0 | `110` train / `7` val athletes; **0 overlap** | 4 ski endpoints (`rsti`, `rsta`, `lsti`, `lsta`) |
| [real_world_manifest_template.csv](file:///C:/code/sports-biomechanics-ai/data/real_world_manifest_template.csv) | Template schema (`190 B`) | 0 | 14 | 0 | 0 | 0 | N/A | Placeholder only; `real_world_long_jump.csv` and `real_world_high_jump.csv` do not exist |

---

## 2. Production Database & Upload Folder Audit

- **SQLite Production Database ([data/sports_ai.db](file:///C:/code/sports-biomechanics-ai/data/sports_ai.db)):**
  - `users`: 20 | `athlete_profiles`: 18 | `assessments`: 6 | `biomechanical_metrics`: 6 | `assessment_reports`: 6 | `training_sessions`: 7 | `model_evaluations`: 4 | `model_versions`: 0 | **`model_evaluations_verified_gt`: 0**
- **Local Video Captures ([uploads/](file:///C:/code/sports-biomechanics-ai/uploads)):**
  - Inspected at baseline audit: `20` `.webm` files (`7` degenerate `25 B` empty stubs from interrupted browser sessions, `13` non-empty webcam recordings, `0` distance-labeled ground-truth trials).

---

## 3. External Archives (`jump-broadcast.zip` & `youtube_skijump_dataset.zip`) Reality Audit

- **RGB Frame Audit:** Both unpacked directories contain **0 RGB broadcast frames** locally (`jump_broadcast_rgb_frames_local = 0`, `youtube_skijump_rgb_frames_local = 0`). As documented in [data/jump-broadcast/jump-broadcast/Readme.md](file:///C:/code/sports-biomechanics-ai/data/jump-broadcast/jump-broadcast/Readme.md) and [data/youtube_skijump_dataset/youtube_skijump_dataset/Readme.md](file:///C:/code/sports-biomechanics-ai/data/youtube_skijump_dataset/youtube_skijump_dataset/Readme.md), the archives bundle CSV keypoint annotations (`×10` integer scale) and DensePose body-part ID grayscale masks; original broadcast video clips require downloading via `video_download_links.txt`.
- **MediaPipe Silhouette Detection Test on DensePose Masks:** On grayscale body-part ID masks (not textured RGB humans), `mp.solutions.pose` detected a skeleton on **6/20** Jump-Broadcast masks and **2/20** YouTube Skijump masks.
- **3-SD Keypoint Outliers:** `head_vis` (`73`), `r_elbow_vis` (`105`), `r_hand_vis` (`107`), `r_knee_vis` (`108`), `r_ankle_vis` (`134`) in Jump-Broadcast represent occasional occluded (`0.0`) limbs relative to high visibility counts, not NaN/corrupt values.

---

## 4. Pose Estimation & Video Domain Audit (Phase 6)

| Media Source | Frames Tested | Detected | Detection Rate | Measured Speed | Key Findings & Visual Artifacts |
|---|---:|---:|---:|---:|---|
| [AthletePose3D-main/fig/example.mp4](file:///C:/code/sports-biomechanics-ai/datasetsml/AthletePose3D-main/fig/example.mp4) | 90 | 0 | 0.0% | 13.83 FPS | **Not real human RGB video:** `1200x3600` 3-panel Matplotlib 3D wireframe plot ([example_mp4_frame15.png](file:///C:/code/sports-biomechanics-ai/reports/screenshots/example_mp4_frame15.png)) |
| `uploads/20261023_000651_live_recorded.webm` | 90 | 80 | 88.89% | 13.54 FPS | Real human webcam recording; mean L/R shin asymmetry `0.1398` (normalized by torso); `right_elbow` mean vis `0.381` (`32.5% >= 0.5`), knees/ankles `0.824–0.994` ([pose_webcam_overlay.png](file:///C:/code/sports-biomechanics-ai/reports/screenshots/pose_webcam_overlay.png)) |
| Perturbation Stress (`static_image_mode=True` on Frame 30) | 6 variants | 1 (`bright_1.7x`) | 16.7% | N/A | Dim frame `30` (`baseline_1280x720`, `resized_640x360`, `low_res_320x180`, `dark_0.35x`, `horizontal_flip`) failed single-frame detection without temporal tracking, whereas **`bright_1.7x` recovered detection with `mean_vis = 0.8412`** ([pose_lighting_resolution_robustness.png](file:///C:/code/sports-biomechanics-ai/reports/screenshots/pose_lighting_resolution_robustness.png)) |

### Critical Unit Compatibility Finding

`BiomechanicalFeatureExtractor` computes velocity (`du/dt`), displacement, and peak height (`1 - min_y`) in **normalized `[0, 1]` screen units**, whereas `long_jump_training_data.csv` (`horizontal_velocity ~5.5–11.5 m/s`, `com_max_height ~0.95–1.35 m`) and `high_jump_training_data.csv` use calibrated physical meters. Uncalibrated smartphone/webcam uploads therefore remain **Out-of-Distribution (`OOD_WARNING`)** until camera intrinsics or known-length runway calibration markers scale normalized coordinates into meters.
