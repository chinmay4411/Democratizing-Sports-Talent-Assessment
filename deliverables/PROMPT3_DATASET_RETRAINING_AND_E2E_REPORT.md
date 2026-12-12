# AI Sports Performance Assessment System: Dataset Audit, Pose Domain Transfer, Long-Jump Retraining & End-to-End Verification Report

**Project Title:** AI Sports Performance Assessment System (*Democratizing Sports Talent Assessment*)  
**Repository:** `https://github.com/chinmay4411/Democratizing-Sports-Talent-Assessment`  
**Local Workspace:** `C:\code\sports-biomechanics-ai`  
**Report Date:** November 30, 2026  

---

## 1. Executive Summary & Scientific Integrity Declaration

This technical evaluation report documents the integration and audit of two externally downloaded sports pose datasets (`data/jump-broadcast.zip` and `data/youtube_skijump_dataset.zip`), controlled cross-dataset pose localization transfer experiments, a 6-algorithm Long-Jump retraining comparison against the existing stacking ensemble, production API updates (`app.py`, `src/pose_extractor.py`), and full end-to-end (E2E) integration verification.

> **Research Integrity Notice:** Every experimental metric, dataset count, model parameter, and API verification row in this document is derived directly from executed scripts, CSV/JSON logs, and repository files. External broadcast pose datasets provide **2D anatomical keypoints only** (zero distance or bar-height measurements) and are strictly isolated from tabular regression targets. Because zero ground-truth distance-labeled real athlete videos exist in the repository (`assessments = 0 rows`), real-world hybrid experiments A/B/C are reported transparently as `INSUFFICIENT_REAL_WORLD_DATA`.

---

## 2. Audit of Downloaded Datasets (`jump-broadcast.zip` & `youtube_skijump_dataset.zip`)

Both downloaded archives were located inside `C:\code\sports-biomechanics-ai\data\`, extracted under `data/external/`, and audited via `scripts/integrate_external_pose_datasets.py` (`deliverables/results/external_pose_audit.json`).

### 2.1 Dataset Composition & Overlap Verification

| Audit Metric | `jump-broadcast.zip` | `youtube_skijump_dataset.zip` |
|---|---|---|
| **Archive Location & Size** | `data/jump-broadcast.zip` (9.5 MB) | `data/youtube_skijump_dataset.zip` (3.0 MB) |
| **Harmonized Output CSV** | `data/external/unified_jump_broadcast_keypoints.csv` | `data/external/unified_skijump_body_keypoints.csv` (+ `skijump_equipment_keypoints.csv`) |
| **True Dataset Provenance** | University of Augsburg MMC *Jump-Broadcast* (Long, High, Triple Jump) | Same Augsburg *Jump-Broadcast* family schema, but for Ski Jumping (not arbitrary YouTube clips) |
| **Loaded Labeled Frames** | **1,927** (`1,805 train` + `122 val`; archive total 2,403 annotated images) | **2,307** (`2,159 train` + `148 val`; archive total 2,867 annotated images) |
| **Athletes (Train / Val)** | `146 train` / `8 val` | `110 train` / `7 val` |
| **Train–Val Athlete Overlap** | **0 athletes** (verified leakage-free) | **0 athletes** (verified leakage-free) |
| **Slow-Motion Frames** | 41.26% | 19.51% |
| **Joint Visibility (`v=2` / `v=1` / `v=0`)** | 84.00% visible / 15.52% occluded / 0.47% invisible | 78.35% visible / 21.59% occluded / 0.06% invisible |
| **Ground-Truth Distance / Height Labels?** | **No (Pose keypoints & visibility only)** | **No (Pose + ski keypoints only)** |

### 2.2 Canonical 13-Joint Harmonization & Equipment Separation

Jump-Broadcast annotates 20 joints (`rwri`/`lwri`, `rhan`/`lhan`, heels, toes, neck), whereas Ski Jump annotates anatomical joints using `rhan`/`lhan` plus 4 ski-equipment keypoints (`rsti`, `rsta`, `lsti`, `lsta`). `scripts/integrate_external_pose_datasets.py` harmonizes both schemas into a shared **13-joint canonical body format** (`head`, `r_shoulder`, `r_elbow`, `r_hand`, `l_shoulder`, `l_elbow`, `l_hand`, `r_hip`, `r_knee`, `r_ankle`, `l_hip`, `l_knee`, `l_ankle`) while isolating all 2,307 ski-equipment rows into `data/external/skijump_equipment_keypoints.csv`.

Because neither archive includes jump distance (`m`) or bar clearance height (`m`), neither dataset is mixed with `data/long_jump_training_data.csv` or `data/high_jump_training_data.csv` during distance prediction training.

---

## 3. Athletics Pose Domain Transfer Experiment (`pose_transfer_comparison.csv`)

To evaluate whether cross-sport ski-jump pose data aids athletics pose estimation under lower-limb occlusion, `scripts/run_pose_transfer_experiment.py` formulated a torso-normalized pose localization / occlusion-recovery benchmark:

- **Input features:** 9 upper-body and hip canonical joints (18 normalized `(x, y)` coordinates relative to mid-hip center and scaled by torso length `||mid_shoulder - mid_hip||`).
- **Targets:** Lower-limb keypoint coordinates `(r_knee, l_knee, r_ankle, l_ankle)` (8 continuous normalized outputs).
- **Filtering:** Frames with degenerate torso span (`<= 10.0 px`) or missing/invisible target annotations (`min_vis < 1`) are excluded (`1,805 -> 1,744` JB train; `122 -> 115` JB val; `2,159 -> 2,129` Skijump train).
- **Model & Evaluation Set:** `ExtraTreesRegressor(n_estimators=200, max_depth=16, random_state=42)` evaluated strictly on the unseen-athlete Jump-Broadcast validation split (`n=115`).

| Experiment | Training Source | Train | Eval | Norm. MPJPE ↓ | PCK@0.10 ↑ | PCK@0.20 ↑ |
|---|---|---:|---:|---:|---:|---:|
| **Exp A: Jump-Broadcast Train Only** | Athletics (`jump_broadcast` train) | 1,744 | 115 | **0.6177** | **7.61%** | **24.78%** |
| **Exp B: YouTube Skijump Zero-Shot** | Ski Jump (`youtube_skijump` train) | 2,129 | 115 | 1.3487 | 1.52% | 5.00% |
| **Exp C: Combined (JB + Skijump)** | Mixed Athletics + Ski Jump | 3,873 | 115 | 0.6619 | 5.22% | 22.17% |

**Key Finding:** Training exclusively on **Jump-Broadcast** achieves the lowest normalized joint error (`0.6177` vs `1.3487` zero-shot and `0.6619` combined) and highest PCK@0.20 (`24.78%`). Adding ski-jump body postures (+2,129 frames) introduces biomechanical distribution shift (forward aerodynamic lean vs upright sprint/takeoff mechanics) and **degrades** athletics localization accuracy. Consequently, `youtube_skijump` is excluded from athletics pose training.

---

## 4. Long-Jump 6-Algorithm Retraining Comparison & `Ridge_v3` Analysis

### 4.1 Experimental Setup & Leakage Prevention

Using `data/long_jump_training_data.csv` (`250` synthetic rows) and the shared 16-feature physics transformation (`train_models.engineer_features`), `scripts/run_long_jump_retraining_suite.py` and `scripts/save_ridge_model_v3.py` evaluate candidate algorithms under identical, leakage-free controls matching `scripts/optimize_and_benchmark.py`:

- **Split (`seed=42`):** 70% Train (`n=174`) / 15% Validation (`n=38`, unbiased model selection) / 15% Untouched Held-Out Test (`n=38`).
- **Scaling:** `StandardScaler` fit strictly on `X_train` (`n=174`).
- **Hyperparameter Search:** 5-fold CV (`KFold(n_splits=5, shuffle=True, random_state=42)`) on `X_train` only.
- **Software Note:** `catboost` is not installed in the Python 3.11 environment and is explicitly excluded rather than simulated; `RandomizedSearchCV` / `GridSearchCV` replaced `optuna`.

### 4.2 Quantitative Comparison (`long_jump_6algo_comparison.csv` & `optimization_comparison.csv`)

| Model / Algorithm | Dim | Val MAE | Val RMSE | Val R² | Test MAE | Test RMSE | Test R² | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Optimized_StackingEnsemble (`optimized_v2`)** | 16 | 0.1866 m | **0.2377 m** | **0.7902** | 0.1961 m | **0.2617 m** | **0.8532** | 54.261 ms |
| **Ridge (`ridge_v3`, `alpha=5.0`)** | 16 | **0.1859 m** | 0.2394 m | 0.7872 | **0.1933 m** | 0.2623 m | 0.8526 | **0.067 ms** |
| **LinearRegression** | 16 | 0.1880 m | 0.2452 m | 0.7767 | 0.2053 m | 0.2610 m | 0.8540 | <0.1 ms |
| **GradientBoosting** | 16 | 0.1858 m | 0.2469 m | 0.7736 | 0.2182 m | 0.2986 m | 0.8089 | — |
| **XGBoost (Tuned)** | 16 | 0.1925 m | 0.2727 m | 0.7239 | 0.2431 m | 0.3230 m | 0.7764 | 0.560 ms |
| **RandomForest (Tuned)** | 16 | 0.2069 m | 0.2803 m | 0.7082 | 0.2605 m | 0.3447 m | 0.7454 | 37.871 ms |
| **ExtraTrees (Tuned)** | 16 | 0.2078 m | 0.2819 m | 0.7048 | 0.2490 m | 0.3419 m | 0.7495 | — |
| *Old Baseline (`long_jump_xgboost.pkl`)* | 6 | — | — | — | 0.2841 m | 0.3673 m | 0.4910 | — |

### 4.3 Model Selection & Production Promotion Logic

1. Across the 6-algorithm single-model suite (`long_jump_6algo_comparison.csv`), **Ridge (`alpha=5.0`, 5-fold CV R² = 0.7678)** ranks #1 on validation R² (`0.7872`), outperforms tuned XGBoost (`0.7239`) and RandomForest (`0.7082`), achieves the lowest untouched test MAE (`0.1933 m`), and executes in **0.067 ms/sample** (~800× faster ML inference than the stacking ensemble).
2. Because the synthetic data generator constructs targets via linear combinations of biomechanical terms plus Gaussian noise, 16-feature physics engineering (`vel_x_time`, `vel_x_angle`, `momentum_proxy`, trigonometric takeoff projections) linearizes the underlying manifold, allowing `Ridge_v3` to match `Optimized_StackingEnsemble` (`test_R² = 0.8526` vs `0.8532`).
3. Both artifacts are preserved side-by-side (`models/long_jump_optimized.pkl` and `models/long_jump_ridge_v3.pkl`, with originals backed up in `models/backup_pre_optimization/`). In `app.py`, `/analyze` dynamically inspects candidate `val_R2` metadata and selects whichever model scores highest (`0.7902` for `Optimized_StackingEnsemble` currently, promoting `Ridge_v3` automatically whenever its `val_R2` equals or exceeds competing models). Meanwhile, `high_jump` remains strictly isolated (`models/high_jump_optimized.pkl`, `val_R² = 0.8345`, `test_MAE = 0.0508 m`, `test_R² = 0.7141`, and repaired fallback `models/high_jump_xgboost.pkl`, `test_R² = 0.6581`).

![Long Jump 6-Algorithm Retraining & Pose Domain Transfer Comparison](figures/fig11_prompt3_retraining_and_pose_transfer.png)

---

## 5. Production Hardening, WebM Bugfix & Efficiency Benchmarks

### 5.1 Code & Reliability Improvements

- **Repository-Anchored Paths (`app.py`):** Configured `BASE_DIR = Path(__file__).resolve().parent` for `UPLOAD_FOLDER`, `OUTPUT_FOLDER`, `MODELS_FOLDER`, and `KEYPOINTS_DIR`, preventing working-directory drift when Flask is launched outside `C:\code\sports-biomechanics-ai`.
- **Dynamic Model Inspection (`/models/info`):** Updated `app.py` to load metadata cleanly from `*_optimized.pkl`, `*_ensemble.pkl`, and `*_ridge_v3.pkl` alongside 6-feature `SportsPerformanceModel` baselines (`models=7` total).
- **Out-of-Distribution (OOD) Guard & Transparency (`app.py`):** Non-jump/webcam videos trigger `OOD_WARNING` in `data_quality.quality_status`, clamping `flight_time` to `[0.1, 1.5] s` and bounding outputs (`[1.0, 9.5] m` long jump, `[0.8, 2.6] m` high jump). Every `/analyze` response returns `"is_verified_ground_truth": false` and `prediction_disclaimer`.
- **WebM Frame Count Quirk Fix (`src/pose_extractor.py`):** Variable-frame-rate `.webm` files return negative/overflow integers from OpenCV `CAP_PROP_FRAME_COUNT` on Windows (`-152954252944508352`). `PoseExtractor.extract_from_video()` now displays `"unknown"` during streaming when invalid and reports the true decoded frame count upon completion (e.g., `Extracted 526 valid frames from 539 total`), with a zero-FPS division guard.
- **Multi-Frame Biomechanical Features (`src/feature_engineering.py`):** Added `extract_advanced_long_jump_features()` providing 15 normalized spatio-temporal jump descriptors for future real-world fine-tuning.

### 5.2 MediaPipe Video Extraction Speedup (`efficiency_benchmark.csv`)

Measured over 90 frames of a real webcam recording (`uploads/20261023_000651_live_recorded.webm`, `1280×720`):

| Configuration | Frames Processed | Frames Retained | Elapsed (s) ↓ | Effective FPS ↑ | Mean Visibility | 2D Drift vs Baseline |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`complexity=2, 1280×720, stride=1`) | 90 | 86 | 16.927 s | 5.32 FPS | 0.8785 | 0.0000 |
| Resized (`complexity=2, width=640, stride=1`) | 90 | 81 | 16.750 s | 5.37 FPS | 0.9154 | 0.0136 |
| **Balanced (`complexity=1, width=640, stride=1`)** | **90** | **80** | **5.054 s** | **17.81 FPS (3.35×)** | **0.9283** | **0.0170** |
| Fast (`complexity=1, width=640, stride=2`) | 45 | 40 | 2.736 s | 16.45 FPS | 0.9299 | 0.0190 |

---

## 6. Post-Edit End-to-End Application & API Test Results (`e2e_app_test_report.csv`)

Following all code and model updates (`app.py`, `src/pose_extractor.py`, `models/long_jump_ridge_v3.pkl`), `scripts/run_e2e_app_tests.py` executed all 9 full-stack checks (with `uploads/20261023_000651_live_recorded.webm`, 539 total decoded frames):

| # | Tested System Capability | Status | Observed Live Verification Output |
|---|---|---|---|
| 1 | Flask `/health` | **PASS** | `HTTP 200` |
| 2 | Flask `/models/info` & Model Loading | **PASS** | `HTTP 200, models=7` (includes `long_jump_ridge_v3.pkl`, `*_optimized.pkl`, `*_ensemble.pkl`, `*_xgboost.pkl`) |
| 3 | Frontend Dashboard `/app` (Built Vite Bundle) | **PASS** | `HTTP 200` (`frontend/dist/` served cleanly) |
| 4 | Auth & Database User Operations | **PASS** | `reg=409` (existing test account handled cleanly), `login=200`, JWT issued |
| 5 | API Error Handling (Malformed Inputs) | **PASS** | `no_video=400`, `bad_sport=400` |
| 6 | Video Upload & Long Jump `/analyze` | **PASS** | `HTTP 200`, `pred=7.3526 m`, `processing_time_ms=34295.06`, selected by `val_R2` (`optimized_v2`), OOD bounds & WebM log fix active |
| 7 | High Jump `/analyze` (Isolated Model) | **PASS** | `HTTP 200`, `pred=1.2118 m` (`high_jump_optimized.pkl`) |
| 8 | Evaluation Logging & Assessment History | **PASS** | `eval_post=201`, `eval_get=200`, `history=200` (persisted to `data/sports_ai.db`) |
| 9 | FastAPI Inference Server `/health` & `/evaluations` | **PASS** | `health=200`, `evals=200` |

---

## 7. Real-World Data Collection Instructions (Enabling Hybrid Experiments A / B / C)

Because neither `jump-broadcast.zip` nor `youtube_skijump_dataset.zip` includes distance/height targets and `data/sports_ai.db` has `0` ground-truth trials, hybrid training (`scripts/run_hybrid_experiments.py`) currently reports `INSUFFICIENT_REAL_WORLD_DATA`. Follow this exact protocol to unlock validated real-world testing:

1. **Record Side-View Trials With Calibration:** Capture side-on jump videos (`MP4/MOV`, `>=720p`, `>=60 FPS` preferred) showing full athlete body from approach through landing/clearance. Record `athlete_height_m` (or a visible 1–2 m takeoff-plane calibration pole) and measure official outcome (`m`) with laser EDM or calibrated tape.
2. **Fill the Manifest (`data/real_world_manifest_template.csv`):** Populate every column (`video_path`, `athlete_id`, `trial_id`, `sport`, `ground_truth_value`, `athlete_height_m`, `camera_fps`, `consent_verified`, `takeoff_position_m`, `landing_position_m`, `bar_cleared`, `camera_angle`, `lighting_condition`, `notes`). Ensure `consent_verified=true`.
3. **Run the Anonymized Feature Extraction Pipeline:**
   ```bash
   python scripts/prepare_real_world_dataset.py --manifest data/real_world_manifest_template.csv
   ```
   This extracts MediaPipe 33 landmarks, interpolates low-visibility frames (`vis < 0.5`), calibrates pixel-to-meter scale, hashes `athlete_id` via SHA-256 (`ATH_<10-HEX>`), and exports `data/real_world_long_jump.csv` / `data/real_world_high_jump.csv`.
4. **Execute Athlete-Grouped Hybrid Experiments A / B / C:**
   ```bash
   python scripts/run_hybrid_experiments.py
   ```
   The suite enforces strict **athlete-wise grouped splits** (`GroupShuffleSplit`, zero athlete leakage across train and test) to measure Synthetic-Only (Exp A), Real-Only (Exp B), and Hybrid Synthetic+Real (Exp C) on unseen real athletes.
