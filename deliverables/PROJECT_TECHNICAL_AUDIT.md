# Project Technical Audit: AI Sports Performance Assessment System

**Repository:** `C:\code\sports-biomechanics-ai` (GitHub: `https://github.com/chinmay4411/Democratizing-Sports-Talent-Assessment`)  
**Audit Date:** 2026-11-30  
**Scope:** Complete verification of source code, datasets, models, training scripts, APIs, frontend, database, and experimental outputs.

---

## 1. Component-by-Component Implementation Audit Table

| # | Component | Claimed / Expected | Actual Repository Evidence | Status Classification |
|---|---|---|---|---|
| 1 | **Repository & Backend Gateway** | FastAPI / Python backend | Primary web gateway is **Flask 3.0.0** (`app.py`, port 3456, 19 endpoints). Secondary **FastAPI 0.104.1** server exists in `src/pipeline/api.py` (`run_api.py`, port 8000) but is not wired into Flask `/analyze`. | **Already implemented and verified** (Flask primary; FastAPI standalone) |
| 2 | **Frontend Dashboard** | React + Vite | `frontend/package.json` uses Vite as a build tool, but `frontend/src/main.js` (~1,330 lines) is **Vanilla JS (ES2022) + HTML5 Canvas 2D + WebRTC**, with **zero React components**. | **Partially implemented** (functional SPA, but Vanilla JS instead of React) |
| 3 | **MediaPipe Landmark Extraction** | MediaPipe 33 body landmarks | `src/pose_extractor.py` uses `mp.solutions.pose.Pose(model_complexity=2)` extracting all **33 landmarks** `(id, name, x, y, z, visibility)` with visibility filtering (`>= 0.5`). | **Already implemented and verified** |
| 4 | **OpenCV Video Processing** | Real-world video frame extraction | `src/pose_extractor.py`, `run_video.py`, `run_camera.py` use `cv2.VideoCapture` (BGR→RGB). | **Already implemented and verified** |
| 5 | **Biomechanical Feature Engineering** | Joint angles, COM, velocity, takeoff angle | `src/feature_engineering.py` extracts **6 raw features/sport**; `train_models.py` adds **10 interaction features = 16 total**. `src/utils.py` computes 3D joint angles, 4-landmark mean COM, and ankle-Y ground contact. | **Requires improvement** (features are in normalized image coords; `pixel_to_meters()` is not called in main pipeline; COM is simple 4-point mean, not de Leva segmental) |
| 6 | **Synthetic Dataset & Generator** | Training CSVs | `create_training_data.py` generates `data/long_jump_training_data.csv` and `data/high_jump_training_data.csv` (250 rows × 8 cols each, NumPy `seed=42`). | **Already implemented and verified** (100% synthetic) |
| 7 | **Real-World Labeled Dataset** | Real athlete videos with ground-truth labels | `data/sample_videos/` is empty (`.gitkeep` only). `uploads/` contains 7 non-empty `.webm` webcam clips (3 distinct sizes, no ground-truth labels) + 4 empty 25B stubs. `datasetsml/AthletePose3D-main/` contains toolkit only (data requires license download). | **Missing** (no labeled real-world jump dataset in repo) |
| 8 | **ML Algorithms (DT / RF / XGBoost / Ensemble)** | Decision Tree, Random Forest, XGBoost | **RandomForestRegressor** (`src/model_training.py`, `train_models.py`), **XGBRegressor** (`src/model_training.py`, `train_models.py`), **GradientBoostingRegressor + Ridge Stacking** (`train_models.py`), and **PyTorch AthletePerformanceNet** (`src/pipeline/model.py`) are implemented. **DecisionTreeRegressor** was missing until added in `scripts/run_hybrid_experiments.py`. | **Already implemented and verified** (RF, XGB, Stacking, PyTorch); **DecisionTree added** in new experiment script |
| 9 | **Saved Model Files & Metrics** | `.pkl`, `.pth`, `.json` | `models/long_jump_ensemble.pkl`, `high_jump_ensemble.pkl`, `long_jump_xgboost.pkl`, `high_jump_xgboost.pkl`, `best_athlete_performance_net.pth` (5.5 MB). Note: `high_jump_xgboost_metrics.json` has anomalous `R² = -4.61e16`. | **Requires improvement** (`high_jump_xgboost` metrics anomalous; `AthletePerformanceNet` jump-task metrics not separately reported) |
| 10 | **Scoring & Feedback Engines** | Scoring weights & optimal ranges | `src/scoring_engine.py` uses proportional normalization `100 * (pred / benchmark)` (no 0.35/0.25/0.20/0.20 phase weights). `src/feedback_engine.py` uses heuristic ranges (high jump `60°–75°` conflicts with Dapena's `40°–50°`). | **Requires improvement** |
| 11 | **SQLite Database** | SQLite persistence | `data/sports_ai.db` (SQLAlchemy ORM, 7 tables): `users` (13 rows), `athlete_profiles` (12 rows), `training_sessions` (4 rows), `assessments` (0 rows), `biomechanical_metrics` (0 rows), `assessment_reports` (0 rows), `model_versions` (0 rows). Added `model_evaluations` table via `src/evaluation_logger.py`. | **Already implemented and verified** |
| 12 | **Real-World Hybrid & Evaluation Pipeline** | Exp A/B/C + subject-wise split | Implemented in `scripts/prepare_real_world_dataset.py` and `scripts/run_hybrid_experiments.py` during this audit. | **Already implemented and verified** (awaiting labeled real-world videos) |

---

## 2. Key Architectural & Integrity Findings

1. **Synthetic-to-Real Gap Confirmed:** All existing `.pkl` models (`long_jump_ensemble.pkl`, `high_jump_ensemble.pkl`, `long_jump_xgboost.pkl`, `high_jump_xgboost.pkl`) were trained exclusively on NumPy-generated synthetic distributions (`create_training_data.py`). No real athlete videos with ground-truth distances or bar heights exist in the repository.
2. **Production Inference vs. Best Model Gap:** Flask `/analyze` (`app.py`) loads `*_xgboost.pkl` (6 raw features) rather than the 16-feature `*_ensemble.pkl` models.
3. **Metric Calibration Gap:** `src/utils.py` defines `pixel_to_meters()`, but `src/feature_engineering.py` does not invoke it; velocity and height features remain in normalized frame coordinates.
4. **Anomalous Baseline Artifact:** `models/high_jump_xgboost_metrics.json` records `test_r2 = -4.611686e+16` and `test_rmse = 9.53e-8`, indicating a broken training run on that artifact.

