# Model Optimization, Efficiency & Validation Report

---

## 1. Summary of Engineering Improvements Implemented

1. **Model Backup:** All pre-optimization `.pkl` and `.json` files were backed up to `models/backup_pre_optimization/`.
2. **Repaired Broken Baseline Artifact:** `models/high_jump_xgboost.pkl` previously recorded an anomalous `test_R² = -4.61e16`. Re-training via `SportsPerformanceModel` on clean 6-feature data restored valid baseline performance: **`test_R² = 0.6581`, `test_RMSE = 0.0757 m`, `test_MAE = 0.0604 m`, `5-fold CV RMSE = 0.0712 ± 0.0052 m`**.
3. **Hyperparameter Optimization (`scripts/optimize_and_benchmark.py`):**
   - Compared `StandardScaler` vs `RobustScaler` on 5-fold CV (`StandardScaler` won for both sports).
   - Ran `GridSearchCV` (`DecisionTreeRegressor`) and `RandomizedSearchCV` (`RandomForestRegressor`, `XGBRegressor`) strictly on the 70% training split (`n=174`), plus `SelectFromModel` (8-feature subset) and `Optimized_StackingEnsemble`.
   - Selected final models strictly by **validation R²** (`n=38`), then evaluated once on the untouched **held-out test set** (`n=38`), saving `models/long_jump_optimized.pkl` and `models/high_jump_optimized.pkl`.
4. **Video & Inference Efficiency (`src/pose_extractor.py` + `app.py`):**
   - Added `model_complexity`, `max_width`, and `frame_stride` support to `PoseExtractor`.
   - Benchmarked on `uploads/20261023_000651_live_recorded.webm` (`1280×720`, 90 frames): switching `/analyze` to `PoseExtractor(model_complexity=1, max_width=640)` achieves a **3.35× speedup** (`16.93 s → 5.05 s`, `5.32 FPS → 17.81 FPS`) with only `0.0170` normalized 2D landmark drift and zero dropped temporal frames.
5. **Backend & Frontend Integration:**
   - Flask `/analyze` (`app.py`) now uses `models/{sport}_optimized.pkl` (16-feature pipeline) with automatic fallback to `*_xgboost.pkl`, and returns `model_info.version`, `processing_info.processing_time_ms`, `data_quality.mean_landmark_visibility`, and `is_verified_ground_truth: false`.
   - Added `/api/v1/evaluations` (`app.py`) and `/evaluations` (`src/pipeline/api.py`) backed by `src/evaluation_logger.py` (`model_evaluations` SQLite table).
   - Verified all **198/198 Pytest tests pass** after modifications.

---

## 2. Old Baseline vs. Optimized Model Comparison (`deliverables/results/optimization_comparison.csv`)

| Sport | Model | Features | Val R² | Test MAE (m) | Test RMSE (m) | Test R² | Latency (ms/sample) |
|---|---|---|---|---|---|---|---|
| **Long Jump** | *Old Baseline (`long_jump_xgboost.pkl`)* | 6 | — | 0.2841 | 0.3673 | 0.4910 | — |
| **Long Jump** | Tuned_DecisionTree | 16 | 0.4551 | 0.3105 | 0.4175 | 0.6266 | 0.139 |
| **Long Jump** | Tuned_RandomForest | 16 | 0.6897 | 0.2581 | 0.3421 | 0.7492 | 37.871 |
| **Long Jump** | Tuned_XGBoost | 16 | 0.7239 | 0.2431 | 0.3230 | 0.7764 | 0.560 |
| **Long Jump** | Tuned_XGBoost_FeatureSelected | 8 | 0.6900 | 0.2183 | 0.3059 | 0.7994 | 0.534 |
| **Long Jump** | **Optimized_StackingEnsemble (Selected)** | **16** | **0.7902** | **0.1961** | **0.2617** | **0.8532** | **54.261** |
| **High Jump** | *Old Baseline (broken `high_jump_xgboost.pkl`)* | 6 | — | ~0 | ~0 | −4.61e16 | — |
| **High Jump** | *Repaired Baseline (`high_jump_xgboost.pkl`)* | 6 | — | 0.0604 | 0.0757 | 0.6581 | — |
| **High Jump** | Tuned_DecisionTree | 16 | 0.6181 | 0.0714 | 0.0904 | 0.4945 | 0.129 |
| **High Jump** | Tuned_RandomForest | 16 | 0.7237 | 0.0615 | 0.0773 | 0.6305 | 76.285 |
| **High Jump** | Tuned_XGBoost | 16 | 0.7537 | 0.0602 | 0.0736 | 0.6646 | 0.521 |
| **High Jump** | Tuned_XGBoost_FeatureSelected | 8 | 0.7015 | 0.0610 | 0.0748 | 0.6538 | 0.487 |
| **High Jump** | **Optimized_StackingEnsemble (Selected)** | **16** | **0.8345** | **0.0508** | **0.0680** | **0.7141** | **68.028** |

---

## 3. Video Processing Efficiency Benchmark (`deliverables/results/efficiency_benchmark.csv`)

Measured on `uploads/20261023_000651_live_recorded.webm` (90 frames, `1280×720`):

| Configuration | Frames Processed | Frames Retained (`vis>=0.5`) | Elapsed (s) | Effective FPS | ms / Frame | Mean Visibility | 2D Drift vs Baseline |
|---|---|---|---|---|---|---|---|
| Baseline (`complexity=2, 1280×720, stride=1`) | 90 | 86 | 16.927 | 5.32 | 188.07 | 0.8785 | 0.0000 |
| Resized (`complexity=2, width=640, stride=1`) | 90 | 81 | 16.750 | 5.37 | 186.11 | 0.9154 | 0.0136 |
| **Balanced (`complexity=1, width=640, stride=1`)** | **90** | **80** | **5.054** | **17.81** | **56.16** | **0.9283** | **0.0170** |
| Fast (`complexity=1, width=640, stride=2`) | 45 | 40 | 2.736 | 16.45 | 60.80 | 0.9299 | 0.0190 |

---

## 4. Synthetic-to-Real Domain Gap Status

| Model | Training Data | Test Data | MAE | RMSE | R² |
|---|---|---|---|---|---|
| Baseline (Exp A) | Synthetic (`n=174`) | Real-world (unseen athletes) | *Pending labeled real data* | *Pending labeled real data* | *Pending labeled real data* |
| Real-only (Exp B) | Real-world (train athletes) | Real-world (unseen athletes) | *Pending labeled real data* | *Pending labeled real data* | *Pending labeled real data* |
| Hybrid (Exp C) | Synthetic + Real-world | Real-world (unseen athletes) | *Pending labeled real data* | *Pending labeled real data* | *Pending labeled real data* |

