# Model Accuracy & Generalization Report

**Evidence Logs:** [qa_phase2_to_5_results.json](file:///C:/code/sports-biomechanics-ai/reports/logs/qa_phase2_to_5_results.json), [long_jump_ridge_v3_metrics.json](file:///C:/code/sports-biomechanics-ai/models/long_jump_ridge_v3_metrics.json), [long_jump_optimized_metrics.json](file:///C:/code/sports-biomechanics-ai/models/long_jump_optimized_metrics.json), [high_jump_optimized_metrics.json](file:///C:/code/sports-biomechanics-ai/models/high_jump_optimized_metrics.json)

---

## 1. Real-World Accuracy Disclosure

| Question | Audited Finding |
|---|---|
| Does genuine real-world jump distance/height ground truth exist in this repo? | **No** (`model_evaluations_verified_gt = 0`, `labeled_ground_truth = 0`, `real_world_long_jump.csv = Missing`, `real_world_high_jump.csv = Missing`, `real_world_manifest_template.csv = 0 rows`) |
| What is the verified status of real-world distance/height accuracy? | **`NOT TESTED (INSUFFICIENT_REAL_WORLD_DATA)`** |
| Can external pose datasets (`Jump-Broadcast`, `YouTube Skijump`) serve as distance accuracy labels? | **No**. They contain 2D keypoints and grayscale DensePose body-part masks with zero physical jump distance or bar-height labels. |
| Why do webcam videos trigger `OOD_WARNING` in live `/analyze`? | `BiomechanicalFeatureExtractor` outputs uncalibrated normalized image coordinates/sec (`horizontal_velocity ~ 0.01–0.45 u/s`), whereas the trained sklearn models expect calibrated metric units (`~5.5–11.5 m/s`). Prediction output saturates (`9.5 m` clipped on `20261024_114130_live_recorded.webm`) or defaults safely within synthetic distributions (`7.01 m` / `1.19 m`). |

---

## 2. Canonical Holdout Evaluation (`15%` Split, `n = 38`, Synthetic Data)

All serialized scikit-learn models load with `determinism_max_diff = 0.0` (exact repeatability across repeated calls) and raise `ValueError` cleanly on `NaN` inputs (`nan_input_behavior = RAISED_ValueError`).

### 2.1 Long Jump Models (`distance` in meters)

| Model File | Features | MAE (m) | RMSE (m) | MedAE (m) | R² | Mean Bias (m) | P90 \|Err\| (m) | Max \|Err\| (m) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [long_jump_optimized.pkl](file:///C:/code/sports-biomechanics-ai/models/long_jump_optimized.pkl) | 16 | 0.1961 | 0.2617 | 0.1431 | 0.8532 | +0.0371 | 0.4539 | 0.6630 | Selected by `val_R2 = 0.7902` (`val_MAE = 0.1866`, `val_RMSE = 0.2377`) |
| [long_jump_ridge_v3.pkl](file:///C:/code/sports-biomechanics-ai/models/long_jump_ridge_v3.pkl) | 16 | 0.1933 | 0.2623 | 0.1456 | 0.8526 | +0.0451 | 0.4444 | 0.6807 | 5-fold CV `0.7678`, `val_R2 = 0.7872` (`val_MAE = 0.1859`, `alpha = 5.0`), `0.067 ms/sample` |
| [long_jump_ensemble.pkl](file:///C:/code/sports-biomechanics-ai/models/long_jump_ensemble.pkl) | 16 | 0.1584 | 0.2108 | 0.1186 | 0.9048 | +0.0261 | 0.3784 | 0.4969 | Trained on earlier 80/20 split (`0.1979` MAE / `0.8505` R² on its own 20% test split; `n=38` set overlaps its training fold) |
| [long_jump_xgboost.pkl](file:///C:/code/sports-biomechanics-ai/models/long_jump_xgboost.pkl) | 6 | 0.3831 | 0.4518 | 0.3703 | 0.5626 | -0.2942 | 0.6753 | 1.1327 | Unengineered 6-feature baseline |

#### Sample Actual vs. Predicted Errors (Synthetic Test Subset `idx 0..9`)

- **`long_jump_ridge_v3.pkl`:** `actual=6.470 m -> pred=6.667 m` (`err=0.197`), `7.933 -> 7.870` (`0.063`), `5.844 -> 6.332` (`0.489`), `7.762 -> 7.461` (`0.301`), `7.714 -> 7.809` (`0.095`).
- **`long_jump_optimized.pkl`:** `6.470 -> 6.674` (`0.203`), `7.933 -> 7.880` (`0.053`), `5.844 -> 6.297` (`0.454`), `7.762 -> 7.451` (`0.311`), `7.714 -> 7.797` (`0.084`).

### 2.2 High Jump Models (`height` in meters)

| Model File | Features | MAE (m) | RMSE (m) | MedAE (m) | R² | Mean Bias (m) | P90 \|Err\| (m) | Max \|Err\| (m) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [high_jump_optimized.pkl](file:///C:/code/sports-biomechanics-ai/models/high_jump_optimized.pkl) | 16 | 0.0508 | 0.0680 | 0.0283 | 0.7141 | -0.0029 | 0.1130 | 0.1801 | Selected by `val_R2 = 0.8345` (`val_MAE = 0.0392`, `val_RMSE = 0.0470`) |
| [high_jump_ensemble.pkl](file:///C:/code/sports-biomechanics-ai/models/high_jump_ensemble.pkl) | 16 | 0.0509 | 0.0669 | 0.0334 | 0.7231 | -0.0046 | 0.1081 | 0.1740 | Overlaps earlier 80/20 training split |
| [high_jump_xgboost.pkl](file:///C:/code/sports-biomechanics-ai/models/high_jump_xgboost.pkl) | 6 | 0.0631 | 0.0798 | 0.0518 | 0.6064 | -0.0081 | 0.1356 | 0.1813 | Unengineered 6-feature baseline |

---

## 3. PyTorch `AthletePerformanceNet` Parity & Consistency

- **Checkpoint:** [best_athlete_performance_net.pth](file:///C:/code/sports-biomechanics-ai/models/best_athlete_performance_net.pth) (`451,044` parameters, device `cuda`).
- **Standalone vs. FastAPI `/predict` Parity (`seed=42` random `(30, 17, 3)` tensor):**
  - `distance`: `0.754` (`diff = 0.0`)
  - `speed`: `0.262` (`diff = 0.0`)
  - `angle`: `0.234` (`diff = 0.0`)
  - `score`: `0.727` (`diff = 0.0`)
  - Derived FastAPI score output: `performance_score = 4.09`, components `{distance_score: 8.38, speed_score: 2.28, angle_score: 0.0, acceleration_score: 0.56}`.
  - Note: PyTorch targets (`distance`, `speed`, `angle`, `score`) are normalized `[0, 1]` network outputs trained on synthetic/3D normalized pose data rather than calibrated jump meters.
- **Flask Pipeline Standalone vs. `/analyze` Endpoint Parity:** Tested identically (`7.352551`, `diff = 0.000000`) when invoking model directly vs through Flask multipart upload on identical extracted features.

---

## 4. Runtime Model Selection Verification ([app.py](file:///C:/code/sports-biomechanics-ai/app.py))

After Phase 16 fixes:
- `load_best_model()` dynamically compares `val_R2` across `optimized_v2`, `ridge_v3` (when available for long jump), `ensemble`, and `xgboost`, rather than blindly trusting a single hardcoded filename.
- On the current canonical validation split, `Optimized_StackingEnsemble` (`val_R2 = 0.7902` for Long Jump, `val_R2 = 0.8345` for High Jump) is selected cleanly, while `/models/info` exposes metadata for `ridge_v3` (`val_R2 = 0.7872`, `cv_r2_mean = 0.7678`) alongside `optimized_v2` and legacy models.
- **Recommendation for Real-World Calibration:** Collect >= 50 video trials per event matching [real_world_manifest_template.csv](file:///C:/code/sports-biomechanics-ai/data/real_world_manifest_template.csv) (with known athlete height or meter scale markers on the runway and measured tape/bar ground truth) before claiming any real-world MAE/R².
