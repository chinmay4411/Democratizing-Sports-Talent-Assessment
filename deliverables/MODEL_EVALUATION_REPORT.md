# Model Evaluation Report

---

## 1. Evaluation Methodology

All experiments were executed reproducibly using `scripts/run_hybrid_experiments.py` (`RANDOM_SEED = 42`) on Python 3.11.

- **Algorithms Evaluated:** `DecisionTreeRegressor` (`max_depth=6, min_samples_leaf=4`), `RandomForestRegressor` (`n_estimators=200, max_depth=10`), `XGBRegressor` (`n_estimators=300, max_depth=4, lr=0.05`), and `StackingRegressor` (`XGB + GBR + RF` with `Ridge(alpha=1.0)` meta-learner, 5-fold internal CV, `passthrough=True`).
- **Feature Set:** 16 engineered features per sport (6 raw + 10 physics interaction features), standardized with `StandardScaler` fit strictly on training data.
- **Data Split:** 70% Train (`n=174`) / 15% Validation (`n=38`) / 15% Held-Out Test (`n=38`), plus 5-fold Cross-Validation on Train+Val (`n=212`).
- **Metrics Computed:**
  - $\text{MAE} = \frac{1}{n}\sum |y_i - \hat{y}_i|$ (meters)
  - $\text{RMSE} = \sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$ (meters)
  - $R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$
  - $\text{MAPE} = \frac{100}{n}\sum \left|\frac{y_i - \hat{y}_i}{y_i}\right|$ (%) — valid since all target values are strictly positive (`> 0`).


---

## 2. Verified Synthetic Benchmark Results (`deliverables/results/synthetic_model_comparison.csv`)

> **CRITICAL DISCLOSURE:** These metrics are computed on the **internally generated synthetic dataset** (`n=250` per sport). They establish baseline model behavior on synthetic distributions and **do not** represent real-world video accuracy.

| Sport | Model | Val MAE (m) | Val RMSE (m) | Val R² | Test MAE (m) | Test RMSE (m) | Test R² | Test MAPE (%) | 5-Fold CV R² (Mean ± Std) |
|---|---|---|---|---|---|---|---|---|---|
| **Long Jump** | DecisionTree | 0.4090 | 0.5499 | 0.1456 | 0.3061 | 0.3972 | 0.6619 | 4.30% | 0.4502 ± 0.1662 |
| **Long Jump** | RandomForest | 0.2562 | 0.3125 | 0.7240 | 0.2492 | 0.3468 | 0.7422 | 3.57% | 0.6992 ± 0.0691 |
| **Long Jump** | XGBoost | 0.2647 | 0.3208 | 0.7092 | 0.2360 | 0.3156 | 0.7866 | 3.36% | 0.7191 ± 0.1013 |
| **Long Jump** | **StackingEnsemble** | **0.2365** | **0.2899** | **0.7625** | **0.1943** | **0.2609** | **0.8542** | **2.77%** | **0.7546 ± 0.0601** |
| **High Jump** | DecisionTree | 0.0725 | 0.0955 | 0.5621 | 0.0755 | 0.0983 | 0.4019 | 3.36% | 0.4871 ± 0.1244 |
| **High Jump** | RandomForest | 0.0585 | 0.0736 | 0.7397 | 0.0621 | 0.0777 | 0.6269 | 2.78% | 0.6830 ± 0.0893 |
| **High Jump** | XGBoost | 0.0566 | 0.0715 | 0.7545 | 0.0592 | 0.0737 | 0.6645 | 2.65% | 0.7076 ± 0.0634 |
| **High Jump** | **StackingEnsemble** | **0.0493** | **0.0642** | **0.8017** | **0.0506** | **0.0680** | **0.7144** | **2.26%** | **0.7341 ± 0.1044** |

---

## 3. Real-World & Hybrid Evaluation Status (`deliverables/results/real_world_hybrid_status.csv`)

| Sport | Experiment | Status | Reason |
|---|---|---|---|
| **Long Jump** | Exp A (Synthetic-only) / Exp B (Real-only) / Exp C (Hybrid) on Real-world Test | **INSUFFICIENT_REAL_WORLD_DATA** | `data/real_world_long_jump.csv` not found; no labeled real-world videos with ground-truth measurements in repository. |
| **High Jump** | Exp A (Synthetic-only) / Exp B (Real-only) / Exp C (Hybrid) on Real-world Test | **INSUFFICIENT_REAL_WORLD_DATA** | `data/real_world_high_jump.csv` not found; no labeled real-world videos with ground-truth measurements in repository. |

**Scientific Conclusion:** Reliable real-world accuracy cannot yet be established. Once labeled real-world videos are added to `data/real_world_manifest_template.csv` and processed via `scripts/prepare_real_world_dataset.py`, re-running `scripts/run_hybrid_experiments.py` will automatically execute subject-wise `GroupShuffleSplit` Experiments A, B, and C.

