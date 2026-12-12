# Comparative Experimental Results

---

## 1. Synthetic-to-Real Comparative Table (Exp A / B / C)

| Model / Experiment | Training Dataset | Testing Dataset | Long Jump MAE / RMSE / R² | High Jump MAE / RMSE / R² | Accuracy / F1 |
|---|---|---|---|---|---|
| **Model A (Baseline Synthetic-Only)** | Synthetic (`n=174` train) | Real-world (unseen athletes) | *Not yet available (`INSUFFICIENT_REAL_WORLD_DATA`)* | *Not yet available (`INSUFFICIENT_REAL_WORLD_DATA`)* | N/A (Regression) |
| **Model B (Real-World Only)** | Real-world (subject-wise train) | Real-world (unseen athletes) | *Not yet available (`INSUFFICIENT_REAL_WORLD_DATA`)* | *Not yet available (`INSUFFICIENT_REAL_WORLD_DATA`)* | N/A (Regression) |
| **Model C (Hybrid: Synthetic + Real)** | Synthetic + Real-world train | Real-world (unseen athletes) | *Not yet available (`INSUFFICIENT_REAL_WORLD_DATA`)* | *Not yet available (`INSUFFICIENT_REAL_WORLD_DATA`)* | N/A (Regression) |
| **Synthetic Benchmark: DecisionTree** | Synthetic (`n=174`) | Synthetic Held-Out (`n=38`) | 0.3061 m / 0.3972 m / 0.6619 | 0.0755 m / 0.0983 m / 0.4019 | N/A |
| **Synthetic Benchmark: RandomForest** | Synthetic (`n=174`) | Synthetic Held-Out (`n=38`) | 0.2492 m / 0.3468 m / 0.7422 | 0.0621 m / 0.0777 m / 0.6269 | N/A |
| **Synthetic Benchmark: XGBoost** | Synthetic (`n=174`) | Synthetic Held-Out (`n=38`) | 0.2360 m / 0.3156 m / 0.7866 | 0.0592 m / 0.0737 m / 0.6645 | N/A |
| **Synthetic Benchmark: StackingEnsemble** | Synthetic (`n=174`) | Synthetic Held-Out (`n=38`) | **0.1943 m / 0.2609 m / 0.8542** | **0.0506 m / 0.0680 m / 0.7144** | N/A |

---

## 2. Analysis of Experimental Findings

1. **Ensemble Superiority on Synthetic Data:** Across both Long Jump and High Jump, `StackingEnsemble` (`XGBoost + GradientBoosting + RandomForest` with `Ridge` meta-learner and `passthrough=True`) outperforms single-tree and single-ensemble baselines on every metric (reducing Long Jump MAE from `0.3061 m` in DecisionTree to `0.1943 m`, a 36.5% error reduction; High Jump MAE from `0.0755 m` to `0.0506 m`, a 33.0% reduction).
2. **Overfitting in Single Decision Trees:** `DecisionTree` exhibits high 5-fold CV variance (`0.4502 ± 0.1662` on Long Jump) compared to `StackingEnsemble` (`0.7546 ± 0.0601`), confirming that shallow single-tree splits struggle to approximate continuous kinematic interactions.
3. **Why Real-World Data Integration Is Essential:** Because the synthetic data is generated from smooth linear combinations with Gaussian noise, high synthetic $R^2$ (`0.8542`) only proves that the Stacking Ensemble recovers the synthetic formula. Real-world athlete videos introduce monocular depth ambiguity, lighting/occlusion noise, and non-linear biomechanical variance that can only be measured and overcome once labeled real-world trials are ingested through `scripts/prepare_real_world_dataset.py`.

---

## 3. Generated Research Charts & CSV Artifacts

- **Comparison Metrics CSV:** `deliverables/results/synthetic_model_comparison.csv`
- **Per-Sample Predictions CSV:** `deliverables/results/synthetic_predictions.csv`
- **Real-World Status CSV:** `deliverables/results/real_world_hybrid_status.csv`
- **Charts:** `deliverables/figures/fig1_system_architecture.png` through `fig9_error_distribution.png`

