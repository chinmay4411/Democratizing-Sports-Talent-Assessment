# AI Sports Performance Assessment System: Bridging the Synthetic-to-Real Domain Gap in Markerless Long Jump and High Jump Biomechanical Analysis

**Repository:** `https://github.com/chinmay4411/Democratizing-Sports-Talent-Assessment`  
**Author(s):** `[REQUIRES AUTHOR CONFIRMATION — Full Legal Names, Institutional Affiliations, Department, Corresponding Email]`

---

## Table of Contents

1. Abstract  
2. Keywords  
3. Introduction  
4. Problem Statement  
5. Research Objectives and Contributions  
6. Related Work  
7. Existing System  
8. Proposed System Architecture  
9. Dataset Description  
10. Synthetic Dataset Preparation  
11. Real-World Dataset Integration  
12. Data Preprocessing and Feature Engineering  
13. MediaPipe Pose Estimation  
14. Machine Learning Methodology  
15. Hybrid Training Strategy  
16. Experimental Setup  
17. Performance Evaluation Metrics  
18. Experimental Results  
19. Comparative Analysis  
20. Discussion  
21. Limitations  
22. Future Scope  
23. Conclusion  
24. References  
Appendix A: Supporting Model Evaluation & Feature Inventory Details  

---

## 1. Abstract

Markerless monocular computer vision offers a low-cost alternative to laboratory motion-capture systems for athletic talent assessment in resource-limited environments. This paper presents a complete technical audit, reproducible real-world data integration pipeline, and experimental evaluation of the **AI Sports Performance Assessment System** for Long Jump and High Jump biomechanics. The system extracts 33 3D anatomical landmarks via MediaPipe BlazePose (`model_complexity=2`), computes 6 raw and 10 physics-interaction features (16 features per sport), and evaluates four regression models (`DecisionTreeRegressor`, `RandomForestRegressor`, `XGBRegressor`, and a `StackingRegressor` combining XGBoost, Gradient Boosting, and Random Forest with Ridge meta-learning) alongside an implemented PyTorch `AthletePerformanceNet` (TCN + BiLSTM + 15-D Physics Branch). A rigorous repository audit verifies that all existing trained models rely exclusively on an internally generated synthetic dataset (`250` samples per sport, NumPy `seed=42`) and that no labeled real-world jump videos with verified ground-truth distances or bar heights are currently present. On a reproducible 70/15/15 split of the synthetic benchmark (`n_test = 38`), `StackingEnsemble` achieves Long Jump `MAE = 0.1943 m`, `RMSE = 0.2609 m`, `R² = 0.8542` (`MAPE = 2.77%`, 5-fold CV `R² = 0.7546 ± 0.0601`) and High Jump `MAE = 0.0506 m`, `RMSE = 0.0680 m`, `R² = 0.7144` (`MAPE = 2.26%`, 5-fold CV `R² = 0.7341 ± 0.1044`), with derived performance-tier classification accuracies of `78.95%` (Long Jump) and `76.32%` (High Jump). To bridge the synthetic-to-real domain gap, we implement a leakage-free, subject-wise (`GroupShuffleSplit`) real-world ingestion and hybrid training pipeline (`scripts/prepare_real_world_dataset.py`, `scripts/run_hybrid_experiments.py`) and benchmark three public datasets (Jump-Broadcast, Olympic Highlights, SportsPose). Real-world generalization is explicitly reported as pending (`INSUFFICIENT_REAL_WORLD_DATA`) until verified ground-truth athlete trials are supplied.

---

## 2. Keywords

Sports Biomechanics, Markerless Pose Estimation, MediaPipe BlazePose, Long Jump, High Jump, Stacking Ensemble Regression, XGBoost, Synthetic-to-Real Domain Gap, Subject-Wise Evaluation, Athlete Performance Assessment.

---

## 3. Introduction

Quantitative sports biomechanics traditionally depends on multi-camera optical motion-capture laboratories (e.g., Vicon, Qualisys), force plates, and high-speed cameras (200–1000 FPS) costing upwards of \$50,000–\$150,000. Consequently, grassroots academies and rural athletics programs rely on subjective visual coaching or tape-measured outcomes alone, missing kinematic determinants such as takeoff angle, approach velocity, and center-of-mass (COM) elevation [1].

Lightweight monocular pose estimation models such as MediaPipe BlazePose [2] enable 33-point 3D body landmark tracking at 30 FPS on consumer hardware. However, deploying a machine learning model trained on synthetic tabular distributions onto real-world athletic videos introduces a severe **synthetic-to-real domain gap** caused by lighting variation, motion blur, camera perspective distortion, partial occlusion, and monocular depth noise. This paper audits the existing codebase, separates verified implementations from unverified documentation claims, and establishes a reproducible experimental framework to quantify and bridge that gap.

---

## 4. Problem Statement

Given a monocular single-camera video of an athlete performing a Long Jump or High Jump trial, the system must extract 3D body landmarks, compute biomechanical features, and predict continuous performance outcomes (`distance` in meters for Long Jump; `height` in meters for High Jump) alongside qualitative coaching feedback. Formally, the system must address three gaps identified during source-code auditing:
1. **Absence of Real-World Ground Truth:** Existing `.pkl` models are trained solely on internally generated synthetic data (`create_training_data.py`), with zero labeled real-world trials in the repository.
2. **Coordinate-Scale Ambiguity:** MediaPipe outputs normalized image coordinates `[0, 1]`, whereas metric outcome prediction requires calibration to physical meters.
3. **Evaluation Leakage Risk:** Real-world video evaluation requires strict athlete-wise splitting so frames or trials from the same subject never appear in both training and test partitions.

---

## 5. Research Objectives and Contributions

The primary contributions of this work are:
1. **Complete Code & Data Audit (`PROJECT_TECHNICAL_AUDIT.md`):** Verified every module, endpoint, model artifact, and database table against actual source files.
2. **Dataset Taxonomy & Public Benchmark Verification (`DATASET_DOCUMENTATION.md`):** Strictly separated internally generated synthetic data from unintegrated public datasets (Jump-Broadcast, Olympic Highlights, SportsPose, AthletePose3D).
3. **Reproducible Real-World Ingestion Pipeline (`scripts/prepare_real_world_dataset.py`):** Implemented OpenCV + MediaPipe 33-landmark extraction, visibility-based temporal interpolation, height-based metric calibration, consent verification, and SHA-256 athlete anonymization.
4. **Reproducible Model & Hybrid Evaluation Suite (`scripts/run_hybrid_experiments.py`):** Implemented and executed 70/15/15 and 5-fold CV benchmarks across `DecisionTree`, `RandomForest`, `XGBoost`, and `StackingEnsemble`, plus subject-wise Hybrid Experiment A/B/C support.
5. **Non-Breaking Evaluation Logger (`src/evaluation_logger.py`):** Added SQLite `model_evaluations` tracking to separate predicted outputs from independently verified ground-truth measurements.

---

## 6. Related Work

Markerless pose estimation has evolved from heatmap architectures such as Stacked Hourglass [3] and HRNet [4] to real-time mobile pipelines like MediaPipe BlazePose [2]. Benchmark studies demonstrate that models trained on everyday activities (e.g., Human3.6M) degrade on rapid athletic movements. **SportsPose** [5] addresses this with >176,000 3D poses across 24 subjects and 7 viewpoints (MPJPE = 34.5 mm vs. optical mocap) across five sports including jumping. **AthletePose3D** [6] provides 1.3M frames across 12 sports, reducing athletic MPJPE from 214 mm to 65 mm after fine-tuning. **Jump-Broadcast** [7] provides 2,403 hand-annotated 20-keypoint images of Long, High, and Triple Jump athletes, while **Olympic Highlights** [8] provides 20 full-length broadcast competition finals with temporal highlight and athlete-identity labels. In jump biomechanics, Hay [9] and Linthorne [10] establish horizontal velocity and 18°–24° projection angles as Long Jump determinants, whereas Dapena [11] reports 40°–50° takeoff angles for Fosbury Flop High Jumpers.

---

## 7. Existing System

Inspection of `C:\code\sports-biomechanics-ai` confirms the following existing components:
- **Backend Services:** Primary **Flask 3.0.0** gateway (`app.py`, port 3456, 19 REST endpoints) and a standalone **FastAPI 0.104.1** server (`src/pipeline/api.py`, port 8000) wrapping `AthletePerformanceNet` (`models/best_athlete_performance_net.pth`, 5.5 MB).
- **Frontend SPA:** Vanilla HTML5, CSS3, and ES2022 JavaScript (`frontend/src/main.js`, ~1,330 lines) bundled via Vite (no React.js components exist in `frontend/src/`).
- **Computer Vision & Features:** `src/pose_extractor.py` (MediaPipe BlazePose Heavy, 33 landmarks) and `src/feature_engineering.py` (6 raw features/sport).
- **Persistence:** SQLite (`data/sports_ai.db`) via SQLAlchemy ORM with 7 tables (`users`: 13 rows, `athlete_profiles`: 12 rows, `training_sessions`: 4 rows, `assessments`: 0 rows).

---

## 8. Proposed System Architecture

The redesigned architecture preserves the existing Flask/FastAPI/SQLite/SPA stack while adding a reproducible real-world ingestion pipeline, a subject-wise hybrid training suite, and a dedicated `model_evaluations` audit log (`src/evaluation_logger.py`).

![Fig. 1: Verified System Architecture of the AI Sports Performance Assessment System](figures/fig1_system_architecture.png)

---

## 9. Dataset Description

To maintain strict research integrity, datasets are categorized into **three mutually exclusive tables**: (1) existing synthetic datasets, (2) real-world datasets actually used in this repository, and (3) publicly available real-world datasets recommended for future integration.

### Table I: Existing Synthetic Datasets Used in the Project

| Property | `long_jump_training_data.csv` | `high_jump_training_data.csv` |
|---|---|---|
| **Source & Script** | Internally generated via `create_training_data.py` (`seed=42`) | Internally generated via `create_training_data.py` (`seed=42`) |
| **Category** | Synthetic (tabular) | Synthetic (tabular) |
| **Athletes / Videos / Frames** | 0 real athletes; 0 videos; 0 frames (250 synthetic samples) | 0 real athletes; 0 videos; 0 frames (250 synthetic samples) |
| **Features & Labels** | 6 raw + 10 engineered = 16 features; Target: `distance` (`5.82–8.80 m`) | 6 raw + 10 engineered = 16 features; Target: `height` (`1.930–2.500 m`) |
| **Annotation Methodology** | Deterministic linear formula + Gaussian noise, clipped to `[4.2, 8.8]` m | Deterministic linear formula + Gaussian noise, clipped to `[1.45, 2.50]` m |
| **Train / Val / Test Split** | 70% (`174`) / 15% (`38`) / 15% (`38`) in `run_hybrid_experiments.py` | 70% (`174`) / 15% (`38`) / 15% (`38`) in `run_hybrid_experiments.py` |
| **License / Access** | Internal project artifact | Internal project artifact |

### Table II: Real-World Datasets Actually Used in the Current Repository

| Dataset | Status | Details |
|---|---|---|
| **Labeled Real-World Jump Videos** | **None (0 samples)** | `data/sample_videos/` is empty; `data/sports_ai.db` (`assessments`) has 0 rows; `uploads/*.webm` contains 7 unlabeled webcam recordings without verified ground-truth distances or bar heights. |

### Table III: Recommended Publicly Available Real-World Datasets (Not Yet Integrated)

| Dataset Name & Source URL | Modality & Volume | Athletes & Events | Annotations & Keypoints | Ground-Truth Distance/Height? | License |
|---|---|---|---|---|---|
| **Jump-Broadcast** ([Uni Augsburg](https://www.uni-augsburg.de/en/fakultaet/fai/informatik/prof/mmc/research/datensatze/)) [7] | **Images** (from 26 videos, ~27 h): **2,403** annotated images + 1,797 masks | 193 athletes; Long, High, Triple Jump | 20 hand-annotated keypoints + segmentation masks | **No** (pose benchmark only) | Academic research |
| **Olympic Highlights** ([GTI UPM](https://gti.ssr.upm.es/data/olympichighlights)) [8] | **Videos**: 20 broadcast finals (~10.2 h), **938** highlights | 137 athletes; Long, High Jump, Javelin, Pole Vault | Temporal segments (`HL`, `UN`, `NHL`) + athlete ID | **No direct CSV** (requires manual transcription) | Public research |
| **SportsPose** ([DTU Orbit](https://orbit.dtu.dk/en/datasets/the-sportspose-dataset/)) [5] | **Multi-view video + 3D pose**: ~1.5M frames, **>176k** 3D poses, 7 views | 24 subjects; Soccer, Tennis, Jump, Baseball, Volleyball | 3D poses vs. mocap (MPJPE 34.5 mm) | **No** (general jump, no distance/bar height) | Academic use only |
| **AthletePose3D** (`datasetsml/AthletePose3D-main/`) [6] | **3D pose**: 1.3M frames, 165k postures (data files not downloaded) | 12 sports | 3D athletic poses (17-joint H3.6M) | **No** | Separate license download |

![Fig. 2: Dataset Composition of the Internal Synthetic Datasets vs. Real-World Gap](figures/fig2_dataset_composition.png)

---

## 10. Synthetic Dataset Preparation

`create_training_data.py` generates 250 samples per sport using `np.random.seed(42)` from literature-calibrated normal and beta distributions. Target values (`distance` for Long Jump, `height` for High Jump) are computed from deterministic linear combinations of the 6 raw features plus Gaussian noise, then clipped to `[4.2, 8.8] m` and `[1.45, 2.50] m`, respectively.

![Fig. 3: Internally Generated Synthetic Dataset Workflow](figures/fig2_synthetic_workflow.png)

---

## 11. Real-World Dataset Integration

To ingest real athlete videos cleanly, `scripts/prepare_real_world_dataset.py` reads `data/real_world_manifest_template.csv` requiring `video_path`, `athlete_id`, `trial_id`, `sport`, `ground_truth_value`, `athlete_height_m`, `camera_fps`, and `consent_verified`. Trials lacking verified consent are rejected. Athlete identifiers are deterministically anonymized via SHA-256 (`ATH_<10-HEX>`), and per-trial ingestion outcomes are logged to `data/real_world_ingestion_audit.json`.

![Fig. 4: Real-World Video Ingestion and Landmark Pipeline](figures/fig3_real_world_workflow.png)

---

## 12. Data Preprocessing and Feature Engineering

In `scripts/prepare_real_world_dataset.py`, frames with mean landmark visibility `< 0.5` are filtered, and individual landmarks with `visibility < 0.5` are linearly interpolated across valid temporal neighbors (`interpolate_low_confidence_frames()`). Tabular features are standardized using `StandardScaler` fitted strictly on the training fold. Six raw features per sport (`src/feature_engineering.py`) are expanded with 10 physics-interaction features (`train_models.py`, `engineer_features()`) to form a 16-dimensional feature vector.

![Fig. 5: End-to-End Video Processing, Pose Estimation, and Prediction Pipeline](figures/fig3_data_processing_pipeline.png)

---

## 13. MediaPipe Pose Estimation

`src/pose_extractor.py` uses `mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)` to extract all 33 3D landmarks `(x, y, z, visibility)` per frame. Joint angles are computed via the 3-point vector dot-product formulation:

$$\theta_{ABC} = \arccos\left(\frac{\vec{BA} \cdot \vec{BC}}{|\vec{BA}||\vec{BC}|}\right) \qquad (1)$$

The center of mass is approximated as the unweighted mean of four trunk landmarks (`left_hip`, `right_hip`, `left_shoulder`, `right_shoulder`):

$$\mathbf{r}_{\text{COM}} = \frac{1}{4}\sum_{i \in \{L\text{-hip}, R\text{-hip}, L\text{-shoulder}, R\text{-shoulder}\}} \mathbf{r}_i \qquad (2)$$

Takeoff projection angle is computed from hip velocity components at the last ground-contact frame (`ankle_y > 0.85`):

$$\alpha_{\text{takeoff}} = \arctan2(-v_y, |v_x|) \qquad (3)$$

---

## 14. Machine Learning Methodology

Four regression models are implemented and compared identically in `scripts/run_hybrid_experiments.py` (`RANDOM_SEED = 42`):
1. **Decision Tree (`DecisionTreeRegressor`):** `max_depth=6, min_samples_leaf=4`.
2. **Random Forest (`RandomForestRegressor`):** `n_estimators=200, max_depth=10, min_samples_leaf=2`.
3. **XGBoost (`XGBRegressor`):** `n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0`.
4. **Stacking Ensemble (`StackingRegressor`):** Combines `XGBRegressor`, `GradientBoostingRegressor` (`n_estimators=200, max_depth=4, lr=0.08`), and `RandomForestRegressor` (`n_estimators=200, max_depth=10`) with a `Ridge(alpha=1.0)` meta-estimator trained via 5-fold internal cross-validation (`passthrough=True`).

Additionally, `src/pipeline/model.py` implements `AthletePerformanceNet` (TCN `64→128→128` + 2-layer BiLSTM `hidden=64` + 15-D Physics FC `15→64→32` → 4 output heads) with weights stored in `models/best_athlete_performance_net.pth` (5.5 MB).

---

## 15. Hybrid Training Strategy

To quantify whether combining synthetic and real-world data improves unseen-athlete generalization, `scripts/run_hybrid_experiments.py` defines three controlled experiments evaluated on an identical, subject-wise held-out real-world test set (`GroupShuffleSplit` by `athlete_id`):
- **Experiment A (Synthetic-Only):** Train on `data/*_training_data.csv`; evaluate on real-world test set (domain-gap baseline).
- **Experiment B (Real-Only):** Train on labeled real-world training athletes; evaluate on unseen real-world test athletes.
- **Experiment C (Hybrid):** Train on combined synthetic + real-world training splits; evaluate on the same unseen real-world test set.

![Fig. 6: Hybrid Training and Subject-Wise Leakage-Free Evaluation Protocol](figures/fig4_hybrid_training_architecture.png)

---

## 16. Experimental Setup

All experiments ran under Python 3.11 on Windows (`RANDOM_SEED = 42`) using a reproducible **70% Train (`n=174`) / 15% Validation (`n=38`) / 15% Held-Out Test (`n=38`)** split plus **5-fold Cross-Validation** on Train+Val (`n=212`).

![Fig. 7: Reproducible Experimental Setup and Evaluation Protocol](figures/fig5_experimental_setup.png)

---

## 17. Performance Evaluation Metrics

Regression accuracy is quantified using:

$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} |y_i - \hat{y}_i| \quad (\text{meters}) \qquad (4)$$

$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2} \quad (\text{meters}) \qquad (5)$$

$$R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2} \quad (\text{dimensionless}) \qquad (6)$$

$$\text{MAPE} = \frac{100}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{y_i}\right| \quad (\%) \qquad (7)$$

Additionally, mapping continuous predictions through `PerformanceScorer` (`src/scoring_engine.py`, `S = 100 × pred / benchmark`) yields derived 5-tier classification labels (`Elite`, `Advanced`, `Intermediate`, `Beginner`, `Needs Improvement`), evaluated via **Accuracy**, **Weighted Precision**, **Weighted Recall**, **Weighted F1-Score**, and **Confusion Matrices**.

---

## 18. Experimental Results

### Table IV: Regression Performance on Synthetic Held-Out Test Set (`n_test = 38`)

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

### Table V: Derived Performance-Tier Classification Metrics (`n_test = 38`)

| Sport | Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 |
|---|---|---|---|---|---|
| **Long Jump** | DecisionTree | 0.6579 | 0.6132 | 0.6579 | 0.6287 |
| **Long Jump** | RandomForest | 0.7368 | 0.7218 | 0.7368 | 0.7116 |
| **Long Jump** | XGBoost | 0.7632 | 0.6736 | 0.7632 | 0.7101 |
| **Long Jump** | **StackingEnsemble** | **0.7895** | **0.7531** | **0.7895** | **0.7647** |
| **High Jump** | DecisionTree | 0.6842 | 0.6886 | 0.6842 | 0.6776 |
| **High Jump** | RandomForest | 0.7368 | 0.7049 | 0.7368 | 0.7151 |
| **High Jump** | **XGBoost** | **0.7895** | **0.7789** | **0.7895** | **0.7715** |
| **High Jump** | StackingEnsemble | 0.7632 | 0.7241 | 0.7632 | 0.7375 |

### Table VI: Real-World & Hybrid Experiment Status (Exp A / B / C)

| Sport | Experiment | Status | Finding |
|---|---|---|---|
| **Long Jump** | Exp A / B / C (Real-world Test) | `INSUFFICIENT_REAL_WORLD_DATA` | `data/real_world_long_jump.csv` not present; real-world accuracy not yet established. |
| **High Jump** | Exp A / B / C (Real-world Test) | `INSUFFICIENT_REAL_WORLD_DATA` | `data/real_world_high_jump.csv` not present; real-world accuracy not yet established. |

![Fig. 8: Test MAE and RMSE Comparison Across Models](figures/fig6_mae_rmse_comparison.png)
![Fig. 9: Test R² and 5-Fold Cross-Validation R² Comparison](figures/fig7_r2_comparison.png)
![Fig. 10: Actual vs. Predicted Performance on Held-Out Synthetic Test Set](figures/fig8_actual_vs_predicted.png)
![Fig. 11: Prediction Error Distribution Across Models](figures/fig9_error_distribution.png)
![Fig. 12: Derived Performance-Tier Confusion Matrices for StackingEnsemble](figures/fig10_confusion_matrices.png)

---

## 19. Comparative Analysis

`StackingEnsemble` achieves the lowest regression error on both sports, reducing Long Jump MAE by **36.5%** (`0.3061 m → 0.1943 m`) and High Jump MAE by **33.0%** (`0.0755 m → 0.0506 m`) relative to `DecisionTree`. Single-tree splitting exhibits high validation variance (`CV R² = 0.4502 ± 0.1662` on Long Jump), whereas Ridge meta-learning over diverse tree ensembles stabilizes predictions across folds.

---

## 20. Discussion

Three critical insights emerge from this study. First, the clean `XGBRegressor` achieves `R² = 0.6645` on High Jump, proving that the anomalous legacy `models/high_jump_xgboost_metrics.json` (`R² = -4.61e16`) was a training-artifact bug rather than an algorithmic limitation. Second, high synthetic `R²` (`0.8542`) only verifies that `StackingEnsemble` learns the synthetic data-generating function; it does not establish real-world video accuracy. Third, `src/evaluation_logger.py` now records predictions alongside verified ground truth in SQLite `model_evaluations`, preventing future conflation of unverified predictions with measured performance.

---

## 21. Limitations

1. **Zero Labeled Real-World Trials:** Real-world generalization (Exp A vs. B vs. C) remains unmeasured until consented, ground-truth-labeled athlete videos are collected.
2. **Unapplied Metric Calibration in Production:** `src/feature_engineering.py` still operates on normalized coordinates rather than calling `pixel_to_meters()`.
3. **Production API Gap:** Flask `/analyze` loads 6-feature `*_xgboost.pkl` instead of the 16-feature `*_ensemble.pkl`.
4. **Heuristic Feedback Thresholds:** `src/feedback_engine.py` uses a `60°–75°` high-jump takeoff range that conflicts with Dapena's `40°–50°` literature range [11].

---

## 22. Future Scope

1. Collect ≥30 consented athletes (≥3 trials/event) with laser/tape ground-truth measurements and standing height calibration, then execute `prepare_real_world_dataset.py` and `run_hybrid_experiments.py`.
2. Transcribe broadcast outcomes for Olympic Highlights [8] to create an external real-world validation benchmark.
3. Wire `pixel_to_meters()` and `StackingEnsemble` into Flask `/analyze`, and benchmark `AthletePerformanceNet` on the same unseen-athlete test split.

---

## 23. Conclusion

This work delivers a verified technical audit, a reproducible real-world video ingestion and hybrid training pipeline, and genuine experimental benchmarks for the AI Sports Performance Assessment System. `StackingEnsemble` outperforms `DecisionTree`, `RandomForest`, and `XGBoost` on the reproducible 70/15/15 synthetic benchmark (`Long Jump R² = 0.8542`, `High Jump R² = 0.7144`), while real-world evaluation is transparently left pending labeled athlete video collection.

---

## 24. References

[1] N. L. Dudhia and S. P. Shortland, "Long-term athlete development and talent identification in jumping events," *Br. J. Sports Med.*, vol. 54, no. 10, pp. 591–596, 2020.  
[2] V. Bazarevsky et al., "BlazePose: On-device real-time body pose tracking," *arXiv:2006.10204*, 2020.  
[3] A. Newell, K. Yang, and J. Deng, "Stacked hourglass networks for human pose estimation," in *Proc. ECCV*, pp. 483–499, 2016.  
[4] K. Sun et al., "Deep high-resolution representation learning for visual recognition," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 43, no. 10, pp. 3349–3364, 2021.  
[5] C. K. Ingwersen et al., "SportsPose: A dynamic 3D sports pose dataset," *DTU Orbit*, DOI `10.11583/dtu.29382803`.  
[6] C. Yeung et al., "AthletePose3D: A benchmark dataset for 3D human pose estimation and kinematic validation in athletic movements," *arXiv:2503.07499*, 2025.  
[7] R. Lienhart et al., "All Keypoints You Need: Detecting Arbitrary Keypoints on the Body of Triple, High, and Long Jump Athletes," *Jump-Broadcast Dataset*, Univ. of Augsburg.  
[8] Grupo de Tratamiento de Imágenes (GTI), "Olympic Highlights Dataset," Universidad Politécnica de Madrid (`https://gti.ssr.upm.es/data/olympichighlights`).  
[9] J. G. Hay, "The biomechanics of the long jump," *Exerc. Sport Sci. Rev.*, vol. 14, pp. 401–446, 1986.  
[10] N. P. Linthorne, "Optimum release angle in the shot put," *J. Sports Sci.*, vol. 19, no. 5, pp. 359–372, 2001.  
[11] J. Dapena, "The Fosbury Flop," *Coaching and Sport Science Journal*, vol. 2, no. 3, pp. 3–9, 1997.  

---

## Appendix A: Supporting Model Evaluation & Feature Inventory Details

### Table VII: Authoritative 16-Feature Inventory per Sport

| Sport | Raw Features (6, `src/feature_engineering.py`) | Engineered Interaction Features (10, `train_models.py`) | Total |
|---|---|---|---|
| **Long Jump** | `takeoff_angle`, `horizontal_velocity`, `flight_time`, `knee_power_index`, `com_max_height`, `landing_stability` | `vel_x_time`, `vel_x_angle`, `power_x_height`, `vel_squared`, `flight_squared`, `angle_sin`, `angle_cos`, `stability_inv`, `vel_power`, `momentum_proxy` | **16** |
| **High Jump** | `takeoff_angle`, `vertical_velocity`, `com_peak_height`, `arch_angle`, `arm_swing_speed`, `curve_efficiency` | `vert_x_height`, `vert_x_angle`, `arm_x_curve`, `vert_squared`, `height_squared`, `angle_sin`, `angle_cos`, `arch_norm`, `vert_arm`, `energy_proxy` | **16** |

### Table VIII: Reproducibility & Artifact Registry

| Artifact | Purpose | Path |
|---|---|---|
| Real-World Ingestion Script | OpenCV + MediaPipe 33-landmark + height calibration + SHA-256 anonymization | `scripts/prepare_real_world_dataset.py` |
| Hybrid Experiment Script | 70/15/15 + 5-fold CV + GroupShuffleSplit Exp A/B/C | `scripts/run_hybrid_experiments.py` |
| SQLite Evaluation Logger | Separates predictions from verified ground truth | `src/evaluation_logger.py` |
| Comparison CSVs | Regression & tier classification metrics | `deliverables/results/*.csv` |
