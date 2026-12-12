# Dataset Documentation: Synthetic & Real-World Candidate Analysis

---

## Table 1: Datasets Currently Used in the Project

| Property | `long_jump_training_data.csv` | `high_jump_training_data.csv` |
|---|---|---|
| **Category** | Internally generated **synthetic** dataset | Internally generated **synthetic** dataset |
| **Generation Script** | `create_training_data.py` (NumPy RNG, `seed=42`) | `create_training_data.py` (NumPy RNG, `seed=42`) |
| **Total Samples** | 250 rows | 250 rows |
| **Simulated Athletes** | Not explicitly modeled (250 independent samples; labeled by performance tier: `Olympic/Elite`, `National`, `College`, `High School`) | Not explicitly modeled (250 independent samples; labeled by performance tier) |
| **Movement Sequences** | 0 real/simulated video sequences (tabular only) | 0 real/simulated video sequences (tabular only) |
| **Sports Covered** | Long Jump | High Jump |
| **Feature Columns (6 raw)** | `takeoff_angle`, `horizontal_velocity`, `flight_time`, `knee_power_index`, `com_max_height`, `landing_stability` | `takeoff_angle`, `vertical_velocity`, `com_peak_height`, `arch_angle`, `arm_swing_speed`, `curve_efficiency` |
| **Engineered Features (+10)** | `vel_x_time`, `vel_x_angle`, `power_x_height`, `vel_squared`, `flight_squared`, `angle_sin`, `angle_cos`, `stability_inv`, `vel_power`, `momentum_proxy` (16 total) | `vert_x_height`, `vert_x_angle`, `arm_x_curve`, `vert_squared`, `height_squared`, `angle_sin`, `angle_cos`, `arch_norm`, `vert_arm`, `energy_proxy` (16 total) |
| **Target Variable** | `distance` (meters; observed range `5.82–8.80 m`, mean `7.51 m`) | `height` (meters; observed range `1.930–2.500 m`, mean `2.214 m`) |
| **Label Generation** | Deterministic linear formula of sampled features + Gaussian noise, clipped to `[4.2, 8.8]` m | Deterministic linear formula of sampled features + Gaussian noise, clipped to `[1.45, 2.50]` m |
| **Preprocessing** | `StandardScaler` fit on training split only (`train_models.py`, `run_hybrid_experiments.py`) | `StandardScaler` fit on training split only |
| **Train / Val / Test Split** | Original `train_models.py`: 80/20 + 5-fold CV; New `run_hybrid_experiments.py`: **70% train (174) / 15% val (38) / 15% test (38)** + 5-fold CV on train+val | **70% train (174) / 15% val (38) / 15% test (38)** + 5-fold CV on train+val |
| **Key Limitations** | No camera noise, occlusion, lighting variation, or monocular depth error; models learn the synthetic generator formula rather than real biomechanics | Same synthetic-to-real domain gap; `takeoff_angle` sampled around `N(68°, 5.5°)` which differs from published Fosbury Flop takeoff angles (`40°–50°`) |

---

## Table 2: Publicly Available Real-World Datasets Recommended for Integration

| Dataset Name | Official URL & Reference | Modality & Volume | Athletes & Sports | Annotations & Keypoints | Ground-Truth Jump Distance / Bar Height? | License & Usage | Suitability for Long & High Jump Assessment |
|---|---|---|---|---|---|---|---|
| **Jump-Broadcast Dataset** | [Uni Augsburg MMC](https://www.uni-augsburg.de/en/fakultaet/fai/informatik/prof/mmc/research/datensatze/) (Lienhart et al., CVPR Workshop) | **Image dataset** extracted from 26 TV/YouTube videos (~27 h): **2,403 hand-annotated images** + 1,797 masks | 193 unique male & female athletes; **Long Jump, High Jump, Triple Jump** | 20 hand-annotated body keypoints + segmentation masks | **No** (pose/keypoint benchmark only, no distance/height labels) | Research/academic dataset distribution via Uni Augsburg | **High for 2D pose fine-tuning/validation** on jump athletes; requires manual outcome labeling or pairing for distance/height regression |
| **Olympic Highlights Dataset** | [GTI SSR UPM](https://gti.ssr.upm.es/data/olympichighlights) (UPM, 2015–2025 broadcasts) | **Full-length broadcast videos**: 20 competition finals (~10.2 h), **938 highlight events** | 137 distinct athletes; **High Jump, Long Jump, Javelin, Pole Vault** (5 videos/event) | Frame-level temporal segments (`HL`, `UN`, `NHL`) + athlete identity | **No direct CSV** (broadcast graphics/outcomes must be manually transcribed if used) | Public research benchmark (annotations + metadata package) | **High for real-world video ingestion & athlete-wise trial extraction**; requires MediaPipe extraction + manual outcome transcription & camera calibration |
| **SportsPose Dataset** | [DTU Orbit](https://orbit.dtu.dk/en/datasets/the-sportspose-dataset/) (Ingwersen et al., DOI `10.11583/dtu.29382803`) | **Multi-view video + 3D poses**: ~1.5M frames, **>176,000 3D poses**, 7 camera views | 24 subjects; **Soccer, Tennis, Jump, Baseball Pitch, Volleyball** | 3D markerless poses validated vs. optical mocap (MPJPE = 34.5 mm) | **No** (no track-and-field long jump distance or high jump bar height) | Free for **academic use only** | **Medium**: ideal for validating 3D joint-angle/pose accuracy on dynamic jumping, NOT directly labeled for long/high jump outcomes |
| **AthletePose3D** *(toolkit in repo)* | `datasetsml/AthletePose3D-main/` (Yeung et al., arXiv:2503.07499, CVSports 2025) | **3D pose dataset**: 1.3M frames, 165,000 postures (data files **not** downloaded locally) | 12 sports | 3D athletic poses (H3.6M 17-joint format) | **No** jump distance/bar-height labels | Separate research license download required | **High for pose pretraining** (`AthletePerformanceNet`), not a standalone jump-outcome dataset |

---

## Table 3: Dataset Information That Could Not Be Verified

| Item | Reason Not Verified | Required Action |
|---|---|---|
| Exact license text & redistribution terms for Jump-Broadcast & Olympic Highlights | Only summary pages inspected; full EULA/download archives not downloaded | Download official license files from Uni Augsburg and UPM before redistribution |
| Exact `AthletePose3D` pretraining subset used for `models/best_athlete_performance_net.pth` | `.pth` checkpoint (5.5 MB) exists, but `.npy`/`.pkl` data files and training logs are absent | Document exact training data/splits or retrain with logged provenance |
| Identity/labels of `uploads/*.webm` recordings | 7 non-empty webcam `.webm` files exist in `uploads/` (`1280×720`, `16.58 fps`), but `assessments` table in `sports_ai.db` has 0 rows | Do not use unlabeled `uploads/*.webm` as ground-truth evaluation data |

