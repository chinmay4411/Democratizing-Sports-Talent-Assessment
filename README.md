# AI Sports Biomechanics Analysis Pipeline

A production-ready machine learning pipeline for analyzing athletic performance in **Long Jump** and **High Jump** using pose estimation, biomechanical feature extraction, and predictive modeling.

![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-green.svg)
![Flask](https://img.shields.io/badge/Flask-3.0-red.svg)

## 🎯 Features

- **Pose Extraction**: MediaPipe BlazePose for 33-point body tracking
- **Biomechanical Analysis**: Sport-specific feature engineering (angles, velocities, trajectories)
- **ML Prediction**: RandomForest & XGBoost models for performance prediction
- **Scoring System**: Normalized 0-100 performance scores
- **Automated Feedback**: Rule-based coaching suggestions
- **Visualizations**: COM trajectory, angle timelines, radar charts
- **REST API**: Flask-based API for easy integration

## 📋 System Requirements

- Python 3.8 or higher
- 4GB RAM minimum
- GPU optional (CPU mode supported)
- Windows/Linux/MacOS

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
cd c:\code
git clone <repository-url> sports-biomechanics-ai
cd sports-biomechanics-ai

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Initial Models

```bash
# Train Long Jump model (XGBoost)
python src/model_training.py --sport long_jump --model xgboost --synthetic --n-samples 300 --output models/long_jump_xgboost.pkl

# Train High Jump model (XGBoost)
python src/model_training.py --sport high_jump --model xgboost --synthetic --n-samples 300 --output models/high_jump_xgboost.pkl

# Optional: Train RandomForest models
python src/model_training.py --sport long_jump --model random_forest --synthetic --output models/long_jump_rf.pkl
python src/model_training.py --sport high_jump --model random_forest --synthetic --output models/high_jump_rf.pkl
```

### 3. Start API Servers

#### Option A: Flask REST API (Video Analysis & Visualization)
```bash
python app.py
```
Server runs at `http://localhost:3456` (API docs at `http://localhost:3456/`).

#### Option B: FastAPI Deep Learning Server (Physics-Informed Fusion)
```bash
python run_api.py
```
Server runs at `http://localhost:8000` (Interactive Swagger docs at `http://localhost:8000/docs`).

### 4. Analyze a Video

#### Using Flask REST API
```bash
curl -X POST -F "video=@sample_jump.mp4" -F "sport=long_jump" -F "fps=30" http://localhost:3456/analyze
```

#### Using Python Script
```python
import requests

with open('athlete_video.mp4', 'rb') as f:
    response = requests.post(
        'http://localhost:3456/analyze',
        files={'video': f},
        data={'sport': 'long_jump', 'fps': 30}
    )

result = response.json()
print(f"Score: {result['analysis']['score']}/100")
print(f"Predicted Distance: {result['analysis']['predicted_distance']}m")
```

### 5. Launch the Athlete Web Dashboard (Phase 3)

The project includes an athlete & coach web dashboard with glassmorphism UI, video drag-and-drop, trajectory parabola canvas, multi-axis radar chart, and live coaching feedback:

#### Option A: Direct Browser Access via Flask
Start `python app.py` and navigate to:
```
http://localhost:3456/app
```

#### Option B: Vite Live Dev Server
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173/` (proxies API requests to `:3456`).

### 6. Database & Authentication Layer (Phase 4)

Built with **SQLAlchemy ORM**, **bcrypt** password hashing, and **JWT** session tokens:

- **Database**: SQLite (`data/sports_ai.db`) for zero-config local dev; PostgreSQL ready via `DATABASE_URL`.
- **Entities**: Users, Athlete Profiles, Assessments, Biomechanical Metrics, Reports, Model Versions.
- **REST Endpoints**:
  - `POST /api/v1/auth/register` — Create athlete / coach account
  - `POST /api/v1/auth/login` — Issue JWT Bearer token
  - `GET /api/v1/auth/me` — Authenticated user details
  - `GET/POST /api/v1/athletes/profile` — Biometric profile management
  - `GET /api/v1/assessments/history` — Historical trial tracking
  - `GET /api/v1/assessments/<id>` — Deep inspection of specific trial

### 7. Run Automated Tests

The repository includes a comprehensive 198-test unit/integration suite plus an end-to-end API suite covering geometry utils, feature engineering, scoring engine, feedback generation, pose extraction, database ORM, evaluation logging, and Flask/FastAPI endpoints:

```bash
# Run all 198 automated tests
pytest -v

# Run end-to-end API & webcam video verification
python scripts/run_e2e_app_tests.py

# Run with test coverage
pytest --cov=src --cov-report=term-missing
```

### 8. Run with Docker Compose

```bash
# Start Flask (port 3456) and FastAPI (port 8000) containers
docker-compose up -d --build

# View logs
docker-compose logs -f
```

## 📊 Pipeline Workflow

```
Video Input (MP4)
    ↓
[1] Pose Extraction (MediaPipe)
    ↓
[2] Feature Engineering (6 features per sport)
    ↓
[3] ML Prediction (XGBoost/RandomForest)
    ↓
[4] Performance Scoring (0-100 normalization)
    ↓
[5] Feedback Generation (Rule-based)
    ↓
Output: JSON Report + Visualizations
```

## 🏃 Sports & Features

### Long Jump
1. **Takeoff Angle** (18-22° optimal)
2. **Horizontal Velocity** (approach speed)
3. **Flight Time** (airborne duration)
4. **Knee Power Index** (extension explosiveness)
5. **COM Max Height** (center of mass peak)
6. **Landing Stability** (touchdown variance)

### High Jump
1. **Takeoff Angle** (60-75° optimal)
2. **Vertical Velocity** (upward speed)
3. **COM Peak Height** (maximum elevation)
4. **Back Arch Angle** (Fosbury Flop technique)
5. **Arm Swing Speed** (momentum contribution)
6. **Curve Efficiency** (approach path optimization)

## 📁 Project Structure

```
sports-biomechanics-ai/
├── src/
│   ├── pose_extractor.py          # MediaPipe integration
│   ├── feature_engineering.py      # Biomechanical calculations
│   ├── model_training.py           # ML training pipeline
│   ├── scoring_engine.py           # Performance normalization
│   ├── feedback_engine.py          # Coaching insights
│   ├── visualization.py            # Plotting utilities
│   └── utils.py                    # Helper functions
├── models/                         # Trained .pkl files
├── data/
│   └── keypoints_cache/           # Extracted pose JSON
├── uploads/                        # Uploaded videos
├── output/                         # Generated visualizations
├── app.py                          # Flask REST API
├── requirements.txt
└── README.md
```

## 🔧 Command-Line Usage

### Extract Pose Keypoints

```bash
python src/pose_extractor.py --video athlete.mp4 --output data/keypoints.json --visualize
```

### Extract Features

```bash
python src/feature_engineering.py --keypoints data/keypoints.json --sport long_jump --fps 30
```

### Train Custom Model

```bash
python src/model_training.py --sport long_jump --model xgboost --data my_dataset.csv --output models/custom_model.pkl
```

### Generate Visualizations

```bash
python src/visualization.py --keypoints data/keypoints.json --sport long_jump --output-dir output/viz
```

## 📊 Dataset Inventory & Separation Policy

The repository enforces strict separation between **synthetic physics-based tabular data**, **external pose-only broadcast images**, and **real-world distance-labeled trials**:

| Category | Dataset / File | Samples / Frames | Labels Provided | Used For |
|---|---|---|---|---|
| **Synthetic Tabular** | `data/long_jump_training_data.csv` | 250 synthetic trials (174 train / 38 val / 38 test) | `distance` (m) | ML distance model training & ablation |
| **Synthetic Tabular** | `data/high_jump_training_data.csv` | 250 synthetic trials (174 train / 38 val / 38 test) | `height` (m) | ML bar-clearance model training |
| **External Real Pose (Athletics)** | `data/jump-broadcast.zip` -> `data/external/unified_jump_broadcast_keypoints.csv` | 1,927 loaded frames (1,805 train / 122 val; 146 train / 8 val athletes; 0 overlap) | 20 body keypoints harmonized to 13-joint canonical schema (**no distance labels**) | Athletics pose transfer & occlusion audit |
| **External Real Pose (Ski Jump)** | `data/youtube_skijump_dataset.zip` -> `data/external/unified_skijump_body_keypoints.csv` & `skijump_equipment_keypoints.csv` | 2,307 loaded frames (2,159 train / 148 val; 110 train / 7 val athletes; 0 overlap) | Anatomical joints (ski gear separated; **no jump-distance labels**) | Cross-sport pose transfer testing |
| **Real-World Distance Trials** | `data/sports_ai.db` (`assessments`), `data/real_world_manifest_template.csv` | **0 verified labeled jump trials** (`INSUFFICIENT_REAL_WORLD_DATA`) | Measured official jump distance/height + athlete ID + consent flag | Hybrid synthetic-to-real validation (`scripts/run_hybrid_experiments.py`) |

> **Critical Integrity Rule:** `Jump-Broadcast` and `Ski Jump` contain **pose keypoints only** (zero distance or bar-height ground truth). Therefore, `data/external/unified_jump_broadcast_keypoints.csv` is never mixed with distance regression labels and is strictly scoped to pose localization experiments (`scripts/run_pose_transfer_experiment.py`).

## 📈 Model Performance & Benchmarks

### 1. Distance & Height Regression (Synthetic Test Split, `n=38`, 16 Engineered Features)

Models are tuned strictly via 5-fold CV on the 70% training split (`n=174`), selected by validation R² (`n=38`), and evaluated once on the untouched 15% test split (`n=38`). Note that `Optimized_StackingEnsemble` (`optimized_v2`) and `Ridge_v3` are both saved in `models/`, and `app.py` dynamically selects whichever artifact has the higher validation R²:

| Sport | Model Artifact | Val R² | Test MAE | Test RMSE | Test R² | Inference Latency |
|---|---|---|---|---|---|---|
| **Long Jump** | `models/long_jump_optimized.pkl` (`Optimized_StackingEnsemble`) | **0.7902** | 0.1961 m | **0.2617 m** | **0.8532** | 54.261 ms/sample |
| **Long Jump** | `models/long_jump_ridge_v3.pkl` (`Ridge`, `alpha=5.0`, `StandardScaler`) | 0.7872 | **0.1933 m** | 0.2623 m | 0.8526 | **0.067 ms/sample** |
| **Long Jump** | `Tuned_XGBoost` (16 features) | 0.7239 | 0.2431 m | 0.3230 m | 0.7764 | 0.560 ms/sample |
| **Long Jump** | Baseline `models/long_jump_xgboost.pkl` (6 raw features) | — | 0.2841 m | 0.3673 m | 0.4910 | — |
| **High Jump** | `models/high_jump_optimized.pkl` (`Optimized_StackingEnsemble`) | **0.8345** | **0.0508 m** | **0.0680 m** | **0.7141** | 68.028 ms/sample |
| **High Jump** | Repaired `models/high_jump_xgboost.pkl` (6 raw features fallback) | — | — | 0.0757 m | 0.6581 | — |

*Original pre-optimization artifacts are preserved in `models/backup_pre_optimization/`.*
*Real-world hybrid evaluation status: **`INSUFFICIENT_REAL_WORLD_DATA`** (awaiting labeled athlete videos).*

### 2. Athletics Pose Domain Transfer (`scripts/run_pose_transfer_experiment.py`, Jump-Broadcast Val `n=115`)

| Experiment | Train Frames | Normalized MPJPE ↓ | PCK@0.10 ↑ | PCK@0.20 ↑ |
|---|---|---|---|---|
| **A: Jump-Broadcast Train Only** | 1,744 | **0.6177** | **7.61%** | **24.78%** |
| **B: YouTube Skijump Zero-Shot** | 2,129 | 1.3487 | 1.52% | 5.00% |
| **C: Combined (JB + Skijump)** | 3,873 | 0.6619 | 5.22% | 22.17% |

Result: Athletics-specific pose estimation works best when trained exclusively on **Jump-Broadcast**; adding cross-domain ski-jump poses degrades localization accuracy.

### 3. MediaPipe Video Extraction Efficiency Benchmark (90 Frames, 1280×720 `.webm`)

| Configuration | Effective FPS ↑ | Elapsed (s) ↓ | Mean Visibility | 2D Drift vs Baseline |
|---|---|---|---|---|
| Baseline (`complexity=2`, `1280×720`, `stride=1`) | 5.32 FPS | 16.927 s | 0.8785 | 0.0000 |
| Resized (`complexity=2`, `width=640`, `stride=1`) | 5.37 FPS | 16.750 s | 0.9154 | 0.0136 |
| **Balanced (`complexity=1`, `width=640`, `stride=1`)** | **17.81 FPS (3.35×)** | **5.054 s** | **0.9283** | 0.0170 |
| Fast (`complexity=1`, `width=640`, `stride=2`, 45 frames) | 16.45 FPS | 2.736 s | 0.9299 | 0.0190 |

## 🧪 Collecting Real-World Labeled Data (Hybrid Pipeline)

To eliminate the synthetic-to-real domain gap and unlock real-world Experiments A/B/C:

1. **Populate the manifest**: Copy/fill `data/real_world_manifest_template.csv` with recorded jump videos (`video_path`, anonymized `athlete_id`, `trial_id`, `sport`, measured `ground_truth_value` in meters, `athlete_height_m`, `camera_fps`, `consent_verified`).
2. **Extract anonymized features**:
   ```bash
   python scripts/prepare_real_world_dataset.py --manifest data/real_world_manifest_template.csv
   ```
3. **Run hybrid synthetic-to-real experiments** (athlete-grouped splits, zero leakage):
   ```bash
   python scripts/run_hybrid_experiments.py
   ```

## ⚠️ Known Limitations & Safeguards

- **Synthetic-only distance validation**: Because zero ground-truth real athlete distance trials exist in the current workspace, real-world distance prediction MAE/RMSE/R² is unverified (`INSUFFICIENT_REAL_WORLD_DATA`). Every `/analyze` response sets `"is_verified_ground_truth": false` and includes a prediction disclaimer.
- **Monocular scale & camera angle sensitivity**: Feature scaling depends on anthropometric height heuristics and assumes an approximately perpendicular side-on camera view (`takeoff` to `landing`).
- **Out-of-distribution (OOD) protection**: Non-jump or stationary webcam uploads trigger `OOD_WARNING` in `data_quality.quality_status`, clamping `flight_time` to `[0.1, 1.5]`s and distance/height outputs to physiologically valid bounds (`[1.0, 9.5]`m long jump, `[0.8, 2.6]`m high jump).
- **WebM container metadata quirk**: Variable-frame-rate `.webm` uploads can report invalid negative `CAP_PROP_FRAME_COUNT` headers in OpenCV; `PoseExtractor` now handles these safely as `"unknown"` and logs the actual decoded frame count.

## 🎨 API Endpoints

### `POST /analyze`
Analyze athlete performance from video

**Request:**
- `video`: MP4/AVI/MOV file (multipart)
- `sport`: `long_jump` or `high_jump`
- `fps`: Frame rate (default: 30)

**Response:**
```json
{
  "status": "success",
  "analysis": {
    "sport": "long_jump",
    "predicted_distance": 6.8,
    "score": 80,
    "category": "Advanced",
    "strengths": ["Excellent takeoff angle", "Strong approach velocity"],
    "improvements": ["Increase knee extension power"],
    "feature_breakdown": {...}
  },
  "visualizations": {
    "trajectory": "/output/20260213_120000/trajectory.png",
    "angles": "/output/20260213_120000/angles.png",
    "radar": "/output/20260213_120000/radar.png"
  }
}
```

### `GET /models/info`
List available trained models with metrics

### `POST /train`
Train new model (admin endpoint)

## 🎥 Video Requirements

- **Format**: MP4, AVI, or MOV
- **Duration**: 3-15 seconds (covering approach-takeoff-landing)
- **Camera Angle**: Side view preferred (perpendicular to motion)
- **Resolution**: 720p or higher
- **Frame Rate**: 30-60 FPS
- **Visibility**: Clear view of full athlete body

## 🧪 Testing

```bash
# Test with synthetic data
python src/model_training.py --sport long_jump --synthetic --n-samples 50

# Validate feature extraction
python src/feature_engineering.py --keypoints data/sample.json --sport long_jump

# Check API health
curl http://localhost:3456/health
```

## 🚀 Advanced Features

### LSTM Sequence Modeling (Optional)

For temporal pattern recognition:

```python
from src.lstm_model import LSTMPerformanceModel

model = LSTMPerformanceModel(sport='long_jump', sequence_length=30)
model.train(X_sequences, y)
```

### Real-Time Webcam Analysis

```python
from src.pose_extractor import PoseExtractor
import cv2

extractor = PoseExtractor()
cap = cv2.VideoCapture(0)  # Webcam

while True:
    ret, frame = cap.read()
    # Process frame...
```

## 📊 Performance Benchmarks

| Level | Long Jump | High Jump |
|-------|-----------|-----------|
| Youth | 3.5m | 1.2m |
| High School | 5.5m | 1.7m |
| College | 7.0m | 2.0m |
| National | 7.8m | 2.2m |
| Elite | 8.5m | 2.4m |

## 🤝 Contributing

For production use with real athlete data:

1. Collect labeled dataset (videos + ground truth measurements)
2. Replace synthetic data in `model_training.py`
3. Retrain models with `--data your_dataset.csv`
4. Validate on holdout test set

## 📝 License

MIT License - See LICENSE file for details

## 🙏 Acknowledgments

- **MediaPipe** by Google for pose estimation
- Sports biomechanics research literature
- XGBoost and scikit-learn communities

## 📞 Support

For issues or questions:
- Open GitHub issue
- Check documentation in `docs/`
- Review API examples in `examples/`

---

**Built with ❤️ for athletes and coaches worldwide**
