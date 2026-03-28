# AI-Powered Sports Talent Analysis - ML Pipeline

**Build Date**: January 2026  
**Version**: 1.0.0  
**License**: MIT

A production-ready machine learning pipeline for analyzing athletic performance in Long Jump and High Jump using pose estimation and biomechanical feature extraction.

## 🎯 Overview

This system extracts biomechanical features from athlete videos using pose keypoints, calculates sports-specific physics metrics, and uses machine learning to evaluate technique quality and provide personalized coaching insights.

### Key Features

- ✅ **Resolution-Independent**: Normalizes all measurements relative to athlete height
- ✅ **Physics-Based**: Implements validated biomechanics formulas
- ✅ **ML-Powered**: RandomForest/XGBoost models for technique scoring
- ✅ **Production-Ready**: Modular architecture with comprehensive error handling
- ✅ **Mobile-Friendly**: Lightweight, optimized for edge deployment
- ✅ **Actionable Insights**: Generates strengths, weaknesses, and training recommendations

---

## 📁 Project Structure

```
sports_ml_pipeline/
├── config.py                  # Configuration and constants
├── feature_extraction.py      # Biomechanical feature extraction
├── physics_calculations.py    # Physics formulas and validation
├── dataset_schema.py          # Dataset structure and utilities
├── train_model.py             # ML training pipeline
├── inference.py               # End-to-end inference
├── report_generator.py        # Report formatting
├── utils.py                   # Helper functions
├── requirements.txt           # Dependencies
├── README.md                  # This file
├── data/
│   └── sample_dataset.csv     # Sample training data
├── models/
│   ├── technique_model.pkl    # Trained model (generated)
│   └── feature_scaler.pkl     # Feature scaler (generated)
└── examples/
    └── example_usage.py       # Usage demonstrations
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or navigate to project directory
cd sports_ml_pipeline

# Install dependencies
pip install -r requirements.txt
```

### 2. Train a Model

```bash
# Trains on synthetic sample data
python train_model.py
```

**Output**:
- `models/technique_model.pkl` - Trained RandomForest model
- `models/feature_scaler.pkl` - StandardScaler for normalization
- `models/training_report.json` - Evaluation metrics

### 3. Run Inference

```python
import numpy as np
from inference import run_inference

# Load your pose keypoints (COCO format: frames x 17 x 3)
keypoints = np.load('athlete_keypoints.npy')
fps = 30.0

# Run analysis
results = run_inference(
    keypoints=keypoints,
    fps=fps,
    sport='long_jump',
    athlete_id='ATH_001'
)

# Print report
from report_generator import print_report
print_report(results)
```

---

## 📊 Dataset Format

### Input Features (7 metrics)

| Feature | Description | Units | Optimal Range (Long Jump) |
|---------|-------------|-------|----------------------------|
| `approach_speed` | Horizontal velocity at approach | normalized/s | 9.0 - 11.5 |
| `takeoff_angle` | Angle at takeoff | degrees | 18 - 24 |
| `jump_height` | Maximum hip height | normalized | 0.8 - 1.2 |
| `air_time` | Time in air | seconds | 0.7 - 1.0 |
| `knee_angle` | Knee extension at takeoff | degrees | 160 - 180 |
| `torso_angle` | Torso lean from vertical | degrees | 10 - 25 |
| `symmetry_score` | Left-right symmetry | 0-1 | 0.85 - 1.0 |

### Label Format

- **Regression**: `technique_score` ∈ [0, 100]
- **Classification**: `technique_grade` ∈ {Poor, Average, Good}

### CSV Schema

```csv
athlete_id,sport,approach_speed,takeoff_angle,jump_height,air_time,knee_angle,torso_angle,symmetry_score,technique_score
ATH_0001,long_jump,10.2,21.5,0.95,0.85,165.0,18.0,0.92,85.5
```

---

## 🛠️ Module Documentation

### 1. Feature Extraction (`feature_extraction.py`)

**Main Function**: `extract_all_features(keypoints, fps, sport)`

Extracts 7 biomechanical features from COCO-format pose keypoints.

**Key Functions**:
- `normalize_keypoints()` - Resolution-independent normalization
- `calculate_velocities()` - Frame-to-frame velocity
- `detect_takeoff_landing_frames()` - Automatic phase detection
- `calculate_joint_angle()` - Joint angle computation
- `calculate_symmetry_score()` - Bilateral comparison

### 2. Physics Calculations (`physics_calculations.py`)

Implements validated physics formulas for sports biomechanics.

**Functions**:
- `calculate_speed()` - Speed from displacement/time
- `calculate_angle_from_velocity()` - Takeoff angle using arctan2
- `calculate_jump_height()` - Vertical displacement
- `validate_physics_consistency()` - Cross-metric validation

### 3. Dataset Schema (`dataset_schema.py`)

Data structure definitions and validation.

**Functions**:
- `create_sample_dataset()` - Generate synthetic training data
- `validate_features()` - Check feature validity
- `split_dataset()` - Train/test split
- `load_dataset_from_csv()` - CSV loading with validation

### 4. ML Training (`train_model.py`)

Complete training pipeline with evaluation.

**Usage**:
```python
from train_model import train_from_csv

model, scaler, metrics = train_from_csv(
    csv_path='data/my_dataset.csv',
    model_type='random_forest'
)

print(f"Test RMSE: {metrics['test_rmse']:.2f}")
print(f"Test R²: {metrics['test_r2']:.4f}")
```

### 5. Inference (`inference.py`)

End-to-end athlete analysis pipeline.

**Workflow**:
1. Load keypoints
2. Extract features
3. Run ML inference
4. Generate insights
5. Create report

### 6. Report Generator (`report_generator.py`)

Structured JSON/text report formatting.

**Functions**:
- `create_report()` - Build complete report
- `print_report()` - Console output
- `save_report_json()` - Save as JSON
- `save_report_text()` - Save as formatted text

---

## 🔧 Advanced Usage

### Custom Dataset Training

```python
import pandas as pd
from dataset_schema import create_training_sample, save_dataset_to_csv

# Create your dataset
samples = []
for video in my_videos:
    features = extract_features_from_video(video)
    label = get_coach_score(video)  # Your labeling method
    
    sample = create_training_sample(features, label, athlete_id=video.id)
    samples.append(sample)

# Save and train
save_dataset_to_csv(samples, 'data/custom_dataset.csv')

from train_model import train_from_csv
train_from_csv('data/custom_dataset.csv')
```

### Batch Processing

```python
import glob
from inference import load_keypoints_from_file, run_inference
from report_generator import save_report_json

keypoint_files = glob.glob('keypoints/*.npy')

for kp_file in keypoint_files:
    keypoints, metadata = load_keypoints_from_file(kp_file)
    
    results = run_inference(
        keypoints=keypoints,
        fps=30.0,
        sport='long_jump',
        athlete_id=metadata.get('athlete_id', 'unknown')
    )
    
    save_report_json(results, f"reports/{results['athlete_id']}.json")
```

### Integration with AthletePose3D

```python
# Load AthletePose3D COCO keypoints
keypoints = np.load('AthletePose3D/data/train_set/S1/LongJump_1_cam_1_coco.npy')

# Extract features and analyze
from inference import compute_features_from_keypoints
features = compute_features_from_keypoints(keypoints, fps=120.0, sport='long_jump')
```

---

## 📈 Model Performance

Based on synthetic test data (100 samples):

| Metric | Value |
|--------|-------|
| Test RMSE | ~12-15 |
| Test MAE | ~8-10 |
| Test R² | ~0.75-0.85 |

**Note**: Performance on real data depends on dataset quality and size.

---

## 🎓 For Capstone Projects

This pipeline is designed for final-year engineering capstone projects. Key highlights:

### Academic Contributions
1. **Novel Feature Engineering**: Resolution-independent biomechanical metrics
2. **Physics Integration**: Validates ML predictions against physics laws
3. **Production Architecture**: Industry-standard modular design
4. **Social Impact**: Democratizes sports coaching for underserved communities

### Presentation Points
- Addresses real-world problem (sports talent scouting)
- Combines computer vision, ML, and sports science
- Mobile-deployable (low compute requirements)
- Generates actionable insights (not just scores)
- Extensible to other sports

---

## 🔮 Future Enhancements

- [ ] Real-time MediaPipe integration
- [ ] 3D pose estimation support
- [ ] Temporal sequence models (LSTM/Transformer)
- [ ] Multi-athlete comparison dashboard
- [ ] Video annotation overlay
- [ ] Mobile app (React Native/Flutter)

---

## 📝 Citation

If you use this pipeline in your research or project:

```bibtex
@software{sports_ml_pipeline_2026,
  title={AI-Powered Sports Talent Analysis ML Pipeline},
  author={Your Name},
  year={2026},
  description={Machine learning pipeline for biomechanical analysis of athletic performance}
}
```

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Additional sports (Triple Jump, Pole Vault)
- Enhanced pose extraction
- Advanced ML models
- Visualization tools

---

## 📧 Contact

For questions or collaboration:
- **Project Lead**: [Your Name]
- **Email**: [your.email@university.edu]
- **Institution**: [Your University]

---

## 🙏 Acknowledgments

- **AthletePose3D Dataset**: Calvin Yeung et al. (CVPR 2025)
- **Kaggle Olympics Data**: Michael de la Maza
- **MediaPipe**: Google Research
- **Scikit-learn**: Python ML community

---

**Built with ❤️ for democratizing sports talent identification**
