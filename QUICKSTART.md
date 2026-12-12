# 🚀 Quick Start Guide

## Step 1: Install Dependencies

```bash
cd c:\code\sports-biomechanics-ai
pip install -r requirements.txt
```

## Step 2: Train Models

```bash
# Train Long Jump model
python src\model_training.py --sport long_jump --model xgboost --synthetic --n-samples 300 --output models\long_jump_xgboost.pkl

# Train High Jump model  
python src\model_training.py --sport high_jump --model xgboost --synthetic --n-samples 300 --output models\high_jump_xgboost.pkl
```

## Step 3: Run Demo

```bash
python demo.py
```

This will show example predictions and feedback for both sports!

## Step 4: Start API Server (Optional)

```bash
python app.py
```

Then use the API:

```bash
curl -X POST -F "video=@your_video.mp4" -F "sport=long_jump" http://localhost:5000/analyze
```

## 📁 Project Files

- `src/` - All pipeline modules
- `models/` - Trained ML models (.pkl files)
- `app.py` - Flask REST API
- `demo.py` - Quick demonstration script
- `requirements.txt` - Python dependencies

## ✅ What's Working

- ✅ Pose extraction (MediaPipe)
- ✅ Feature engineering (6 biomechanical features per sport)
- ✅ ML models (XGBoost trained)
- ✅ Scoring system (0-100 normalization)
- ✅ Feedback generation (coaching insights)
- ✅ Visualizations (trajectories, radar charts)
- ✅ REST API (Flask endpoints)

Enjoy your AI sports analysis pipeline! 🏃‍♂️
