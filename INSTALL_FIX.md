# DEPENDENCY INSTALLATION FIX

Your `.venv` virtual environment doesn't have pip properly configured. Here are two solutions:

## Solution 1: Use System Python (Recommended)

Deactivate the virtual environment and install globally, or recreate the venv:

```powershell
# Deactivate current venv
deactivate

# Remove broken .venv
Remove-Item -Recurse -Force .venv

# Create new virtual environment
python -m venv .venv

# Activate it
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Solution 2: Install Without Virtual Environment (Quick Fix)

If you want to run immediately without venv:

```powershell
# Deactivate venv
deactivate

# Install to system Python
pip install xgboost scikit-learn pandas numpy mediapipe opencv-python matplotlib seaborn flask flask-cors scipy pillow

# Run demo
python demo.py
```

## Solution 3: Use the Pre-configured Environment

Use the `venv` folder I created earlier (not `.venv`):

```powershell
# Deactivate current environment
deactivate

# Activate the working venv
.\venv\Scripts\Activate.ps1

# Run demo (all dependencies already installed here!)
python demo.py
```

---

## After Installing Dependencies

Once dependencies are installed, run:

```powershell
# Train models
python src\model_training.py --sport long_jump --model xgboost --synthetic --n-samples 300 --output models\long_jump_xgboost.pkl
python src\model_training.py --sport high_jump --model xgboost --synthetic --n-samples 300 --output models\high_jump_xgboost.pkl

# Run demo
python demo.py


# Or start API server
python app.py
```

The models are already trained and saved in the `models/` folder from our earlier run, so you can skip training and just run `demo.py` directly after fixing the environment!
