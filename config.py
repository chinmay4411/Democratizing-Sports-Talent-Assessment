"""
Configuration settings for the Sports ML Pipeline.
Defines keypoint mappings, optimal ranges, and system constants.
"""

import os

# ============================================================================
# KEYPOINT INDICES (COCO Format - 17 keypoints)
# ============================================================================
COCO_KEYPOINTS = {
    'nose': 0,
    'left_eye': 1,
    'right_eye': 2,
    'left_ear': 3,
    'right_ear': 4,
    'left_shoulder': 5,
    'right_shoulder': 6,
    'left_elbow': 7,
    'right_elbow': 8,
    'left_wrist': 9,
    'right_wrist': 10,
    'left_hip': 11,
    'right_hip': 12,
    'left_knee': 13,
    'right_knee': 14,
    'left_ankle': 15,
    'right_ankle': 16
}

# ============================================================================
# OPTIMAL METRIC RANGES (for insight generation)
# ============================================================================

# Long Jump Optimal Ranges
LONG_JUMP_OPTIMAL = {
    'approach_speed': (9.0, 11.5),      # m/s (elite: 10-11 m/s)
    'takeoff_angle': (18, 24),          # degrees (optimal: 20-22°)
    'jump_height': (0.8, 1.2),          # normalized units
    'air_time': (0.7, 1.0),             # seconds
    'knee_angle': (160, 180),           # degrees (near full extension)
    'torso_angle': (10, 25),            # degrees from vertical
    'symmetry_score': (0.85, 1.0)       # 1.0 = perfect symmetry
}

# High Jump Optimal Ranges
HIGH_JUMP_OPTIMAL = {
    'approach_speed': (6.0, 8.0),       # m/s (slower than long jump)
    'takeoff_angle': (45, 60),          # degrees (steeper)
    'jump_height': (1.2, 2.0),          # normalized units
    'air_time': (0.8, 1.2),             # seconds
    'knee_angle': (160, 180),           # degrees
    'torso_angle': (5, 15),             # degrees (more upright)
    'symmetry_score': (0.85, 1.0)
}

# ============================================================================
# GRADING THRESHOLDS
# ============================================================================
SCORE_GRADES = {
    'Poor': (0, 60),
    'Average': (60, 80),
    'Good': (80, 100)
}

# ============================================================================
# MODEL SETTINGS
# ============================================================================
MODEL_CONFIG = {
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 10,
        'min_samples_split': 5,
        'random_state': 42
    },
    'xgboost': {
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'random_state': 42
    }
}

# Test/train split ratio
TRAIN_TEST_SPLIT = 0.8
RANDOM_SEED = 42

# ============================================================================
# FILE PATHS
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

MODEL_PATH = os.path.join(MODELS_DIR, 'technique_model.pkl')
SCALER_PATH = os.path.join(MODELS_DIR, 'feature_scaler.pkl')
TRAINING_REPORT_PATH = os.path.join(MODELS_DIR, 'training_report.json')

# ============================================================================
# FEATURE NAMES (in order)
# ============================================================================
FEATURE_NAMES = [
    'approach_speed',
    'takeoff_angle',
    'jump_height',
    'air_time',
    'knee_angle',
    'torso_angle',
    'symmetry_score'
]

# ============================================================================
# PHYSICS CONSTANTS
# ============================================================================
GRAVITY = 9.81  # m/s^2 (for advanced physics calculations)

# Minimum confidence threshold for pose detection
MIN_KEYPOINT_CONFIDENCE = 0.3

# Smoothing window for temporal filtering
SMOOTHING_WINDOW = 5  # frames
