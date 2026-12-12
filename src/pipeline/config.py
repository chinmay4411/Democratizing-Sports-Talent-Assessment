"""
Central configuration for the physics-informed ML pipeline.
Defines joint topology, model hyperparameters, training settings, and scoring weights.
"""
import os
from pathlib import Path

# ─── Project Paths ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"

SPORTSPOSE_DIR = DATA_DIR / "sportspose"
ATHLETEPOSE3D_DIR = DATA_DIR / "athletepose3d"

# ─── Joint Definitions (H3.6M 17-joint format) ─────────────────────
NUM_JOINTS = 17
JOINT_NAMES = [
    "hip",              # 0  — root / pelvis
    "right_hip",        # 1
    "right_knee",       # 2
    "right_ankle",      # 3
    "left_hip",         # 4
    "left_knee",        # 5
    "left_ankle",       # 6
    "spine",            # 7
    "thorax",           # 8
    "neck",             # 9
    "head",             # 10
    "left_shoulder",    # 11
    "left_elbow",       # 12
    "left_wrist",       # 13
    "right_shoulder",   # 14
    "right_elbow",      # 15
    "right_wrist",      # 16
]

# Key joint indices
HIP_INDEX = 0
SPINE_INDEX = 7
THORAX_INDEX = 8
NECK_INDEX = 9
HEAD_INDEX = 10

LEFT_HIP_INDEX = 4
RIGHT_HIP_INDEX = 1
LEFT_KNEE_INDEX = 5
RIGHT_KNEE_INDEX = 2
LEFT_ANKLE_INDEX = 6
RIGHT_ANKLE_INDEX = 3

LEFT_SHOULDER_INDEX = 11
RIGHT_SHOULDER_INDEX = 14
LEFT_ELBOW_INDEX = 12
RIGHT_ELBOW_INDEX = 15
LEFT_WRIST_INDEX = 13
RIGHT_WRIST_INDEX = 16

# Joints used for center-of-mass approximation
COM_JOINT_INDICES = [HIP_INDEX, SPINE_INDEX, THORAX_INDEX,
                     LEFT_SHOULDER_INDEX, RIGHT_SHOULDER_INDEX]

# ─── Model Architecture ────────────────────────────────────────────
SEQ_LEN = 60                   # Fixed temporal sequence length
INPUT_DIM = NUM_JOINTS * 3     # Flattened pose per frame (17*3=51)
PHYSICS_FEATURE_DIM = 15       # Number of engineered features

# TCN config
TCN_CHANNELS = [64, 128, 128]
TCN_KERNEL_SIZE = 3

# LSTM config
LSTM_HIDDEN = 64
LSTM_LAYERS = 2

# Fusion / heads
FUSION_DIM = 160               # TCN/LSTM output + physics features
HEAD_HIDDEN = 64
DROPOUT = 0.3

# Number of output targets
NUM_REGRESSION_TARGETS = 3     # distance, speed, angle
NUM_OUTPUTS = 4                # + ranking score

# ─── Training ───────────────────────────────────────────────────────
LEARNING_RATE = 0.001
BATCH_SIZE = 32
MAX_EPOCHS = 100
EARLY_STOP_PATIENCE = 15
LR_SCHEDULER_PATIENCE = 5
LR_SCHEDULER_FACTOR = 0.5

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Loss weights for multi-task learning
LOSS_WEIGHT_DISTANCE = 1.0
LOSS_WEIGHT_SPEED = 1.0
LOSS_WEIGHT_ANGLE = 1.0
LOSS_WEIGHT_RANKING = 0.5

# ─── Performance Scoring ───────────────────────────────────────────
SCORE_WEIGHT_DISTANCE = 0.4
SCORE_WEIGHT_SPEED = 0.3
SCORE_WEIGHT_ANGLE = 0.2
SCORE_WEIGHT_ACCELERATION = 0.1

# Optimal takeoff angle (degrees) for long jump biomechanics
OPTIMAL_FLIGHT_ANGLE = 42.0
ANGLE_TOLERANCE = 5.0          # std dev for Gaussian penalty

# Growth potential thresholds (percentile within cohort)
GROWTH_HIGH_THRESHOLD = 70
GROWTH_MEDIUM_THRESHOLD = 40

# ─── Data Augmentation ─────────────────────────────────────────────
AUGMENT_NOISE_STD = 0.005      # Gaussian noise on joint positions (meters)
AUGMENT_MIRROR_PROB = 0.5      # Probability of left-right mirroring

# ─── Smoothing ──────────────────────────────────────────────────────
SAVGOL_WINDOW = 7              # Savitzky-Golay window length
SAVGOL_POLYORDER = 3           # Savitzky-Golay polynomial order

# ─── Default FPS ────────────────────────────────────────────────────
DEFAULT_FPS = 30.0

# ─── Checkpoint paths ──────────────────────────────────────────────
PRETRAIN_CHECKPOINT = MODELS_DIR / "pretrained_athlete_net.pth"
FINETUNE_CHECKPOINT = MODELS_DIR / "athlete_performance_net.pth"
BEST_CHECKPOINT = MODELS_DIR / "best_athlete_performance_net.pth"
