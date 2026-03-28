"""
Sports ML Pipeline - AI-Powered Athletic Performance Analysis

A production-ready machine learning pipeline for analyzing Long Jump and High Jump
performance using pose estimation and biomechanical feature extraction.

Modules:
- config: Configuration and constants
- feature_extraction: Biomechanical feature extraction from pose keypoints
- physics_calculations: Physics-based sports metrics
- dataset_schema: Dataset structure and validation
- train_model: ML training pipeline
- inference: End-to-end inference and analysis
- report_generator: Report formatting and output
- utils: Helper utilities

Quick Start:
------------
from sports_ml_pipeline import train_model, run_inference

# Train model
train_model.train_from_csv('data/dataset.csv')

# Run inference
results = run_inference(keypoints, fps=30.0, sport='long_jump')

Version: 1.0.0
License: MIT
"""

__version__ = '1.0.0'
__author__ = 'Sports ML Pipeline Team'

# Import main functions for convenience
from .train_model import train_from_csv, load_model_artifacts
from .inference import run_inference, compute_features_from_keypoints
from .report_generator import create_report, print_report, save_report_json
from .dataset_schema import create_sample_dataset, load_dataset_from_csv
from .feature_extraction import extract_all_features
from . import config

__all__ = [
    # Training
    'train_from_csv',
    'load_model_artifacts',
    
    # Inference
    'run_inference',
    'compute_features_from_keypoints',
    'extract_all_features',
    
    # Reporting
    'create_report',
    'print_report',
    'save_report_json',
    
    # Data
    'create_sample_dataset',
    'load_dataset_from_csv',
    
    # Config
    'config',
]
