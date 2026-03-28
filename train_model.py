"""
ML Model Training Pipeline.

Trains a RandomForest or XGBoost model to predict technique quality
from biomechanical features. Includes feature scaling, evaluation,
and model persistence.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import json
import os
from typing import Dict, Tuple, Optional
import config
import dataset_schema


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_type: str = 'random_forest'
) -> Tuple[object, StandardScaler, Dict]:
    """
    Train ML model with proper scaling and evaluation.
    
    Args:
        X_train: Training features (n_samples, n_features)
        y_train: Training labels (n_samples,)
        X_test: Test features
        y_test: Test labels
        model_type: 'random_forest' or 'xgboost'
        
    Returns:
        (trained_model, fitted_scaler, evaluation_metrics)
    """
    print(f"\n{'='*60}")
    print(f"Training {model_type.upper()} Model")
    print(f"{'='*60}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Features: {X_train.shape[1]}")
    
    # Step 1: Feature Scaling
    print("\n[1/4] Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Step 2: Model Training
    print(f"[2/4] Training {model_type} model...")
    
    if model_type == 'random_forest':
        model = RandomForestRegressor(**config.MODEL_CONFIG['random_forest'])
    elif model_type == 'xgboost':
        try:
            from xgboost import XGBRegressor
            model = XGBRegressor(**config.MODEL_CONFIG['xgboost'])
        except ImportError:
            print("XGBoost not installed, falling back to RandomForest")
            model = RandomForestRegressor(**config.MODEL_CONFIG['random_forest'])
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model.fit(X_train_scaled, y_train)
    
    # Step 3: Predictions
    print("[3/4] Making predictions...")
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    
    # Step 4: Evaluation
    print("[4/4] Evaluating model...")
    metrics = evaluate_model(y_train, y_train_pred, y_test, y_test_pred)
    
    # Feature importance
    if hasattr(model, 'feature_importances_'):
        feature_importance = dict(zip(config.FEATURE_NAMES, model.feature_importances_))
        metrics['feature_importance'] = feature_importance
        
        print("\n" + "="*60)
        print("FEATURE IMPORTANCE")
        print("="*60)
        for feat, imp in sorted(feature_importance.items(), key=lambda x: x[1], reverse=True):
            print(f"{feat:20s}: {imp:.4f}")
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    
    return model, scaler, metrics


def evaluate_model(
    y_train_true: np.ndarray,
    y_train_pred: np.ndarray,
    y_test_true: np.ndarray,
    y_test_pred: np.ndarray
) -> Dict:
    """
    Evaluate model performance with multiple metrics.
    
    Args:
        y_train_true: True training labels
        y_train_pred: Predicted training labels
        y_test_true: True test labels
        y_test_pred: Predicted test labels
        
    Returns:
        Dictionary with evaluation metrics
    """
    # Training metrics
    train_rmse = np.sqrt(mean_squared_error(y_train_true, y_train_pred))
    train_mae = mean_absolute_error(y_train_true, y_train_pred)
    train_r2 = r2_score(y_train_true, y_train_pred)
    
    # Test metrics
    test_rmse = np.sqrt(mean_squared_error(y_test_true, y_test_pred))
    test_mae = mean_absolute_error(y_test_true, y_test_pred)
    test_r2 = r2_score(y_test_true, y_test_pred)
    
    metrics = {
        'train_rmse': float(train_rmse),
        'train_mae': float(train_mae),
        'train_r2': float(train_r2),
        'test_rmse': float(test_rmse),
        'test_mae': float(test_mae),
        'test_r2': float(test_r2)
    }
    
    print("\n" + "="*60)
    print("MODEL EVALUATION METRICS")
    print("="*60)
    print(f"\nTraining Set:")
    print(f"  RMSE: {train_rmse:.2f}")
    print(f"  MAE:  {train_mae:.2f}")
    print(f"  R²:   {train_r2:.4f}")
    
    print(f"\nTest Set:")
    print(f"  RMSE: {test_rmse:.2f}")
    print(f"  MAE:  {test_mae:.2f}")
    print(f"  R²:   {test_r2:.4f}")
    
    # Check for overfitting
    if train_r2 - test_r2 > 0.2:
        print("\n⚠️  Warning: Possible overfitting detected (R² gap > 0.2)")
    
    return metrics


def save_model_artifacts(
    model: object,
    scaler: StandardScaler,
    metrics: Dict,
    models_dir: Optional[str] = None
):
    """
    Save trained model, scaler, and training report.
    
    Args:
        model: Trained model
        scaler: Fitted scaler
        metrics: Evaluation metrics
        models_dir: Directory to save models (default: config.MODELS_DIR)
    """
    if models_dir is None:
        models_dir = config.MODELS_DIR
    
    os.makedirs(models_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(models_dir, 'technique_model.pkl')
    joblib.dump(model, model_path)
    print(f"\n✓ Model saved to: {model_path}")
    
    # Save scaler
    scaler_path = os.path.join(models_dir, 'feature_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"✓ Scaler saved to: {scaler_path}")
    
    # Save training report
    report_path = os.path.join(models_dir, 'training_report.json')
    with open(report_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"✓ Training report saved to: {report_path}")


def load_model_artifacts(models_dir: Optional[str] = None) -> Tuple[object, StandardScaler, Dict]:
    """
    Load trained model, scaler, and metrics.
    
    Args:
        models_dir: Directory containing models (default: config.MODELS_DIR)
        
    Returns:
        (model, scaler, metrics)
    """
    if models_dir is None:
        models_dir = config.MODELS_DIR
    
    model_path = os.path.join(models_dir, 'technique_model.pkl')
    scaler_path = os.path.join(models_dir, 'feature_scaler.pkl')
    report_path = os.path.join(models_dir, 'training_report.json')
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    with open(report_path, 'r') as f:
        metrics = json.load(f)
    
    print(f"✓ Loaded model from: {model_path}")
    print(f"✓ Loaded scaler from: {scaler_path}")
    
    return model, scaler, metrics


def train_from_csv(
    csv_path: str,
    model_type: str = 'random_forest',
    save_artifacts: bool = True
) -> Tuple[object, StandardScaler, Dict]:
    """
    End-to-end training from CSV dataset.
    
    Args:
        csv_path: Path to CSV dataset
        model_type: 'random_forest' or 'xgboost'
        save_artifacts: Whether to save model, scaler, and report
        
    Returns:
        (trained_model, scaler, metrics)
    """
    print(f"\nLoading dataset from: {csv_path}")
    df = dataset_schema.load_dataset_from_csv(csv_path)
    
    # Extract features and labels
    X = df[config.FEATURE_NAMES].values
    y = df['technique_score'].values
    
    # Validate features
    print("Validating features...")
    for i, features in enumerate(X):
        if not dataset_schema.validate_features(features):
            print(f"Warning: Invalid features at sample {i}: {features}")
    
    # Split dataset
    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = dataset_schema.split_dataset(
        X, y,
        train_ratio=config.TRAIN_TEST_SPLIT,
        random_seed=config.RANDOM_SEED
    )
    
    # Train model
    model, scaler, metrics = train_model(
        X_train, y_train, X_test, y_test,
        model_type=model_type
    )
    
    # Save artifacts
    if save_artifacts:
        save_model_artifacts(model, scaler, metrics)
    
    return model, scaler, metrics


if __name__ == '__main__':
    """
    Example usage: Train on sample dataset
    """
    # Generate sample dataset
    print("Generating sample dataset...")
    sample_df = dataset_schema.create_sample_dataset(n_samples=100, sport='long_jump')
    
    # Save to CSV
    dataset_path = os.path.join(config.DATA_DIR, 'sample_dataset.csv')
    os.makedirs(config.DATA_DIR, exist_ok=True)
    sample_df.to_csv(dataset_path, index=False)
    print(f"Sample dataset saved to: {dataset_path}")
    
    # Train model
    model, scaler, metrics = train_from_csv(dataset_path, model_type='random_forest')
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"Test RMSE: {metrics['test_rmse']:.2f}")
    print(f"Test R²: {metrics['test_r2']:.4f}")
