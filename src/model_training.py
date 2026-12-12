"""
ML model training pipeline for sports performance prediction.
"""
import numpy as np
import pandas as pd
import pickle
import json
from pathlib import Path
from typing import Dict, Tuple, Optional
from datetime import datetime

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from xgboost import XGBRegressor

try:
    from src.logger import get_logger
except ImportError:
    from logger import get_logger

logger = get_logger(__name__)


class SportsPerformanceModel:
    """Train and evaluate ML models for jump performance prediction."""
    
    def __init__(self, sport: str, model_type: str = 'xgboost'):
        """
        Initialize model trainer.
        
        Args:
            sport: 'long_jump' or 'high_jump'
            model_type: 'random_forest' or 'xgboost'
        """
        self.sport = sport
        self.model_type = model_type
        self.model = None
        self.metrics = {}
        
        # Initialize model
        if model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'xgboost':
            self.model = XGBRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                min_child_weight=1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train(self, X: np.ndarray, y: np.ndarray, 
              test_size: float = 0.2, cv_folds: int = 5) -> Dict:
        """
        Train model with train/test split and cross-validation.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target labels (jump distance/height in meters)
            test_size: Proportion of test set
            cv_folds: Number of cross-validation folds
        
        Returns:
            Dictionary with training metrics
        """
        logger.info(f"Training {self.model_type} for {self.sport}")
        logger.info(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        logger.info(f"Train: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples")
        
        # Cross-validation on training set
        logger.info(f"Running {cv_folds}-fold cross-validation...")
        cv_scores = cross_val_score(
            self.model, X_train, y_train, 
            cv=cv_folds, scoring='neg_mean_squared_error'
        )
        cv_rmse = np.sqrt(-cv_scores)
        
        logger.info(f"CV RMSE: {cv_rmse.mean():.4f} ± {cv_rmse.std():.4f}")
        
        # Train on full training set
        logger.info("Training on full training set...")
        self.model.fit(X_train, y_train)
        
        # Evaluate on test set
        y_pred_train = self.model.predict(X_train)
        y_pred_test = self.model.predict(X_test)
        
        # Calculate metrics
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        
        self.metrics = {
            'cv_rmse_mean': float(cv_rmse.mean()),
            'cv_rmse_std': float(cv_rmse.std()),
            'train_rmse': float(train_rmse),
            'test_rmse': float(test_rmse),
            'train_r2': float(train_r2),
            'test_r2': float(test_r2),
            'test_mae': float(test_mae),
            'training_samples': int(X_train.shape[0]),
            'test_samples': int(X_test.shape[0]),
            'trained_at': datetime.now().isoformat()
        }
        
        # Log results
        logger.info("\n" + "="*50)
        logger.info(f"TRAINING RESULTS - {self.sport.upper()} - {self.model_type.upper()}")
        logger.info("="*50)
        logger.info(f"Train RMSE: {train_rmse:.4f}")
        logger.info(f"Test RMSE:  {test_rmse:.4f}")
        logger.info(f"Train R²:   {train_r2:.4f}")
        logger.info(f"Test R²:    {test_r2:.4f}")
        logger.info(f"Test MAE:   {test_mae:.4f}")
        logger.info("="*50 + "\n")
        
        return self.metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions with trained model.
        
        Args:
            X: Feature matrix
        
        Returns:
            Predicted jump distances/heights
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        return self.model.predict(X)
    
    def save_model(self, output_path: str):
        """
        Save trained model to pickle file.
        
        Args:
            output_path: Path to save model (.pkl)
        """
        if self.model is None:
            raise ValueError("No model to save. Train first.")
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'sport': self.sport,
            'model_type': self.model_type,
            'metrics': self.metrics
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"[OK] Model saved to {output_path}")
    
    @staticmethod
    def load_model(model_path: str) -> 'SportsPerformanceModel':
        """
        Load trained model from pickle file.
        
        Args:
            model_path: Path to model file
        
        Returns:
            SportsPerformanceModel instance
        """
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        instance = SportsPerformanceModel(
            sport=model_data['sport'],
            model_type=model_data['model_type']
        )
        instance.model = model_data['model']
        instance.metrics = model_data.get('metrics', {})
        
        logger.info(f"[OK] Loaded {model_data['model_type']} model for {model_data['sport']}")
        return instance
    
    def get_feature_importance(self, feature_names: Optional[list] = None) -> pd.DataFrame:
        """
        Get feature importance scores.
        
        Args:
            feature_names: Optional list of feature names
        
        Returns:
            DataFrame with feature importance
        """
        if self.model is None:
            raise ValueError("Model not trained")
        
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        else:
            logger.warning("Model doesn't support feature importance")
            return pd.DataFrame()
        
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(importances))]
        
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        return df


def create_synthetic_dataset(sport: str, n_samples: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create synthetic training dataset for demonstration.
    
    Args:
        sport: 'long_jump' or 'high_jump'
        n_samples: Number of samples to generate
    
    Returns:
        (X, y) tuple of features and labels
    """
    np.random.seed(42)
    
    if sport == 'long_jump':
        # Features: takeoff_angle, horizontal_velocity, flight_time, 
        #           knee_power, com_max_height, landing_stability
        
        takeoff_angle = np.random.normal(20, 3, n_samples)  # 20° ± 3°
        horizontal_velocity = np.random.normal(9.5, 1.2, n_samples)  # m/s
        flight_time = np.random.normal(0.85, 0.15, n_samples)  # seconds
        knee_power = np.random.beta(5, 2, n_samples)  # 0-1
        com_height = np.random.normal(0.75, 0.1, n_samples)  # normalized
        landing_stability = np.random.beta(2, 5, n_samples)  # lower is better
        
        X = np.column_stack([
            takeoff_angle, horizontal_velocity, flight_time,
            knee_power, com_height, landing_stability
        ])
        
        # Simulate jump distance (meters)
        # Distance = f(velocity, flight_time, angle, power)
        y = (
            0.3 * horizontal_velocity +
            2.0 * flight_time +
            0.05 * takeoff_angle +
            1.5 * knee_power +
            1.0 * com_height -
            0.8 * landing_stability +
            np.random.normal(0, 0.3, n_samples)  # Noise
        )
        y = np.clip(y, 4.0, 8.5)  # Realistic range
        
    elif sport == 'high_jump':
        # Features: takeoff_angle, vertical_velocity, com_peak_height,
        #           arch_angle, arm_swing_speed, curve_efficiency
        
        takeoff_angle = np.random.normal(65, 5, n_samples)  # degrees
        vertical_velocity = np.random.normal(3.5, 0.5, n_samples)  # m/s
        com_peak = np.random.normal(0.85, 0.08, n_samples)  # normalized
        arch_angle = np.random.normal(145, 10, n_samples)  # degrees
        arm_swing = np.random.normal(2.5, 0.6, n_samples)  # m/s
        curve_efficiency = np.random.beta(6, 3, n_samples)  # 0-1
        
        X = np.column_stack([
            takeoff_angle, vertical_velocity, com_peak,
            arch_angle, arm_swing, curve_efficiency
        ])
        
        # Simulate jump height (meters)
        y = (
            0.01 * takeoff_angle +
            0.4 * vertical_velocity +
            1.2 * com_peak +
            0.005 * arch_angle +
            0.15 * arm_swing +
            0.3 * curve_efficiency +
            np.random.normal(0, 0.1, n_samples)  # Noise
        )
        y = np.clip(y, 1.5, 2.4)  # Realistic range
    
    else:
        raise ValueError(f"Unknown sport: {sport}")
    
    return X, y


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train sports performance models")
    parser.add_argument("--sport", required=True, choices=['long_jump', 'high_jump'])
    parser.add_argument("--model", default='xgboost', choices=['random_forest', 'xgboost'])
    parser.add_argument("--data", default=None, help="Path to training data CSV")
    parser.add_argument("--synthetic", action='store_true', help="Use synthetic data")
    parser.add_argument("--n-samples", type=int, default=200, help="Synthetic samples")
    parser.add_argument("--output", default=None, help="Output model path")
    
    args = parser.parse_args()
    
    # Load or generate data
    if args.synthetic or args.data is None:
        logger.info(f"Generating {args.n_samples} synthetic samples...")
        X, y = create_synthetic_dataset(args.sport, args.n_samples)
    else:
        logger.info(f"Loading data from {args.data}")
        df = pd.read_csv(args.data)
        y = df['distance' if args.sport == 'long_jump' else 'height'].values
        X = df.drop(columns=['distance', 'height'], errors='ignore').values
    
    # Train model
    trainer = SportsPerformanceModel(args.sport, args.model)
    metrics = trainer.train(X, y)
    
    # Save model
    if args.output is None:
        args.output = f"models/{args.sport}_{args.model}.pkl"
    
    trainer.save_model(args.output)
    
    # Save metrics
    metrics_path = args.output.replace('.pkl', '_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n[OK] Model trained and saved to {args.output}")
    print(f"[OK] Metrics saved to {metrics_path}")
    
    # Feature importance
    feature_names = {
        'long_jump': ['Takeoff Angle', 'Horizontal Velocity', 'Flight Time',
                      'Knee Power', 'COM Height', 'Landing Stability'],
        'high_jump': ['Takeoff Angle', 'Vertical Velocity', 'COM Peak',
                      'Arch Angle', 'Arm Swing', 'Curve Efficiency']
    }
    
    importance_df = trainer.get_feature_importance(feature_names[args.sport])
    print(f"\n[OK] Feature Importance:")
    print(importance_df.to_string(index=False))
