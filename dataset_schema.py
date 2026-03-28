"""
Dataset Schema and Validation for Sports ML Pipeline.

Defines the structure for training data and provides utilities
for data validation and format conversion.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Union, Optional
import config


def create_feature_vector(
    approach_speed: float,
    takeoff_angle: float,
    jump_height: float,
    air_time: float,
    knee_angle: float,
    torso_angle: float,
    symmetry_score: float
) -> np.ndarray:
    """
    Create a feature vector from individual biomechanical metrics.
    
    Args:
        All 7 biomechanical features
        
    Returns:
        Numpy array in correct order
    """
    return np.array([
        approach_speed,
        takeoff_angle,
        jump_height,
        air_time,
        knee_angle,
        torso_angle,
        symmetry_score
    ])


def validate_features(features: Union[Dict, np.ndarray]) -> bool:
    """
    Validate that feature values are in reasonable ranges.
    
    Args:
        features: Feature dictionary or array
        
    Returns:
        True if valid, False otherwise
    """
    if isinstance(features, dict):
        feature_array = np.array([features[name] for name in config.FEATURE_NAMES])
    else:
        feature_array = features
    
    # Check for NaN or inf
    if not np.all(np.isfinite(feature_array)):
        return False
    
    # Check basic ranges
    checks = [
        feature_array[0] >= 0,  # approach_speed >= 0
        0 <= feature_array[1] <= 90,  # takeoff_angle in [0, 90]
        feature_array[2] >= 0,  # jump_height >= 0
        feature_array[3] >= 0,  # air_time >= 0
        0 <= feature_array[4] <= 180,  # knee_angle in [0, 180]
        0 <= feature_array[5] <= 90,  # torso_angle in [0, 90]
        0 <= feature_array[6] <= 1  # symmetry_score in [0, 1]
    ]
    
    return all(checks)


def create_training_sample(
    features: Dict[str, float],
    label: Union[float, str],
    athlete_id: Optional[str] = None,
    sport: str = 'long_jump'
) -> Dict:
    """
    Create a complete training sample dictionary.
    
    Args:
        features: Feature dictionary
        label: Technique score (0-100) or grade ('Poor', 'Average', 'Good')
        athlete_id: Optional athlete identifier
        sport: 'long_jump' or 'high_jump'
        
    Returns:
        Complete sample dictionary
    """
    sample = {
        'athlete_id': athlete_id or 'unknown',
        'sport': sport,
        **features,
        'technique_score': label if isinstance(label, (int, float)) else score_from_grade(label)
    }
    
    return sample


def score_from_grade(grade: str) -> float:
    """
    Convert categorical grade to numerical score.
    
    Args:
        grade: 'Poor', 'Average', or 'Good'
        
    Returns:
        Numerical score (0-100)
    """
    grade_map = {
        'Poor': 40.0,
        'Average': 70.0,
        'Good': 90.0
    }
    
    return grade_map.get(grade, 50.0)


def grade_from_score(score: float) -> str:
    """
    Convert numerical score to categorical grade.
    
    Args:
        score: Technique score (0-100)
        
    Returns:
        Grade: 'Poor', 'Average', or 'Good'
    """
    if score < 60:
        return 'Poor'
    elif score < 80:
        return 'Average'
    else:
        return 'Good'


def load_dataset_from_csv(filepath: str) -> pd.DataFrame:
    """
    Load dataset from CSV file.
    
    Expected columns:
    - athlete_id
    - sport
    - approach_speed
    - takeoff_angle
    - jump_height
    - air_time
    - knee_angle
    - torso_angle
    - symmetry_score
    - technique_score (label)
    
    Args:
        filepath: Path to CSV file
        
    Returns:
        Pandas DataFrame
    """
    df = pd.read_csv(filepath)
    
    # Validate required columns
    required_cols = ['sport'] + config.FEATURE_NAMES + ['technique_score']
    missing = set(required_cols) - set(df.columns)
    
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    return df


def save_dataset_to_csv(samples: List[Dict], filepath: str):
    """
    Save dataset to CSV file.
    
    Args:
        samples: List of sample dictionaries
        filepath: Output CSV path
    """
    df = pd.DataFrame(samples)
    df.to_csv(filepath, index=False)
    print(f"Saved {len(samples)} samples to {filepath}")


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.8,
    random_seed: int = 42
) -> tuple:
    """
    Split dataset into training and test sets.
    
    Args:
        X: Feature array (n_samples, n_features)
        y: Label array (n_samples,)
        train_ratio: Fraction for training (default 0.8)
        random_seed: Random seed for reproducibility
        
    Returns:
        (X_train, X_test, y_train, y_test)
    """
    np.random.seed(random_seed)
    
    n_samples = X.shape[0]
    indices = np.random.permutation(n_samples)
    
    split_idx = int(n_samples * train_ratio)
    
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]
    
    X_train = X[train_idx]
    X_test = X[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]
    
    return X_train, X_test, y_train, y_test


def generate_synthetic_sample(sport: str = 'long_jump') -> Dict[str, float]:
    """
    Generate a synthetic training sample for testing.
    
    Uses random values within realistic ranges.
    
    Args:
        sport: 'long_jump' or 'high_jump'
        
    Returns:
        Feature dictionary with technique_score
    """
    optimal_ranges = config.LONG_JUMP_OPTIMAL if sport == 'long_jump' else config.HIGH_JUMP_OPTIMAL
    
    # Generate features within optimal ranges with some noise
    features = {}
    for feature_name in config.FEATURE_NAMES:
        low, high = optimal_ranges[feature_name]
        
        # Add randomness: 70% within optimal, 30% outside
        if np.random.random() < 0.7:
            # Within optimal range
            value = np.random.uniform(low, high)
        else:
            # Outside optimal range
            noise_factor = np.random.uniform(0.5, 1.5)
            value = np.random.uniform(low, high) * noise_factor
            
            # Clip to valid ranges
            if feature_name == 'symmetry_score':
                value = np.clip(value, 0, 1)
            elif feature_name in ['takeoff_angle', 'knee_angle']:
                value = np.clip(value, 0, 180)
            elif feature_name == 'torso_angle':
                value = np.clip(value, 0, 90)
            else:
                value = max(0, value)
        
        features[feature_name] = value
    
    # Calculate technique score based on how close to optimal
    score = calculate_technique_score(features, sport)
    features['technique_score'] = score
    features['sport'] = sport
    
    return features


def calculate_technique_score(features: Dict[str, float], sport: str = 'long_jump') -> float:
    """
    Calculate technique score based on deviation from optimal ranges.
    
    This is a rule-based scoring for synthetic data generation.
    
    Args:
        features: Feature dictionary
        sport: 'long_jump' or 'high_jump'
        
    Returns:
        Technique score (0-100)
    """
    optimal_ranges = config.LONG_JUMP_OPTIMAL if sport == 'long_jump' else config.HIGH_JUMP_OPTIMAL
    
    scores = []
    
    for feature_name in config.FEATURE_NAMES:
        value = features[feature_name]
        low, high = optimal_ranges[feature_name]
        
        # Calculate how well this feature matches optimal range
        if low <= value <= high:
            feature_score = 100  # Perfect
        else:
            # Penalize based on distance from optimal
            if value < low:
                deviation = (low - value) / low
            else:
                deviation = (value - high) / high
            
            feature_score = max(0, 100 - (deviation * 100))
        
        scores.append(feature_score)
    
    # Average score with slight randomness
    avg_score = np.mean(scores)
    noise = np.random.uniform(-5, 5)
    
    final_score = np.clip(avg_score + noise, 0, 100)
    
    return final_score


def create_sample_dataset(n_samples: int = 100, sport: str = 'long_jump') -> pd.DataFrame:
    """
    Create a sample synthetic dataset for testing.
    
    Args:
        n_samples: Number of samples to generate
        sport: 'long_jump' or 'high_jump'
        
    Returns:
        DataFrame with synthetic data
    """
    samples = []
    
    for i in range(n_samples):
        sample = generate_synthetic_sample(sport)
        sample['athlete_id'] = f"ATH_{i:04d}"
        samples.append(sample)
    
    df = pd.DataFrame(samples)
    
    # Reorder columns
    cols = ['athlete_id', 'sport'] + config.FEATURE_NAMES + ['technique_score']
    df = df[cols]
    
    return df
