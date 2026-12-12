"""
High-accuracy model training for Long Jump and High Jump prediction.

Uses stacked ensemble (XGBoost + GradientBoosting + Ridge) with
feature engineering and hyperparameter tuning on real CSV data.

Usage:
    python train_models.py
    python train_models.py --sport long_jump
    python train_models.py --sport high_jump
"""
import pandas as pd
import numpy as np
import json
import pickle
import argparse
import warnings
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import (
    KFold, cross_val_score, GridSearchCV, train_test_split
)
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import (
    GradientBoostingRegressor, RandomForestRegressor,
    StackingRegressor, VotingRegressor
)
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score
)

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("[WARN] xgboost not installed, using GradientBoosting only")

try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

# ---------- paths ----------
DATA_DIR = Path("data")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

LONG_JUMP_CSV = DATA_DIR / "long_jump_training_data.csv"
HIGH_JUMP_CSV = DATA_DIR / "high_jump_training_data.csv"

LONG_JUMP_FEATURES = [
    "takeoff_angle", "horizontal_velocity", "flight_time",
    "knee_power_index", "com_max_height", "landing_stability",
]
HIGH_JUMP_FEATURES = [
    "takeoff_angle", "vertical_velocity", "com_peak_height",
    "arch_angle", "arm_swing_speed", "curve_efficiency",
]


# =====================================================================
# Feature Engineering
# =====================================================================
def engineer_features(df: pd.DataFrame, feature_cols: list, sport: str) -> pd.DataFrame:
    """
    Create interaction and polynomial features for higher accuracy.
    """
    df = df.copy()

    if sport == "long_jump":
        # Physics-informed interactions
        df["vel_x_time"] = df["horizontal_velocity"] * df["flight_time"]
        df["vel_x_angle"] = df["horizontal_velocity"] * np.sin(np.radians(df["takeoff_angle"]))
        df["power_x_height"] = df["knee_power_index"] * df["com_max_height"]
        df["vel_squared"] = df["horizontal_velocity"] ** 2
        df["flight_squared"] = df["flight_time"] ** 2
        df["angle_sin"] = np.sin(np.radians(df["takeoff_angle"]))
        df["angle_cos"] = np.cos(np.radians(df["takeoff_angle"]))
        df["stability_inv"] = 1.0 / (df["landing_stability"] + 0.01)
        df["vel_power"] = df["horizontal_velocity"] * df["knee_power_index"]
        df["momentum_proxy"] = df["horizontal_velocity"] * df["flight_time"] * df["knee_power_index"]
    else:
        df["vert_x_height"] = df["vertical_velocity"] * df["com_peak_height"]
        df["vert_x_angle"] = df["vertical_velocity"] * np.sin(np.radians(df["takeoff_angle"]))
        df["arm_x_curve"] = df["arm_swing_speed"] * df["curve_efficiency"]
        df["vert_squared"] = df["vertical_velocity"] ** 2
        df["height_squared"] = df["com_peak_height"] ** 2
        df["angle_sin"] = np.sin(np.radians(df["takeoff_angle"]))
        df["angle_cos"] = np.cos(np.radians(df["takeoff_angle"]))
        df["arch_norm"] = df["arch_angle"] / 180.0
        df["vert_arm"] = df["vertical_velocity"] * df["arm_swing_speed"]
        df["energy_proxy"] = df["vertical_velocity"] * df["com_peak_height"] * df["curve_efficiency"]

    return df


# =====================================================================
# Model Building
# =====================================================================
def build_stacking_model():
    """Build a stacking ensemble of diverse regressors."""
    estimators = []

    # Base learner 1: XGBoost (or GradientBoosting fallback)
    if HAS_XGBOOST:
        xgb = XGBRegressor(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbosity=0,
        )
        estimators.append(("xgb", xgb))
    else:
        gb1 = GradientBoostingRegressor(
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.8, random_state=42,
        )
        estimators.append(("gb1", gb1))

    # Base learner 2: GradientBoosting (different hyperparams)
    gb2 = GradientBoostingRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.08,
        subsample=0.85, min_samples_leaf=5, random_state=123,
    )
    estimators.append(("gb2", gb2))

    # Base learner 3: LightGBM or RandomForest
    if HAS_LIGHTGBM:
        lgb = LGBMRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.06,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbose=-1,
        )
        estimators.append(("lgb", lgb))
    else:
        rf = RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=3,
            random_state=42,
        )
        estimators.append(("rf", rf))

    # Base learner 4: Random Forest (diversity)
    rf2 = RandomForestRegressor(
        n_estimators=200, max_depth=10, min_samples_leaf=2,
        random_state=99,
    )
    estimators.append(("rf2", rf2))

    # Meta-learner: Ridge regression
    model = StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=1.0),
        cv=5,
        n_jobs=-1,
        passthrough=True,
    )
    return model


def tune_xgboost(X_train, y_train):
    """Hyperparameter tuning via GridSearchCV."""
    if not HAS_XGBOOST:
        return None

    param_grid = {
        "n_estimators": [300, 500, 800],
        "max_depth": [4, 5, 6, 7],
        "learning_rate": [0.03, 0.05, 0.08],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 0.9],
    }

    xgb = XGBRegressor(
        reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, verbosity=0,
    )

    grid = GridSearchCV(
        xgb, param_grid,
        cv=5, scoring="r2",
        n_jobs=-1, verbose=0,
        refit=True,
    )
    grid.fit(X_train, y_train)
    print(f"    Best XGB params: {grid.best_params_}")
    print(f"    Best XGB CV R2:  {grid.best_score_:.4f}")
    return grid.best_estimator_


# =====================================================================
# Training
# =====================================================================
def train_sport(sport: str):
    """Train high-accuracy model for a single sport."""
    print("\n" + "=" * 65)
    print(f"  TRAINING: {sport.upper().replace('_', ' ')}")
    print("=" * 65)

    # --- Load data ---
    csv_path = LONG_JUMP_CSV if sport == "long_jump" else HIGH_JUMP_CSV
    feature_cols = LONG_JUMP_FEATURES if sport == "long_jump" else HIGH_JUMP_FEATURES
    target_col = "distance" if sport == "long_jump" else "height"

    if not csv_path.exists():
        print(f"  [ERROR] CSV not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} samples from {csv_path.name}")
    print(f"  Target: {target_col} | Features: {len(feature_cols)} raw")

    # --- Feature engineering ---
    print("\n  [FEATURES] Engineering interaction features...")
    df_eng = engineer_features(df, feature_cols, sport)
    all_feature_cols = [c for c in df_eng.columns
                        if c not in [target_col, "athlete_category"]]

    X = df_eng[all_feature_cols].values
    y = df_eng[target_col].values
    print(f"  Total features after engineering: {X.shape[1]}")

    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    # --- Scale ---
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # ---- Strategy 1: Tuned XGBoost ----
    print("\n  [MODEL 1] Tuning XGBoost...")
    best_xgb = tune_xgboost(X_train_s, y_train)

    # ---- Strategy 2: Stacking Ensemble ----
    print("\n  [MODEL 2] Training Stacking Ensemble...")
    stacker = build_stacking_model()
    stacker.fit(X_train_s, y_train)

    # ---- Strategy 3: Voting Ensemble (simple average) ----
    print("\n  [MODEL 3] Training Voting Ensemble...")
    vote_estimators = []
    if HAS_XGBOOST:
        vote_estimators.append(("xgb", XGBRegressor(
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0,
        )))
    vote_estimators.append(("gb", GradientBoostingRegressor(
        n_estimators=400, max_depth=5, learning_rate=0.05,
        subsample=0.85, random_state=42,
    )))
    vote_estimators.append(("rf", RandomForestRegressor(
        n_estimators=300, max_depth=10, random_state=42,
    )))
    voter = VotingRegressor(estimators=vote_estimators, n_jobs=-1)
    voter.fit(X_train_s, y_train)

    # ---- Evaluate all ----
    print("\n  " + "-" * 55)
    print("  MODEL COMPARISON (Test Set)")
    print("  " + "-" * 55)

    results = {}
    candidates = {"Stacking": stacker, "Voting": voter}
    if best_xgb is not None:
        candidates["XGBoost_Tuned"] = best_xgb

    best_name, best_model, best_r2 = None, None, -999
    for name, model in candidates.items():
        preds = model.predict(X_test_s)
        r2 = r2_score(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        results[name] = {"r2": r2, "rmse": rmse, "mae": mae}
        marker = ""
        if r2 > best_r2:
            best_r2, best_name, best_model = r2, name, model
            marker = " <-- BEST"
        print(f"    {name:18s}  R2={r2:.4f}  RMSE={rmse:.4f}  MAE={mae:.4f}{marker}")

    # --- Cross-validate the best model ---
    print(f"\n  [CV] 5-Fold Cross-Validation on best model ({best_name})...")
    cv_scores = cross_val_score(
        best_model, scaler.transform(X), y,
        cv=KFold(5, shuffle=True, random_state=42),
        scoring="r2",
    )
    print(f"    CV R2: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print(f"    Folds: {[f'{s:.4f}' for s in cv_scores]}")

    cv_rmse = cross_val_score(
        best_model, scaler.transform(X), y,
        cv=KFold(5, shuffle=True, random_state=42),
        scoring="neg_root_mean_squared_error",
    )
    print(f"    CV RMSE: {-cv_rmse.mean():.4f} (+/- {cv_rmse.std():.4f})")

    # --- Final train on all data ---
    print(f"\n  [FINAL] Retraining {best_name} on ALL data...")
    X_all_s = scaler.fit_transform(X)
    best_model.fit(X_all_s, y)

    # --- Save ---
    model_path = MODELS_DIR / f"{sport}_ensemble.pkl"
    scaler_path = MODELS_DIR / f"{sport}_scaler.pkl"
    meta_path = MODELS_DIR / f"{sport}_ensemble_metrics.json"

    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    # Also save feature column names for inference
    feature_meta = {
        "sport": sport,
        "model_type": best_name,
        "feature_columns": all_feature_cols,
        "raw_feature_columns": feature_cols,
        "target": target_col,
        "test_r2": round(best_r2, 6),
        "test_rmse": round(results[best_name]["rmse"], 6),
        "test_mae": round(results[best_name]["mae"], 6),
        "cv_r2_mean": round(float(cv_scores.mean()), 6),
        "cv_r2_std": round(float(cv_scores.std()), 6),
        "cv_rmse_mean": round(float(-cv_rmse.mean()), 6),
        "training_samples": len(df),
        "total_features": X.shape[1],
        "timestamp": datetime.now().isoformat(),
    }
    with open(meta_path, "w") as f:
        json.dump(feature_meta, f, indent=2)

    print(f"\n  [SAVED]")
    print(f"    Model:   {model_path}")
    print(f"    Scaler:  {scaler_path}")
    print(f"    Metrics: {meta_path}")

    print("\n  " + "=" * 55)
    print(f"  FINAL RESULTS - {sport.upper().replace('_', ' ')}")
    print("  " + "=" * 55)
    print(f"    Best Model:  {best_name}")
    print(f"    Test R2:     {best_r2:.4f}")
    print(f"    CV R2:       {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    print(f"    Test RMSE:   {results[best_name]['rmse']:.4f}")
    print(f"    Test MAE:    {results[best_name]['mae']:.4f}")
    print("  " + "=" * 55)

    return feature_meta


# =====================================================================
# Main
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Train high-accuracy athlete performance models"
    )
    parser.add_argument(
        "--sport", choices=["long_jump", "high_jump", "both"],
        default="both", help="Which sport to train (default: both)"
    )
    args = parser.parse_args()

    print("\n" + "#" * 65)
    print("  ATHLETE PERFORMANCE - HIGH-ACCURACY MODEL TRAINING")
    print("#" * 65)

    sports = ["long_jump", "high_jump"] if args.sport == "both" else [args.sport]

    all_results = {}
    for sport in sports:
        result = train_sport(sport)
        if result:
            all_results[sport] = result

    # Summary
    print("\n" + "#" * 65)
    print("  TRAINING COMPLETE - SUMMARY")
    print("#" * 65)
    for sport, res in all_results.items():
        label = sport.upper().replace("_", " ")
        print(f"\n  {label}:")
        print(f"    Model:  {res['model_type']}")
        print(f"    R2:     {res['test_r2']:.4f} (test) | {res['cv_r2_mean']:.4f} (CV)")
        print(f"    RMSE:   {res['test_rmse']:.4f}")

    print("\n  Run inference:")
    print("    python run_camera.py --sport long_jump")
    print("    python run_video.py --video path/to/video.mp4 --sport long_jump")
    print()


if __name__ == "__main__":
    main()
