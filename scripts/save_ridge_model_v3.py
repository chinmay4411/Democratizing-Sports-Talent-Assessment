"""
Save tuned Ridge Regression as Long Jump model v3 (models/long_jump_ridge_v3.pkl).

Reuses train_models.engineer_features and the exact 70/15/15 train/val/test split
(174/38/38, random_state=42) used in optimize_and_benchmark.py and
run_long_jump_retraining_suite.py so metrics are strictly comparable.
Hyperparameter tuning (alpha) uses 5-fold CV on the training split only;
validation split is preserved strictly for unbiased model selection against
Optimized_StackingEnsemble; held-out test split is untouched during selection.

Outputs:
  models/long_jump_ridge_v3.pkl
  models/long_jump_ridge_v3_scaler.pkl
  models/long_jump_ridge_v3_metrics.json
"""

import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(r"C:\code\sports-biomechanics-ai")
sys.path.insert(0, str(PROJECT_ROOT))

from train_models import LONG_JUMP_FEATURES, engineer_features

DATA_CSV = PROJECT_ROOT / "data" / "long_jump_training_data.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)
RANDOM_SEED = 42


def main():
    print("[1/5] Loading data and engineering 16 physics features...")
    df = pd.read_csv(DATA_CSV)
    df_eng = engineer_features(df[LONG_JUMP_FEATURES], LONG_JUMP_FEATURES, "long_jump")
    feat_cols = list(df_eng.columns)
    X = df_eng.values
    y = df["distance"].values

    # Exact 70/15/15 split matching optimize_and_benchmark.py and run_long_jump_retraining_suite.py
    X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.15, random_state=RANDOM_SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.15 / 0.85, random_state=RANDOM_SEED
    )
    print(f"      Split: train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

    print("[2/5] Fitting StandardScaler strictly on train split...")
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_va_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_test)

    print("[3/5] Tuning Ridge alpha via 5-fold CV on train split only...")
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    alphas = [0.01, 0.1, 1.0, 5.0, 10.0, 25.0]
    gs = GridSearchCV(Ridge(), {"alpha": alphas}, cv=cv, scoring="r2")
    gs.fit(X_tr_s, y_train)
    best_alpha = float(gs.best_params_["alpha"])
    model = gs.best_estimator_
    print(f"      best_alpha={best_alpha}  5-fold CV R2={gs.best_score_:.4f}")

    print("[4/5] Evaluating on validation and untouched test sets...")
    val_pred = model.predict(X_va_s)
    test_pred = model.predict(X_te_s)

    t0 = time.perf_counter()
    for _ in range(200):
        _ = model.predict(X_te_s[:1])
    latency_ms = (time.perf_counter() - t0) / 200.0 * 1000.0

    val_mae = float(mean_absolute_error(y_val, val_pred))
    val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))
    val_r2 = float(r2_score(y_val, val_pred))

    test_mae = float(mean_absolute_error(y_test, test_pred))
    test_rmse = float(np.sqrt(mean_squared_error(y_test, test_pred)))
    test_r2 = float(r2_score(y_test, test_pred))

    print(f"      VAL  -> MAE={val_mae:.4f}m  RMSE={val_rmse:.4f}m  R2={val_r2:.4f}")
    print(f"      TEST -> MAE={test_mae:.4f}m  RMSE={test_rmse:.4f}m  R2={test_r2:.4f}  ({latency_ms:.3f} ms/sample)")

    print("[5/5] Saving Ridge v3 artifacts...")
    model_path = MODELS_DIR / "long_jump_ridge_v3.pkl"
    scaler_path = MODELS_DIR / "long_jump_ridge_v3_scaler.pkl"
    metrics_path = MODELS_DIR / "long_jump_ridge_v3_metrics.json"

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    opt_metrics_file = MODELS_DIR / "long_jump_optimized_metrics.json"
    opt_val_r2 = None
    if opt_metrics_file.exists():
        opt_val_r2 = json.loads(opt_metrics_file.read_text(encoding="utf-8")).get("val_R2")

    metrics = {
        "sport": "long_jump",
        "selected_model": "Ridge_v3",
        "model_name": "Ridge_v3",
        "selected_by": "validation_R2_5fold_CV_tuned",
        "alpha": best_alpha,
        "cv_r2_mean": round(float(gs.best_score_), 4),
        "n_features": len(feat_cols),
        "feature_columns": feat_cols,
        "raw_feature_columns": LONG_JUMP_FEATURES,
        "scaler": "StandardScaler",
        "split": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "val_MAE": round(val_mae, 4),
        "val_RMSE": round(val_rmse, 4),
        "val_R2": round(val_r2, 4),
        "test_metrics": {
            "sport": "long_jump",
            "model": "Ridge_v3",
            "scaler": "StandardScaler",
            "n_features": len(feat_cols),
            "val_MAE": round(val_mae, 4),
            "val_RMSE": round(val_rmse, 4),
            "val_R2": round(val_r2, 4),
            "test_MAE": round(test_mae, 4),
            "test_RMSE": round(test_rmse, 4),
            "test_R2": round(test_r2, 4),
            "inference_ms_per_sample": round(latency_ms, 3),
        },
        "comparison_vs_optimized_stacking": {
            "ridge_v3_val_R2": round(val_r2, 4),
            "stacking_v2_val_R2": opt_val_r2,
            "winner_by_val_R2": (
                "Ridge_v3" if (opt_val_r2 is None or val_r2 > opt_val_r2) else "Optimized_StackingEnsemble"
            ),
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"      Saved -> {model_path.name}, {scaler_path.name}, {metrics_path.name}")


if __name__ == "__main__":
    main()
