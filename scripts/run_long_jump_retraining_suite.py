"""
Step 5, 6, 8: Long-Jump Distance Retraining & 6-Algorithm Comparison Suite.

Compares:
  - LinearRegression
  - Ridge
  - RandomForestRegressor (RandomizedSearchCV)
  - ExtraTreesRegressor (RandomizedSearchCV)
  - GradientBoostingRegressor (RandomizedSearchCV)
  - XGBRegressor (RandomizedSearchCV)
(Note: CatBoost not installed in current Python environment.)

Uses 70% Train (n=174) / 15% Val (n=38, model selection) / 15% Untouched Test (n=38).
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

import sys
ROOT = Path(r"C:\code\sports-biomechanics-ai")
sys.path.insert(0, str(ROOT))
from train_models import engineer_features, LONG_JUMP_FEATURES

SEED = 42
RES_DIR = ROOT / "deliverables" / "results"


def metrics_dict(y_true, y_pred):
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def main():
    df = pd.read_csv(ROOT / "data" / "long_jump_training_data.csv")
    df_eng = engineer_features(df[LONG_JUMP_FEATURES], LONG_JUMP_FEATURES, "long_jump")
    X = df_eng.values
    y = df["distance"].values

    X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.15, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=0.15 / 0.85, random_state=SEED)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_va_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_test)
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    models = {}
    models["LinearRegression"] = LinearRegression().fit(X_tr_s, y_train)
    models["Ridge"] = RandomizedSearchCV(
        Ridge(), {"alpha": [0.01, 0.1, 1.0, 5.0, 10.0, 25.0]},
        n_iter=6, cv=cv, scoring="r2", random_state=SEED
    ).fit(X_tr_s, y_train).best_estimator_

    models["RandomForest"] = RandomizedSearchCV(
        RandomForestRegressor(random_state=SEED, n_jobs=-1),
        {"n_estimators": [150, 250, 400], "max_depth": [6, 8, 12, None],
         "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", 0.7, 1.0]},
        n_iter=15, cv=cv, scoring="r2", random_state=SEED, n_jobs=-1
    ).fit(X_tr_s, y_train).best_estimator_

    models["ExtraTrees"] = RandomizedSearchCV(
        ExtraTreesRegressor(random_state=SEED, n_jobs=-1),
        {"n_estimators": [150, 250, 400], "max_depth": [6, 8, 12, None],
         "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", 0.7, 1.0]},
        n_iter=15, cv=cv, scoring="r2", random_state=SEED, n_jobs=-1
    ).fit(X_tr_s, y_train).best_estimator_

    models["GradientBoosting"] = RandomizedSearchCV(
        GradientBoostingRegressor(random_state=SEED),
        {"n_estimators": [150, 250, 350], "max_depth": [2, 3, 4],
         "learning_rate": [0.02, 0.05, 0.08], "subsample": [0.75, 0.85, 1.0],
         "min_samples_leaf": [2, 4, 6]},
        n_iter=15, cv=cv, scoring="r2", random_state=SEED, n_jobs=-1
    ).fit(X_tr_s, y_train).best_estimator_

    models["XGBoost"] = RandomizedSearchCV(
        XGBRegressor(random_state=SEED, verbosity=0),
        {"n_estimators": [200, 350, 500], "max_depth": [3, 4, 5],
         "learning_rate": [0.02, 0.05, 0.08], "subsample": [0.75, 0.85, 1.0],
         "colsample_bytree": [0.7, 0.85, 1.0], "reg_alpha": [0.0, 0.1, 0.5], "reg_lambda": [0.5, 1.0, 2.0]},
        n_iter=20, cv=cv, scoring="r2", random_state=SEED, n_jobs=-1
    ).fit(X_tr_s, y_train).best_estimator_

    rows = []
    for name, mdl in models.items():
        vm = metrics_dict(y_val, mdl.predict(X_va_s))
        tm = metrics_dict(y_test, mdl.predict(X_te_s))
        rows.append({
            "algorithm": name,
            "val_MAE": vm["MAE"], "val_RMSE": vm["RMSE"], "val_R2": vm["R2"],
            "test_MAE": tm["MAE"], "test_RMSE": tm["RMSE"], "test_R2": tm["R2"],
        })

    df_out = pd.DataFrame(rows).sort_values("val_R2", ascending=False)
    df_out.to_csv(RES_DIR / "long_jump_6algo_comparison.csv", index=False)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()

