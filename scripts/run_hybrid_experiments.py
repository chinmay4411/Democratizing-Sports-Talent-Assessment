"""
Reproducible Hybrid Training & Evaluation Pipeline (Synthetic-Only, Real-Only, Hybrid).

Compares DecisionTreeRegressor, RandomForestRegressor, XGBRegressor, and StackingRegressor
using subject-wise splitting (GroupShuffleSplit by athlete_id when real-world data is present)
or reproducible stratified/K-Fold splitting on the existing synthetic datasets.

Never fabricates real-world results: if real-world labeled CSVs are absent or contain fewer
than MIN_REAL_SAMPLES, real-world experiments are explicitly recorded as
INSUFFICIENT_REAL_WORLD_DATA.

Usage:
    python scripts/run_hybrid_experiments.py
"""

import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from train_models import engineer_features

RANDOM_SEED = 42
MIN_REAL_SAMPLES = 15

RAW_FEATURES = {
    "long_jump": [
        "takeoff_angle", "horizontal_velocity", "flight_time",
        "knee_power_index", "com_max_height", "landing_stability",
    ],
    "high_jump": [
        "takeoff_angle", "vertical_velocity", "com_peak_height",
        "arch_angle", "arm_swing_speed", "curve_efficiency",
    ],
}
TARGET_COL = {"long_jump": "distance", "high_jump": "height"}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    nonzero = y_true != 0
    mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100.0) if nonzero.any() else np.nan
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE_pct": mape}


def build_models(seed: int = RANDOM_SEED) -> Dict[str, object]:
    dt = DecisionTreeRegressor(max_depth=6, min_samples_leaf=4, random_state=seed)
    rf = RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    xgb = XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
        random_state=seed, verbosity=0,
    )
    stack = StackingRegressor(
        estimators=[
            ("xgb", XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=seed, verbosity=0)),
            ("gbr", GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.08, subsample=0.85, random_state=seed)),
            ("rf", RandomForestRegressor(n_estimators=200, max_depth=10, random_state=seed, n_jobs=-1)),
        ],
        final_estimator=Ridge(alpha=1.0),
        cv=5,
        passthrough=True,
        n_jobs=-1,
    )
    return {
        "DecisionTree": dt,
        "RandomForest": rf,
        "XGBoost": xgb,
        "StackingEnsemble": stack,
    }


def evaluate_synthetic_benchmark(sport: str, results_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    csv_path = PROJECT_ROOT / "data" / f"{sport}_training_data.csv"
    df = pd.read_csv(csv_path)
    df_eng = engineer_features(df[RAW_FEATURES[sport]], RAW_FEATURES[sport], sport)
    X = df_eng.values
    y = df[TARGET_COL[sport]].values

    # 70 / 15 / 15 split (train / val / test)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.15 / 0.85, random_state=RANDOM_SEED
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    models = build_models(RANDOM_SEED)
    summary_rows = []
    pred_rows = []

    for name, model in models.items():
        model.fit(X_train_s, y_train)
        val_pred = model.predict(X_val_s)
        test_pred = model.predict(X_test_s)
        val_m = compute_metrics(y_val, val_pred)
        test_m = compute_metrics(y_test, test_pred)

        # 5-fold CV on train+val
        kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        cv_r2s, cv_rmses = [], []
        X_tv_s = scaler.fit_transform(X_train_val)
        for tr_idx, va_idx in kf.split(X_tv_s):
            m_cv = build_models(RANDOM_SEED)[name]
            m_cv.fit(X_tv_s[tr_idx], y_train_val[tr_idx])
            p_cv = m_cv.predict(X_tv_s[va_idx])
            cv_r2s.append(r2_score(y_train_val[va_idx], p_cv))
            cv_rmses.append(np.sqrt(mean_squared_error(y_train_val[va_idx], p_cv)))

        summary_rows.append({
            "sport": sport,
            "model": name,
            "train_dataset": f"synthetic_{sport}_csv (n={len(X_train)})",
            "val_dataset": f"synthetic_val (n={len(X_val)})",
            "test_dataset": f"synthetic_test (n={len(X_test)})",
            "val_MAE": round(val_m["MAE"], 4),
            "val_RMSE": round(val_m["RMSE"], 4),
            "val_R2": round(val_m["R2"], 4),
            "test_MAE": round(test_m["MAE"], 4),
            "test_RMSE": round(test_m["RMSE"], 4),
            "test_R2": round(test_m["R2"], 4),
            "test_MAPE_pct": round(test_m["MAPE_pct"], 2),
            "cv5_R2_mean": round(float(np.mean(cv_r2s)), 4),
            "cv5_R2_std": round(float(np.std(cv_r2s)), 4),
            "cv5_RMSE_mean": round(float(np.mean(cv_rmses)), 4),
        })

        for idx_sample, (yt, yp) in enumerate(zip(y_test, test_pred)):
            pred_rows.append({
                "sport": sport,
                "model": name,
                "sample_index": idx_sample,
                "actual_value": round(float(yt), 4),
                "predicted_value": round(float(yp), 4),
                "error": round(float(yp - yt), 4),
                "abs_error": round(float(abs(yp - yt)), 4),
            })

    return pd.DataFrame(summary_rows), pd.DataFrame(pred_rows)


def evaluate_real_and_hybrid(sport: str) -> List[Dict]:
    real_csv = PROJECT_ROOT / "data" / f"real_world_{sport}.csv"
    if not real_csv.exists():
        return [{
            "sport": sport,
            "experiment": "A/B/C (Synthetic-only / Real-only / Hybrid on Real-world Test)",
            "status": "INSUFFICIENT_REAL_WORLD_DATA",
            "reason": f"{real_csv.name} not found; no labeled real-world videos with ground-truth measurements in repository.",
        }]

    df_real = pd.read_csv(real_csv)
    if len(df_real) < MIN_REAL_SAMPLES or df_real["athlete_id"].nunique() < 3:
        return [{
            "sport": sport,
            "experiment": "A/B/C (Synthetic-only / Real-only / Hybrid on Real-world Test)",
            "status": "INSUFFICIENT_REAL_WORLD_DATA",
            "reason": f"Only {len(df_real)} samples / {df_real['athlete_id'].nunique()} athletes; minimum {MIN_REAL_SAMPLES} samples and 3 athletes required.",
        }]

    # Subject-wise split on real-world data (80/20 by athlete_id)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    train_idx, test_idx = next(gss.split(df_real, groups=df_real["athlete_id"]))
    df_real_train = df_real.iloc[train_idx].copy()
    df_real_test = df_real.iloc[test_idx].copy()

    df_syn = pd.read_csv(PROJECT_ROOT / "data" / f"{sport}_training_data.csv")

    X_syn = engineer_features(df_syn[RAW_FEATURES[sport]], RAW_FEATURES[sport], sport).values
    y_syn = df_syn[TARGET_COL[sport]].values

    X_rtr = engineer_features(df_real_train[RAW_FEATURES[sport]], RAW_FEATURES[sport], sport).values
    y_rtr = df_real_train[TARGET_COL[sport]].values

    X_rte = engineer_features(df_real_test[RAW_FEATURES[sport]], RAW_FEATURES[sport], sport).values
    y_rte = df_real_test[TARGET_COL[sport]].values

    experiments = {
        "ExpA_Synthetic_Only": (X_syn, y_syn),
        "ExpB_Real_Only": (X_rtr, y_rtr),
        "ExpC_Hybrid": (np.vstack([X_syn, X_rtr]), np.concatenate([y_syn, y_rtr])),
    }

    rows = []
    for exp_name, (X_tr, y_tr) in experiments.items():
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_rte)
        for m_name, model in build_models(RANDOM_SEED).items():
            model.fit(X_tr_s, y_tr)
            pred = model.predict(X_te_s)
            m = compute_metrics(y_rte, pred)
            rows.append({
                "sport": sport,
                "experiment": exp_name,
                "model": m_name,
                "n_train": len(X_tr),
                "n_test_real": len(X_rte),
                "status": "COMPLETED",
                **{k: round(v, 4) for k, v in m.items()},
            })
    return rows


def main():
    results_dir = PROJECT_ROOT / "deliverables" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    all_preds = []
    hybrid_status = []

    for sport in ["long_jump", "high_jump"]:
        df_sum, df_pred = evaluate_synthetic_benchmark(sport, results_dir)
        all_summaries.append(df_sum)
        all_preds.append(df_pred)
        hybrid_status.extend(evaluate_real_and_hybrid(sport))

    df_summary = pd.concat(all_summaries, ignore_index=True)
    df_preds = pd.concat(all_preds, ignore_index=True)

    df_summary.to_csv(results_dir / "synthetic_model_comparison.csv", index=False)
    df_preds.to_csv(results_dir / "synthetic_predictions.csv", index=False)
    pd.DataFrame(hybrid_status).to_csv(results_dir / "real_world_hybrid_status.csv", index=False)

    env_meta = {
        "timestamp": datetime.now().isoformat(),
        "random_seed": RANDOM_SEED,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "real_world_experiments": hybrid_status,
    }
    (results_dir / "experiment_metadata.json").write_text(json.dumps(env_meta, indent=2), encoding="utf-8")

    print("=== SYNTHETIC BENCHMARK (70/15/15 SPLIT + 5-FOLD CV) ===")
    print(df_summary[["sport", "model", "test_MAE", "test_RMSE", "test_R2", "test_MAPE_pct", "cv5_R2_mean", "cv5_R2_std"]].to_string(index=False))
    print("\n=== REAL-WORLD / HYBRID EXPERIMENT STATUS ===")
    print(json.dumps(hybrid_status, indent=2))


if __name__ == "__main__":
    main()

