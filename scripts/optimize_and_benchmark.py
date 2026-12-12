"""
Phase 5 & Phase 7: Reproducible ML Hyperparameter Optimization, Scaling/Feature Selection,
Artifact Repair, and Video/Inference Efficiency Benchmarking.

All preprocessing and tuning are fit strictly on the 70% training split / 5-fold CV;
final evaluation is reported on the untouched 15% held-out test set.
"""

import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from train_models import engineer_features
from src.model_training import SportsPerformanceModel

SEED = 42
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


def eval_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def optimize_sport(sport: str):
    df = pd.read_csv(PROJECT_ROOT / "data" / f"{sport}_training_data.csv")
    df_eng = engineer_features(df[RAW_FEATURES[sport]], RAW_FEATURES[sport], sport)
    feat_names = list(df_eng.columns)
    X = df_eng.values
    y = df[TARGET_COL[sport]].values

    X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.15, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=0.15 / 0.85, random_state=SEED)

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []

    # 1. Compare StandardScaler vs RobustScaler on XGBoost 5-fold CV
    scaler_scores = {}
    for s_name, scaler_cls in [("StandardScaler", StandardScaler), ("RobustScaler", RobustScaler)]:
        pipe = Pipeline([
            ("scaler", scaler_cls()),
            ("model", XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=SEED, verbosity=0)),
        ])
        gs = GridSearchCV(pipe, {"model__max_depth": [3, 4, 5]}, cv=cv, scoring="r2", n_jobs=-1)
        gs.fit(X_train, y_train)
        scaler_scores[s_name] = float(gs.best_score_)

    best_scaler_name = max(scaler_scores, key=scaler_scores.get)
    scaler_cls = StandardScaler if best_scaler_name == "StandardScaler" else RobustScaler
    scaler = scaler_cls()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # 2. Tune DecisionTree, RandomForest, XGBoost strictly on X_train_s
    dt_gs = GridSearchCV(
        DecisionTreeRegressor(random_state=SEED),
        {"max_depth": [3, 4, 5, 6, 8], "min_samples_leaf": [2, 4, 6, 8]},
        cv=cv, scoring="r2", n_jobs=-1
    ).fit(X_train_s, y_train)

    rf_rs = RandomizedSearchCV(
        RandomForestRegressor(random_state=SEED, n_jobs=-1),
        {"n_estimators": [150, 250, 350], "max_depth": [6, 8, 10, 14, None],
         "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", 0.7, 1.0]},
        n_iter=15, cv=cv, scoring="r2", random_state=SEED, n_jobs=-1
    ).fit(X_train_s, y_train)

    xgb_rs = RandomizedSearchCV(
        XGBRegressor(random_state=SEED, verbosity=0),
        {"n_estimators": [200, 300, 450], "max_depth": [3, 4, 5], "learning_rate": [0.02, 0.05, 0.08],
         "subsample": [0.75, 0.85, 1.0], "colsample_bytree": [0.7, 0.85, 1.0],
         "reg_alpha": [0.0, 0.1, 0.5], "reg_lambda": [0.5, 1.0, 2.0]},
        n_iter=20, cv=cv, scoring="r2", random_state=SEED, n_jobs=-1
    ).fit(X_train_s, y_train)

    # 3. Tuned Stacking Ensemble
    best_xgb_params = xgb_rs.best_params_
    best_rf_params = rf_rs.best_params_
    stack = StackingRegressor(
        estimators=[
            ("xgb", XGBRegressor(**best_xgb_params, random_state=SEED, verbosity=0)),
            ("gbr", GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.85, random_state=SEED)),
            ("rf", RandomForestRegressor(**best_rf_params, random_state=SEED, n_jobs=-1)),
        ],
        final_estimator=Ridge(alpha=1.0),
        cv=5, passthrough=True, n_jobs=-1,
    )
    stack.fit(X_train_s, y_train)

    # 4. Feature-Selected XGBoost (SelectFromModel median threshold)
    sfm = SelectFromModel(xgb_rs.best_estimator_, threshold="median", prefit=True)
    X_train_sel = sfm.transform(X_train_s)
    X_val_sel = sfm.transform(X_val_s)
    X_test_sel = sfm.transform(X_test_s)
    xgb_sel = XGBRegressor(**best_xgb_params, random_state=SEED, verbosity=0).fit(X_train_sel, y_train)

    candidates = {
        "Tuned_DecisionTree": (dt_gs.best_estimator_, X_val_s, X_test_s),
        "Tuned_RandomForest": (rf_rs.best_estimator_, X_val_s, X_test_s),
        "Tuned_XGBoost": (xgb_rs.best_estimator_, X_val_s, X_test_s),
        "Tuned_XGBoost_FeatureSelected": (xgb_sel, X_val_sel, X_test_sel),
        "Optimized_StackingEnsemble": (stack, X_val_s, X_test_s),
    }

    best_val_r2 = -1e9
    best_name = None
    best_model = None

    for name, (mdl, Xv, Xt) in candidates.items():
        val_m = eval_metrics(y_val, mdl.predict(Xv))
        t0 = time.perf_counter()
        for _ in range(50):
            _ = mdl.predict(Xt[:1])
        latency_ms = (time.perf_counter() - t0) / 50.0 * 1000.0
        test_m = eval_metrics(y_test, mdl.predict(Xt))

        rows.append({
            "sport": sport,
            "model": name,
            "scaler": best_scaler_name,
            "n_features": Xt.shape[1],
            "val_MAE": round(val_m["MAE"], 4),
            "val_RMSE": round(val_m["RMSE"], 4),
            "val_R2": round(val_m["R2"], 4),
            "test_MAE": round(test_m["MAE"], 4),
            "test_RMSE": round(test_m["RMSE"], 4),
            "test_R2": round(test_m["R2"], 4),
            "inference_ms_per_sample": round(latency_ms, 3),
        })

        # Select final model based on validation R2 only (never test set!)
        if val_m["R2"] > best_val_r2:
            best_val_r2 = val_m["R2"]
            best_name = name
            best_model = mdl

    # Save optimized model & scaler for production use
    models_dir = PROJECT_ROOT / "models"
    with open(models_dir / f"{sport}_optimized.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open(models_dir / f"{sport}_optimized_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    opt_meta = {
        "sport": sport,
        "selected_model": best_name,
        "selected_by": "validation_R2",
        "scaler": best_scaler_name,
        "feature_columns": feat_names,
        "raw_feature_columns": RAW_FEATURES[sport],
        "val_R2": round(best_val_r2, 4),
        "test_metrics": [r for r in rows if r["model"] == best_name][0],
        "scaler_cv_comparison": scaler_scores,
        "top_features_xgb": sorted(
            [(feat_names[i], round(float(v), 4)) for i, v in enumerate(xgb_rs.best_estimator_.feature_importances_)],
            key=lambda x: x[1], reverse=True
        )[:8],
        "trained_at": datetime.now().isoformat(),
    }
    (models_dir / f"{sport}_optimized_metrics.json").write_text(json.dumps(opt_meta, indent=2), encoding="utf-8")

    # Repair anomalous high_jump_xgboost.pkl (6-feature fallback used by SportsPerformanceModel)
    if sport == "high_jump":
        spm = SportsPerformanceModel(sport="high_jump", model_type="xgboost")
        X6 = df[RAW_FEATURES["high_jump"]].values
        metrics6 = spm.train(X6, y, test_size=0.2, cv_folds=5)
        spm.save_model(str(models_dir / "high_jump_xgboost.pkl"))
        print(f"Repaired high_jump_xgboost.pkl: test_r2={metrics6['test_r2']:.4f}, test_rmse={metrics6['test_rmse']:.4f}")

    return rows


def run_video_efficiency_benchmark():
    video_path = PROJECT_ROOT / "datasetsml" / "AthletePose3D-main" / "fig" / "example.mp4"
    if not video_path.exists():
        return []

    configs = [
        {"name": "Baseline (complexity=2, full-res, stride=1)", "complexity": 2, "max_width": None, "stride": 1},
        {"name": "Resized (complexity=2, width=640, stride=1)", "complexity": 2, "max_width": 640, "stride": 1},
        {"name": "Balanced (complexity=1, width=640, stride=1)", "complexity": 1, "max_width": 640, "stride": 1},
        {"name": "Fast (complexity=1, width=640, stride=2)", "complexity": 1, "max_width": 640, "stride": 2},
    ]

    max_frames_to_read = 90
    mp_pose = mp.solutions.pose
    results = []
    baseline_landmarks = None

    for cfg in configs:
        cap = cv2.VideoCapture(str(video_path))
        pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=cfg["complexity"],
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        t0 = time.perf_counter()
        read_idx = 0
        processed = 0
        retained = 0
        vis_list = []
        lms_by_frame = {}

        while cap.isOpened() and read_idx < max_frames_to_read:
            ret, frame = cap.read()
            if not ret:
                break
            if read_idx % cfg["stride"] != 0:
                read_idx += 1
                continue
            if cfg["max_width"] and frame.shape[1] > cfg["max_width"]:
                scale = cfg["max_width"] / float(frame.shape[1])
                frame = cv2.resize(frame, (cfg["max_width"], int(frame.shape[0] * scale)))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            processed += 1
            if res.pose_landmarks:
                vis = float(np.mean([lm.visibility for lm in res.pose_landmarks.landmark]))
                if vis >= 0.5:
                    retained += 1
                    vis_list.append(vis)
                    lms_by_frame[read_idx] = np.array([[lm.x, lm.y] for lm in res.pose_landmarks.landmark])
            read_idx += 1

        elapsed = time.perf_counter() - t0
        pose.close()
        cap.release()

        if baseline_landmarks is None:
            baseline_landmarks = lms_by_frame
            l2_diff = 0.0
        else:
            common = set(baseline_landmarks.keys()) & set(lms_by_frame.keys())
            if common:
                diffs = [np.mean(np.linalg.norm(baseline_landmarks[k] - lms_by_frame[k], axis=1)) for k in common]
                l2_diff = float(np.mean(diffs))
            else:
                l2_diff = np.nan

        results.append({
            "config": cfg["name"],
            "frames_processed": processed,
            "frames_retained": retained,
            "elapsed_sec": round(elapsed, 3),
            "effective_fps": round(processed / elapsed, 2) if elapsed > 0 else 0.0,
            "ms_per_frame": round((elapsed / processed) * 1000.0, 2) if processed > 0 else 0.0,
            "mean_visibility": round(float(np.mean(vis_list)), 4) if vis_list else 0.0,
            "mean_2d_landmark_drift_vs_baseline": round(l2_diff, 4) if not np.isnan(l2_diff) else "N/A",
        })
    return results


def main():
    res_dir = PROJECT_ROOT / "deliverables" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    opt_rows = []
    for sport in ["long_jump", "high_jump"]:
        opt_rows.extend(optimize_sport(sport))

    df_opt = pd.DataFrame(opt_rows)
    df_opt.to_csv(res_dir / "optimization_comparison.csv", index=False)
    print("\n=== ML OPTIMIZATION RESULTS ===")
    print(df_opt.to_string(index=False))

    eff_rows = run_video_efficiency_benchmark()
    df_eff = pd.DataFrame(eff_rows)
    df_eff.to_csv(res_dir / "efficiency_benchmark.csv", index=False)
    print("\n=== VIDEO PROCESSING EFFICIENCY BENCHMARK (90 frames, example.mp4) ===")
    print(df_eff.to_string(index=False))


if __name__ == "__main__":
    main()

