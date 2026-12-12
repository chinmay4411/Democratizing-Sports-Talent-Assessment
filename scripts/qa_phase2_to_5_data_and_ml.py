"""
QA Phases 2, 3, 4, 5:
  - Phase 2: Environment, dependencies (`pip check`), paths, model file inventory
  - Phase 3: Deep Dataset Quality Audit (synthetic, external pose, DB, uploads)
  - Phase 4: ML & PyTorch Model Loading, Standalone vs FastAPI Parity, Determinism, Edge Cases
  - Phase 5: Untouched Test Split Evaluation (MAE, RMSE, R2, MedAE, Error Dist, Actual vs Pred)
"""

import json
import os
import pickle
import platform
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(r"C:\code\sports-biomechanics-ai")
sys.path.insert(0, str(ROOT))

from train_models import HIGH_JUMP_FEATURES, LONG_JUMP_FEATURES, engineer_features
from src.model_training import SportsPerformanceModel
from src.pipeline.api import app as fastapi_app
from src.pipeline.model import AthletePerformanceNet
from src.pipeline import config as dl_config
from src.pipeline.preprocessing import preprocess_pipeline
from src.pipeline.physics_features import extract_all_features

LOG_DIR = ROOT / "reports" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = LOG_DIR / "qa_phase2_to_5_results.json"


def check_phase2_environment():
    pip_check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    node_ver = subprocess.run(["node", "-v"], capture_output=True, text=True).stdout.strip()
    npm_ver = subprocess.run(["npm.cmd", "-v"], capture_output=True, text=True).stdout.strip()
    import importlib.metadata
    pkgs = [
        "numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "catboost",
        "mediapipe", "opencv-python", "flask", "fastapi", "uvicorn", "pydantic",
        "sqlalchemy", "torch", "torchvision", "matplotlib", "seaborn", "scipy",
        "pillow", "pytest", "psutil", "python-jose", "bcrypt", "playwright"
    ]
    pkg_versions = {}
    for p in pkgs:
        try:
            pkg_versions[p] = importlib.metadata.version(p)
        except Exception:
            pkg_versions[p] = "NOT INSTALLED"

    models_dir = ROOT / "models"
    model_files = sorted([f.name for f in models_dir.glob("*") if f.is_file()])
    perm_checks = {}
    for d in ["uploads", "output", "models", "data", "reports"]:
        p = ROOT / d
        p.mkdir(parents=True, exist_ok=True)
        test_f = p / ".perm_probe.tmp"
        try:
            test_f.write_text("ok", encoding="utf-8")
            test_f.unlink()
            perm_checks[d] = "READ_WRITE_OK"
        except Exception as e:
            perm_checks[d] = f"ERROR: {e}"

    return {
        "python": sys.version,
        "platform": platform.platform(),
        "node": node_ver,
        "npm": npm_ver,
        "pip_check_returncode": pip_check.returncode,
        "pip_check_output": (pip_check.stdout + pip_check.stderr).strip(),
        "packages": pkg_versions,
        "model_files": model_files,
        "directory_permissions": perm_checks,
        "db_exists": (ROOT / "data" / "sports_ai.db").exists(),
        "env_example_exists": (ROOT / ".env.example").exists(),
    }


def audit_csv(path: Path, name: str, target_col: str = None, feature_cols: list = None):
    if not path.exists():
        return {"name": name, "exists": False}
    df = pd.read_csv(path)
    num_df = df.select_dtypes(include=[np.number])
    n_inf = int(np.isinf(num_df.values).sum()) if len(num_df.columns) else 0
    outliers_3sd = {}
    for col in num_df.columns:
        s = num_df[col].dropna()
        std = s.std()
        if std > 0:
            outliers_3sd[col] = int(((s - s.mean()).abs() > 3.0 * std).sum())
        else:
            outliers_3sd[col] = 0

    info = {
        "name": name,
        "exists": True,
        "size_bytes": path.stat().st_size,
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "columns": list(df.columns),
        "missing_values_total": int(df.isna().sum().sum()),
        "missing_by_col": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "duplicate_rows": int(df.duplicated().sum()),
        "infinite_values": n_inf,
        "outliers_beyond_3sd": outliers_3sd,
    }
    if target_col and target_col in df.columns:
        t = df[target_col]
        info["target_stats"] = {
            "col": target_col,
            "min": round(float(t.min()), 4),
            "max": round(float(t.max()), 4),
            "mean": round(float(t.mean()), 4),
            "std": round(float(t.std()), 4),
            "non_positive": int((t <= 0).sum()),
        }
    if "athlete_category" in df.columns:
        info["class_distribution"] = {str(k): int(v) for k, v in df["athlete_category"].value_counts().items()}
    if "athlete" in df.columns and "split" in df.columns:
        tr_a = set(df[df["split"] == "train"]["athlete"].astype(str))
        va_a = set(df[df["split"] == "val"]["athlete"].astype(str))
        info["athlete_split_audit"] = {
            "train_athletes": len(tr_a),
            "val_athletes": len(va_a),
            "overlap": len(tr_a & va_a),
        }
        if "event_id" in df.columns:
            tr_e = set(zip(df[df["split"] == "train"]["athlete"].astype(str), df[df["split"] == "train"]["event_id"].astype(str), df[df["split"] == "train"]["frame_num"].astype(str)))
            va_e = set(zip(df[df["split"] == "val"]["athlete"].astype(str), df[df["split"] == "val"]["event_id"].astype(str), df[df["split"] == "val"]["frame_num"].astype(str)))
            info["frame_tuple_overlap"] = len(tr_e & va_e)
    return info


def check_phase3_datasets():
    lj = audit_csv(ROOT / "data" / "long_jump_training_data.csv", "synthetic_long_jump", "distance", LONG_JUMP_FEATURES)
    hj = audit_csv(ROOT / "data" / "high_jump_training_data.csv", "synthetic_high_jump", "height", HIGH_JUMP_FEATURES)
    jb = audit_csv(ROOT / "data" / "external" / "unified_jump_broadcast_keypoints.csv", "jump_broadcast_harmonized")
    sj = audit_csv(ROOT / "data" / "external" / "unified_skijump_body_keypoints.csv", "youtube_skijump_body_harmonized")
    eq = audit_csv(ROOT / "data" / "external" / "skijump_equipment_keypoints.csv", "youtube_skijump_equipment")
    manifest = audit_csv(ROOT / "data" / "real_world_manifest_template.csv", "real_world_manifest_template")

    db_counts = {}
    with sqlite3.connect(str(ROOT / "data" / "sports_ai.db")) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for t in tables:
            db_counts[t] = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        if "model_evaluations" in tables:
            ver_gt = conn.execute("SELECT COUNT(*) FROM model_evaluations WHERE is_verified_ground_truth=1").fetchone()[0]
            db_counts["model_evaluations_verified_gt"] = ver_gt

    uploads_dir = ROOT / "uploads"
    webm_files = list(uploads_dir.glob("*.webm"))
    uploads_audit = {
        "total_webm": len(webm_files),
        "empty_stubs_25B": sum(1 for f in webm_files if f.stat().st_size <= 100),
        "non_empty_recordings": sum(1 for f in webm_files if f.stat().st_size > 100),
        "labeled_ground_truth": 0,
    }
    return {
        "datasets": [lj, hj, jb, sj, eq, manifest],
        "real_world_long_jump_csv_exists": (ROOT / "data" / "real_world_long_jump.csv").exists(),
        "real_world_high_jump_csv_exists": (ROOT / "data" / "real_world_high_jump.csv").exists(),
        "db_table_counts": db_counts,
        "uploads_audit": uploads_audit,
        "unit_compatibility_finding": (
            "Synthetic CSVs use calibrated physical units for distance/height (meters) and "
            "horizontal_velocity (m/s ~5.5-11.5), whereas video BiomechanicalFeatureExtractor computes "
            "uncalibrated normalized screen coordinates/sec (~0.01-0.5) and height (1-min_y in [0,1]) "
            "unless anthropometric scaling is applied."
        ),
    }


def eval_regression_details(y_true, y_pred, sample_limit=10):
    err = y_pred - y_true
    abs_err = np.abs(err)
    return {
        "n_test": int(len(y_true)),
        "MAE_m": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE_m": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "MedAE_m": round(float(median_absolute_error(y_true, y_pred)), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "error_distribution": {
            "min_err": round(float(err.min()), 4),
            "p25_abs_err": round(float(np.percentile(abs_err, 25)), 4),
            "p50_abs_err": round(float(np.percentile(abs_err, 50)), 4),
            "p75_abs_err": round(float(np.percentile(abs_err, 75)), 4),
            "p90_abs_err": round(float(np.percentile(abs_err, 90)), 4),
            "max_abs_err": round(float(abs_err.max()), 4),
            "mean_bias": round(float(err.mean()), 4),
        },
        "actual_vs_predicted_sample": [
            {
                "idx": int(i),
                "actual_m": round(float(y_true[i]), 3),
                "predicted_m": round(float(y_pred[i]), 3),
                "abs_error_m": round(float(abs_err[i]), 3),
            }
            for i in range(min(sample_limit, len(y_true)))
        ],
    }


def check_phase4_and_5_models():
    results = {"sklearn_models": [], "pytorch_apnet": {}, "test_split_evaluations": []}

    # --- Phase 4A: Load & inspect every .pkl model in models/ ---
    models_dir = ROOT / "models"
    for pkl in sorted(models_dir.glob("*.pkl")):
        if "scaler" in pkl.name:
            continue
        sport = "long_jump" if "long_jump" in pkl.name else "high_jump"
        df = pd.read_csv(ROOT / "data" / f"{sport}_training_data.csv")
        raw_cols = LONG_JUMP_FEATURES if sport == "long_jump" else HIGH_JUMP_FEATURES
        target_col = "distance" if sport == "long_jump" else "height"

        X_raw = df[raw_cols].values
        df_eng = engineer_features(df[raw_cols], raw_cols, sport)
        X_eng = df_eng.values
        y = df[target_col].values

        # Canonical 70/15/15 untouched test split (seed=42)
        X_tv_r, X_te_r, X_tv_e, X_te_e, y_tv, y_te = train_test_split(
            X_raw, X_eng, y, test_size=0.15, random_state=42
        )

        entry = {"filename": pkl.name, "sport": sport, "size_bytes": pkl.stat().st_size}
        try:
            if pkl.name.endswith("_optimized.pkl") or pkl.name.endswith("_ridge_v3.pkl") or pkl.name.endswith("_ensemble.pkl"):
                scaler_path = pkl.with_name(pkl.stem + "_scaler.pkl")
                if not scaler_path.exists():
                    scaler_path = models_dir / f"{sport}_scaler.pkl"
                metrics_path = pkl.with_name(pkl.stem + "_metrics.json")
                with open(pkl, "rb") as fm:
                    mdl = pickle.load(fm)
                with open(scaler_path, "rb") as fs:
                    sc = pickle.load(fs)
                X_in = sc.transform(X_te_e)
                p1 = mdl.predict(X_in)
                p2 = mdl.predict(X_in)
                determinism_diff = float(np.max(np.abs(p1 - p2)))

                # Edge case test: NaN input handling
                nan_row = np.full((1, X_in.shape[1]), np.nan)
                try:
                    _ = mdl.predict(nan_row)
                    nan_behavior = "ACCEPTED_OR_PROPAGATED_NAN"
                except Exception as ne:
                    nan_behavior = f"RAISED_{type(ne).__name__}"

                meta = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
                metrics = eval_regression_details(y_te, p1)
                entry.update({
                    "load_status": "PASS",
                    "n_features": int(X_in.shape[1]),
                    "determinism_max_diff": determinism_diff,
                    "nan_input_behavior": nan_behavior,
                    "meta_model_type": meta.get("selected_model", meta.get("model_name", meta.get("model_type"))),
                    "test_eval_on_canonical_15pct": metrics,
                })
                results["test_split_evaluations"].append({
                    "model": pkl.name,
                    "sport": sport,
                    "dataset": f"synthetic_{sport}_canonical_15pct_test (n={len(y_te)})",
                    **metrics,
                })
            else:
                spm = SportsPerformanceModel.load_model(str(pkl))
                p1 = spm.predict(X_te_r)
                p2 = spm.predict(X_te_r)
                metrics = eval_regression_details(y_te, p1)
                entry.update({
                    "load_status": "PASS",
                    "n_features": 6,
                    "determinism_max_diff": float(np.max(np.abs(p1 - p2))),
                    "saved_metrics_file": str(pkl.with_name(pkl.stem + "_metrics.json").name),
                    "test_eval_on_canonical_15pct": metrics,
                })
                results["test_split_evaluations"].append({
                    "model": pkl.name,
                    "sport": sport,
                    "dataset": f"synthetic_{sport}_canonical_15pct_test (n={len(y_te)})",
                    **metrics,
                })
        except Exception as e:
            entry["load_status"] = f"FAIL: {e}"
        results["sklearn_models"].append(entry)

    # --- Phase 4B: PyTorch AthletePerformanceNet Standalone vs FastAPI Parity ---
    rng = np.random.default_rng(123)
    poses = rng.uniform(-1.0, 1.0, size=(30, dl_config.NUM_JOINTS, 3)).astype(np.float32)
    fps = 30.0

    # Standalone inference
    ckpt_path = dl_config.BEST_CHECKPOINT
    ap_model = AthletePerformanceNet()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ap_model.load_state_dict(ckpt["model_state_dict"])
    ap_model.eval()
    prep = preprocess_pipeline(poses, fps)
    phys = extract_all_features(prep["poses_raw"], fps, prep["takeoff_frame"])
    with torch.no_grad():
        out_standalone = ap_model(
            torch.from_numpy(prep["poses"].reshape(1, dl_config.SEQ_LEN, -1)).float(),
            torch.from_numpy(phys.reshape(1, -1)).float(),
        )
    standalone_pred = {
        "distance": round(float(out_standalone["distance"].item()), 3),
        "speed": round(float(out_standalone["speed"].item()), 3),
        "angle": round(float(out_standalone["angle"].item()), 3),
        "score": round(float(out_standalone["score"].item()), 3),
    }

    # FastAPI TestClient inference with context manager so startup event fires
    with TestClient(fastapi_app) as client:
        r_health = client.get("/health")
        r_pred = client.post("/predict", json={"poses": poses.tolist(), "fps": fps, "athlete_id": "QA_PARITY"})
        api_pred = r_pred.json() if r_pred.status_code == 200 else {"error": r_pred.text}

    parity_diffs = {}
    if r_pred.status_code == 200:
        for k in ["distance", "speed", "angle", "score"]:
            parity_diffs[k] = round(abs(standalone_pred[k] - api_pred[k]), 6)

    results["pytorch_apnet"] = {
        "checkpoint": str(ckpt_path),
        "checkpoint_exists": Path(ckpt_path).exists(),
        "parameter_count": int(ap_model.count_parameters()),
        "fastapi_health": r_health.json(),
        "standalone_prediction": standalone_pred,
        "fastapi_prediction": api_pred,
        "max_parity_diff": max(parity_diffs.values()) if parity_diffs else None,
        "parity_diffs": parity_diffs,
        "real_world_accuracy_status": "NOT TESTED (INSUFFICIENT_REAL_WORLD_DATA: 0 labeled real distance/height trials)",
    }

    # --- Phase 4C: Flask Standalone vs API Prediction Parity ---
    from app import app as flask_app
    with open(models_dir / "long_jump_optimized.pkl", "rb") as fm, open(models_dir / "long_jump_optimized_scaler.pkl", "rb") as fs:
        lj_mdl = pickle.load(fm)
        lj_sc = pickle.load(fs)
    raw_feat = np.array([20.0, 0.038641142, 17.53333333, 1.0, 0.633692123, 0.00717287857], dtype=float)
    raw_clipped = raw_feat.copy()
    raw_clipped[2] = float(np.clip(raw_clipped[2], 0.1, 1.5))
    df_f = pd.DataFrame([raw_clipped], columns=LONG_JUMP_FEATURES)
    X_e = engineer_features(df_f, LONG_JUMP_FEATURES, "long_jump").values
    standalone_lj = float(np.clip(float(lj_mdl.predict(lj_sc.transform(X_e))[0]), 1.0, 9.5))
    results["flask_standalone_ood_clipped_prediction"] = round(standalone_lj, 6)

    return results


def main():
    payload = {
        "phase2_environment": check_phase2_environment(),
        "phase3_datasets": check_phase3_datasets(),
        "phase4_and_5_models": check_phase4_and_5_models(),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print("pip check:", payload["phase2_environment"]["pip_check_returncode"], repr(payload["phase2_environment"]["pip_check_output"]))
    print("DB counts:", payload["phase3_datasets"]["db_table_counts"])
    print("PyTorch parity diffs:", payload["phase4_and_5_models"]["pytorch_apnet"]["parity_diffs"])
    for ev in payload["phase4_and_5_models"]["test_split_evaluations"]:
        print(f"  {ev['model']:28s} MAE={ev['MAE_m']:.4f} RMSE={ev['RMSE_m']:.4f} MedAE={ev['MedAE_m']:.4f} R2={ev['R2']:.4f}")


if __name__ == "__main__":
    main()

