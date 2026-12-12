"""
QA Phases 11, 12, 14 (Case D), 15:
  - Phase 11: Complete FastAPI & Flask endpoint audit (happy + negative + validation + schemas)
  - Phase 12: Isolated SQLite CRUD, schema, duplicate prevention, timestamps, cascade delete
  - Phase 14 Case D: Missing / corrupted model graceful error handling
  - Phase 15: Latency, DB query timing, RSS memory growth, concurrency benchmarks
"""

import io
import json
import os
import sqlite3
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

ROOT = Path(r"C:\code\sports-biomechanics-ai")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import app as flask_module
import src.pipeline.api as fastapi_module
from src.pipeline import config as dl_config
from src.database.models import (
    Assessment, AssessmentReport, AthleteProfile, Base,
    BiomechanicalMetrics, ModelVersion, TrainingSession, User
)
from src.database.repository import Repository
from src.evaluation_logger import EvaluationLogger

LOG_DIR = ROOT / "reports" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


def run_phase11_endpoints():
    results = {"fastapi": [], "flask": []}

    def rec(bucket, name, method, path, code, expected, ms, detail=""):
        ok = code in expected if isinstance(expected, (list, tuple, set)) else code == expected
        results[bucket].append({
            "endpoint": f"{method} {path}",
            "case": name,
            "http_status": code,
            "expected": expected if isinstance(expected, int) else list(expected),
            "status": "PASS" if ok else "FAIL",
            "latency_ms": round(ms, 2),
            "detail": detail,
        })

    # --- FastAPI ---
    rng = np.random.default_rng(42)
    valid_poses = rng.uniform(-0.8, 0.8, size=(30, dl_config.NUM_JOINTS, 3)).tolist()

    with TestClient(fastapi_module.app, raise_server_exceptions=False) as fc:
        t0 = time.perf_counter()
        r = fc.get("/health")
        rec("fastapi", "health_ok", "GET", "/health", r.status_code, 200, (time.perf_counter() - t0) * 1000, str(r.json()))

        t0 = time.perf_counter()
        r = fc.post("/predict", json={"poses": valid_poses, "fps": 30.0, "athlete_id": "QA1"})
        rec("fastapi", "predict_valid", "POST", "/predict", r.status_code, 200, (time.perf_counter() - t0) * 1000, f"dist={r.json().get('distance')}")

        # Bad shape (missing joints)
        bad_poses = rng.uniform(-0.8, 0.8, size=(30, 5, 3)).tolist()
        t0 = time.perf_counter()
        r = fc.post("/predict", json={"poses": bad_poses, "fps": 30.0})
        rec("fastapi", "predict_bad_shape", "POST", "/predict", r.status_code, 400, (time.perf_counter() - t0) * 1000, r.json().get("detail", ""))

        # Missing payload field
        t0 = time.perf_counter()
        r = fc.post("/predict", json={"fps": 30.0})
        rec("fastapi", "predict_missing_poses", "POST", "/predict", r.status_code, 422, (time.perf_counter() - t0) * 1000)

        # Zero FPS validation check (does FastAPI crash or handle?)
        t0 = time.perf_counter()
        r = fc.post("/predict", json={"poses": valid_poses, "fps": 0.0})
        rec("fastapi", "predict_zero_fps_edge", "POST", "/predict", r.status_code, {400, 422}, (time.perf_counter() - t0) * 1000,
            str(r.text)[:160])

        # Batch /analyze ranking
        t0 = time.perf_counter()
        r = fc.post("/analyze", json={"athletes": [
            {"poses": valid_poses, "fps": 30.0, "athlete_id": "A1"},
            {"poses": valid_poses, "fps": 30.0, "athlete_id": "A2"},
        ]})
        rec("fastapi", "analyze_batch_ranking", "POST", "/analyze", r.status_code, 200, (time.perf_counter() - t0) * 1000,
            f"n_athletes={r.json().get('n_athletes')}")

        # /evaluations GET & validation
        t0 = time.perf_counter()
        r = fc.get("/evaluations?limit=5")
        rec("fastapi", "evaluations_get", "GET", "/evaluations", r.status_code, 200, (time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        r = fc.post("/evaluations", json={"sport": "long_jump"})
        rec("fastapi", "evaluations_missing_fields", "POST", "/evaluations", r.status_code, 422, (time.perf_counter() - t0) * 1000)

        # Case D: missing model state (503 check)
        orig_model = fastapi_module._model
        try:
            fastapi_module._model = None
            t0 = time.perf_counter()
            r = fc.post("/predict", json={"poses": valid_poses, "fps": 30.0})
            rec("fastapi", "case_d_missing_model_503", "POST", "/predict", r.status_code, 503, (time.perf_counter() - t0) * 1000, r.json().get("detail", ""))
        finally:
            fastapi_module._model = orig_model

    # --- Flask (using isolated temp DB via monkeypatched SessionLocal where writes occur, or checking non-destructive reads + temp DB) ---
    c = flask_module.app.test_client()
    read_checks = [
        ("docs_json", "GET", "/", 200, {}),
        ("dashboard_html", "GET", "/app", 200, {}),
        ("health", "GET", "/health", 200, {}),
        ("models_info", "GET", "/models/info", 200, {}),
        ("overview_stats", "GET", "/api/v1/overview/stats", 200, {}),
        ("athletes_list", "GET", "/api/v1/athletes", 200, {}),
        ("sessions_list", "GET", "/api/v1/sessions", 200, {}),
        ("assessments_history", "GET", "/api/v1/assessments/history", 200, {}),
        ("assessment_404", "GET", "/api/v1/assessments/nonexistent_id_999", 404, {}),
        ("output_404", "GET", "/output/missing_file_xyz.png", 404, {}),
        ("uploads_404", "GET", "/uploads/missing_file_xyz.webm", 404, {}),
        ("evaluations_get", "GET", "/api/v1/evaluations?limit=5", 200, {}),
        ("auth_me_unauth", "GET", "/api/v1/auth/me", 401, {}),
        ("profile_unauth", "GET", "/api/v1/athletes/profile", 401, {}),
    ]
    for name, method, path, exp, kw in read_checks:
        t0 = time.perf_counter()
        r = c.get(path, **kw)
        rec("flask", name, method, path, r.status_code, exp, (time.perf_counter() - t0) * 1000)

    # Flask static dist asset test
    asset_files = list((ROOT / "frontend" / "dist" / "assets").glob("*.js"))
    if asset_files:
        aname = asset_files[0].name
        t0 = time.perf_counter()
        r = c.get(f"/assets/{aname}")
        rec("flask", "serve_dist_js_asset", "GET", f"/assets/{aname}", r.status_code, 200, (time.perf_counter() - t0) * 1000)

    # Auth validation negative tests
    r = c.post("/api/v1/auth/register", json={"email": "bad_email", "password": "123"})
    rec("flask", "register_invalid_email", "POST", "/api/v1/auth/register", r.status_code, 400, 0.0)
    r = c.post("/api/v1/auth/login", json={"email": "nobody@example.com", "password": "wrong"})
    rec("flask", "login_bad_creds", "POST", "/api/v1/auth/login", r.status_code, 401, 0.0)
    r = c.post("/api/v1/athletes", json={})
    rec("flask", "create_athlete_missing_name", "POST", "/api/v1/athletes", r.status_code, 400, 0.0)
    r = c.post("/api/v1/sessions/upload", data={})
    rec("flask", "session_upload_no_file", "POST", "/api/v1/sessions/upload", r.status_code, 400, 0.0)
    r = c.post("/api/v1/evaluations", json={"sport": "long_jump"})
    rec("flask", "evaluations_post_missing_fields", "POST", "/api/v1/evaluations", r.status_code, 400, 0.0)
    r = c.post("/train", json={"sport": "invalid"})
    rec("flask", "train_invalid_sport", "POST", "/train", r.status_code, 400, 0.0)

    # Case D: Simulate missing models directory on Flask /analyze (use short 20-frame MP4 slice of valid webcam footage)
    with tempfile.TemporaryDirectory() as empty_models_dir:
        orig_models_dir = flask_module.MODELS_FOLDER
        try:
            flask_module.MODELS_FOLDER = empty_models_dir
            src_vid = ROOT / "uploads" / "20261023_000651_live_recorded.webm"
            if src_vid.exists():
                import cv2
                short_mp4 = Path(empty_models_dir) / "case_d_short.mp4"
                cap = cv2.VideoCapture(str(src_vid))
                fps_in = cap.get(cv2.CAP_PROP_FPS) or 16.58
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
                vw = cv2.VideoWriter(str(short_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
                for _ in range(20):
                    ret, frm = cap.read()
                    if not ret:
                        break
                    vw.write(frm)
                cap.release()
                vw.release()
                with open(short_mp4, "rb") as vf:
                    t0 = time.perf_counter()
                    r = c.post("/analyze", data={"sport": "long_jump", "video": (vf, "case_d_missing_mdl.mp4")},
                               content_type="multipart/form-data")
                    rec("flask", "case_d_missing_model_500", "POST", "/analyze", r.status_code, 500,
                        (time.perf_counter() - t0) * 1000, str(r.get_json()))
        finally:
            flask_module.MODELS_FOLDER = orig_models_dir

    return results


def run_phase12_isolated_db():
    db_report = {"tests": [], "schema_tables": {}}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        db_file = Path(td) / "qa_isolated.db"
        engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine)
        SessionTest = sessionmaker(bind=engine, autocommit=False, autoflush=False)

        insp = inspect(engine)
        for tbl in insp.get_table_names():
            db_report["schema_tables"][tbl] = [c["name"] for c in insp.get_columns(tbl)]

        db = SessionTest()
        t0 = time.perf_counter()
        # 1. Insert user & duplicate email prevention
        u = Repository.create_user(db, "QA_User@Test.com", "Pass1234!", role="athlete")
        dup_blocked = False
        try:
            Repository.create_user(db, "qa_user@test.com", "Pass1234!", role="athlete")
        except IntegrityError:
            db.rollback()
            dup_blocked = True
        db_report["tests"].append({"test": "user_insert_and_duplicate_email_blocked", "status": "PASS" if (u.id and dup_blocked) else "FAIL"})

        # 2. Athlete profile create & update
        p1 = Repository.create_or_update_profile(db, u.id, "QA Athlete", "long_jump", 182.0, 74.0, "advanced")
        p2 = Repository.create_or_update_profile(db, u.id, "QA Athlete Updated", "high_jump", 183.0, 75.0, "elite")
        db_report["tests"].append({"test": "profile_upsert_update", "status": "PASS" if (p1.id == p2.id and p2.full_name == "QA Athlete Updated") else "FAIL"})

        # 3. Assessment + Metrics + Report insert, read & cascade delete
        a = Repository.create_assessment(db, sport="long_jump", athlete_id=p1.id, video_filename="qa_test.mp4")
        Repository.record_assessment_results(
            db, a.id,
            metrics_data={"predicted_distance": 6.88, "takeoff_angle": 20.5, "approach_speed": 9.4, "technique_score": 80.9, "technique_grade": "B+"},
            report_data={"strengths": ["Good takeoff"], "improvements": ["More speed"], "recommendations": []}
        )
        fetched = Repository.get_assessment_by_id(db, a.id)
        consistency_ok = (fetched is not None and fetched.metrics.jump_distance == 6.88 and fetched.submitted_at is not None and fetched.completed_at is not None)
        db_report["tests"].append({"test": "assessment_create_read_consistency_timestamps", "status": "PASS" if consistency_ok else "FAIL"})

        # 4. TrainingSession CRUD + Overview stats
        sess = Repository.create_session(db, "QA Session 1", "long_jump", athlete_id=p1.id, duration_seconds=12.4)
        stats = Repository.get_overview_stats(db)
        db_report["tests"].append({"test": "session_and_overview_aggregation", "status": "PASS" if (stats["total_sessions"] == 1 and stats["total_athletes"] == 1) else "FAIL"})

        # 5. Cascade delete check
        db.delete(u)
        db.commit()
        rem_a = db.query(Assessment).count()
        rem_m = db.query(BiomechanicalMetrics).count()
        rem_r = db.query(AssessmentReport).count()
        db_report["tests"].append({"test": "cascade_delete_user_cleans_assessments", "status": "PASS" if (rem_a == 0 and rem_m == 0 and rem_r == 0) else "FAIL"})
        query_ms = (time.perf_counter() - t0) * 1000
        db.close()
        engine.dispose()

        # 6. EvaluationLogger isolated SQLite CRUD
        el = EvaluationLogger(Path(td) / "qa_eval.db")
        eid = el.log_evaluation("Ridge_v3", "ridge_v3", "qa_v1", "long_jump", "ATH_001", "T1", 6.25, actual_measurement=6.50, is_verified_ground_truth=True)
        rows = el.list_evaluations(sport="long_jump", limit=10)
        el_ok = len(rows) == 1 and abs(rows[0]["abs_error"] - 0.25) < 1e-6 and rows[0]["is_verified_ground_truth"] == 1
        del el
        import gc; gc.collect()
        db_report["tests"].append({"test": "evaluation_logger_insert_read_error_calc", "status": "PASS" if el_ok else "FAIL"})
        db_report["crud_total_ms"] = round(query_ms, 2)

    return db_report


def run_phase15_performance():
    proc = psutil.Process(os.getpid())
    rng = np.random.default_rng(7)
    poses = rng.uniform(-0.8, 0.8, size=(30, dl_config.NUM_JOINTS, 3)).tolist()

    mem_start = proc.memory_info().rss / (1024 * 1024)
    cpu_before = proc.cpu_times()

    # 1. FastAPI repeated /predict latency (25 calls)
    lat_pred = []
    with TestClient(fastapi_module.app, raise_server_exceptions=False) as fc:
        _ = fc.post("/predict", json={"poses": poses, "fps": 30.0})  # warmup
        for _ in range(25):
            t0 = time.perf_counter()
            r = fc.post("/predict", json={"poses": poses, "fps": 30.0})
            assert r.status_code == 200
            lat_pred.append((time.perf_counter() - t0) * 1000.0)

    # 2. Flask GET /api/v1/overview/stats & /models/info (20 calls each) + concurrent reads
    c = flask_module.app.test_client()
    lat_flask_stats = []
    for _ in range(20):
        t0 = time.perf_counter()
        r = c.get("/api/v1/overview/stats")
        assert r.status_code == 200
        lat_flask_stats.append((time.perf_counter() - t0) * 1000.0)

    # Concurrent GET /health stress (16 threads x 2)
    def hit_health(_):
        return flask_module.app.test_client().get("/health").status_code

    with ThreadPoolExecutor(max_workers=8) as ex:
        codes = list(ex.map(hit_health, range(16)))
    conc_ok = all(code == 200 for code in codes)

    mem_end = proc.memory_info().rss / (1024 * 1024)
    cpu_after = proc.cpu_times()

    return {
        "fastapi_predict_25_calls_ms": {
            "min": round(min(lat_pred), 2),
            "p50": round(float(np.percentile(lat_pred, 50)), 2),
            "p95": round(float(np.percentile(lat_pred, 95)), 2),
            "max": round(max(lat_pred), 2),
        },
        "flask_db_overview_20_calls_ms": {
            "min": round(min(lat_flask_stats), 2),
            "p50": round(float(np.percentile(lat_flask_stats, 50)), 2),
            "p95": round(float(np.percentile(lat_flask_stats, 95)), 2),
            "max": round(max(lat_flask_stats), 2),
        },
        "concurrent_flask_health_16x": "PASS" if conc_ok else f"FAIL ({codes})",
        "rss_memory_start_mb": round(mem_start, 2),
        "rss_memory_end_mb": round(mem_end, 2),
        "rss_memory_delta_mb": round(mem_end - mem_start, 2),
        "cpu_user_delta_sec": round(cpu_after.user - cpu_before.user, 3),
        "cpu_system_delta_sec": round(cpu_after.system - cpu_before.system, 3),
    }


def main():
    out = {
        "phase11_and_14d_endpoints": run_phase11_endpoints(),
        "phase12_isolated_database": run_phase12_isolated_db(),
        "phase15_performance_stability": run_phase15_performance(),
    }
    out_file = LOG_DIR / "qa_phase11_to_15_results.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_file}")
    for bucket in ["fastapi", "flask"]:
        fails = [x for x in out["phase11_and_14d_endpoints"][bucket] if x["status"] != "PASS"]
        print(f"  {bucket}: {len(out['phase11_and_14d_endpoints'][bucket])} checks, failures={len(fails)}")
        for f in fails:
            print("    FAIL:", f)
    print("  DB tests:", [(t["test"], t["status"]) for t in out["phase12_isolated_database"]["tests"]])
    print("  Perf:", out["phase15_performance_stability"])


if __name__ == "__main__":
    main()

