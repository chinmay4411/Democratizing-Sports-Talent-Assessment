"""
Step 11: End-to-End Application & API Integration Test Suite.

Tests Flask gateway (app.py), FastAPI server (src/pipeline/api.py), SQLite DB,
optimized model loading, /analyze on real webcam video, /api/v1/evaluations,
and error handling, outputting deliverables/results/e2e_app_test_report.csv.
"""

import io
import json
import os
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\code\sports-biomechanics-ai")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from app import app as flask_app
from fastapi.testclient import TestClient
from src.pipeline.api import app as fastapi_app

RESULTS_CSV = ROOT / "deliverables" / "results" / "e2e_app_test_report.csv"


def main():
    client = flask_app.test_client()
    f_client = TestClient(fastapi_app)
    report = []

    def record(feature, status, detail):
        report.append({"feature": feature, "status": status, "detail": detail})
        print(f"[{status}] {feature}: {detail}")

    # 1. Flask /health
    r = client.get("/health")
    record("Flask /health", "PASS" if r.status_code == 200 else "FAIL", f"HTTP {r.status_code}")

    # 2. Flask /models/info
    r = client.get("/models/info")
    d = r.get_json() or {}
    record("Flask /models/info & Model Loading", "PASS" if r.status_code == 200 and d.get("count", 0) >= 4 else "FAIL",
           f"HTTP {r.status_code}, models={d.get('count', 0)}")

    # 3. Dashboard /app
    r = client.get("/app")
    record("Frontend Dashboard /app", "PASS" if r.status_code == 200 else "FAIL", f"HTTP {r.status_code}")

    # 4. Auth register & login
    email = "e2e_verify@example.com"
    r_reg = client.post("/api/v1/auth/register", json={"email": email, "password": "TestPassword123!", "role": "athlete"})
    r_log = client.post("/api/v1/auth/login", json={"email": email, "password": "TestPassword123!"})
    token = (r_log.get_json() or {}).get("access_token")
    record("Auth & Database User Operations", "PASS" if r_log.status_code == 200 and token else "FAIL",
           f"reg={r_reg.status_code}, login={r_log.status_code}")

    # 5. Error handling (missing video / invalid sport)
    r_err1 = client.post("/analyze", data={"sport": "long_jump"})
    r_err2 = client.post("/analyze", data={"sport": "invalid_sport", "video": (io.BytesIO(b"123"), "test.mp4")})
    record("API Error Handling (400)", "PASS" if r_err1.status_code == 400 and r_err2.status_code == 400 else "FAIL",
           f"no_video={r_err1.status_code}, bad_sport={r_err2.status_code}")

    # 6. Video upload + Pose + Feature Extraction + Long Jump Prediction (/analyze)
    vid_path = ROOT / "uploads" / "20261023_000651_live_recorded.webm"
    if vid_path.exists():
        with open(vid_path, "rb") as f:
            r_lj = client.post("/analyze", data={"sport": "long_jump", "video": (f, "e2e_lj.webm")}, content_type="multipart/form-data")
        lj_json = r_lj.get_json() or {}
        lj_ok = r_lj.status_code == 200 and lj_json.get("status") == "success" and lj_json.get("model_info", {}).get("version") == "optimized_v2"
        record("Video Upload & Long Jump /analyze (Optimized v2)", "PASS" if lj_ok else "FAIL",
               f"HTTP {r_lj.status_code}, pred={lj_json.get('score_details', {}).get('predicted_value')}, ms={lj_json.get('processing_info', {}).get('processing_time_ms')}")

        with open(vid_path, "rb") as f:
            r_hj = client.post("/analyze", data={"sport": "high_jump", "video": (f, "e2e_hj.webm")}, content_type="multipart/form-data")
        hj_json = r_hj.get_json() or {}
        hj_ok = r_hj.status_code == 200 and hj_json.get("status") == "success"
        record("High Jump /analyze (Separate Model)", "PASS" if hj_ok else "FAIL",
               f"HTTP {r_hj.status_code}, pred={hj_json.get('score_details', {}).get('predicted_value')}")
    else:
        record("Video Upload & /analyze", "PARTIAL", "Sample video not found")

    # 7. Evaluation Logger & History
    r_ev_post = client.post("/api/v1/evaluations", json={
        "model_name": "Optimized_StackingEnsemble",
        "model_version": "optimized_v2",
        "dataset_version": "e2e_smoke",
        "sport": "long_jump",
        "anonymized_athlete_id": "ATH_E2E_TEST",
        "trial_id": "TRIAL_01",
        "predicted_measurement": 6.45,
        "actual_measurement": None,
        "is_verified_ground_truth": False,
    })
    r_ev_get = client.get("/api/v1/evaluations?limit=5")
    r_hist = client.get("/api/v1/assessments/history")
    record("Evaluation Logging & Assessment History", "PASS" if r_ev_post.status_code == 201 and r_ev_get.status_code == 200 and r_hist.status_code == 200 else "FAIL",
           f"eval_post={r_ev_post.status_code}, eval_get={r_ev_get.status_code}, history={r_hist.status_code}")

    # 8. FastAPI /health & /evaluations
    rf_h = f_client.get("/health")
    rf_e = f_client.get("/evaluations")
    record("FastAPI /health & /evaluations", "PASS" if rf_h.status_code == 200 and rf_e.status_code == 200 else "FAIL",
           f"health={rf_h.status_code}, evals={rf_e.status_code}")

    pd.DataFrame(report).to_csv(RESULTS_CSV, index=False)


if __name__ == "__main__":
    main()

