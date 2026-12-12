"""
Regression tests for concrete bugs uncovered during Phases 1-15 QA audit.
"""

import io
import json
import numpy as np
import pytest
from starlette.testclient import TestClient

from app import app as flask_app
from src.evaluation_logger import EvaluationLogger
from src.feature_engineering import BiomechanicalFeatureExtractor
from src.pipeline.api import app as fastapi_app
from src.pipeline import config as dl_config
from src.pipeline.preprocessing import preprocess_pipeline
from src.utils import calculate_angle, get_center_of_mass
import src.visualization  # noqa: F401
import matplotlib


def _make_frame(fid, shoulder_l=None, shoulder_r=None):
    lms = [
        {"id": 23, "name": "left_hip", "x": 0.4, "y": 0.5, "z": 0.0, "visibility": 0.99},
        {"id": 24, "name": "right_hip", "x": 0.44, "y": 0.5, "z": 0.0, "visibility": 0.99},
        {"id": 25, "name": "left_knee", "x": 0.42, "y": 0.7, "z": 0.0, "visibility": 0.99},
        {"id": 27, "name": "left_ankle", "x": 0.42, "y": 0.9, "z": 0.0, "visibility": 0.99},
    ]
    if shoulder_l is not None:
        lms.append({"id": 11, "name": "left_shoulder", "x": shoulder_l[0], "y": shoulder_l[1], "z": shoulder_l[2], "visibility": 0.99})
    if shoulder_r is not None:
        lms.append({"id": 12, "name": "right_shoulder", "x": shoulder_r[0], "y": shoulder_r[1], "z": shoulder_r[2], "visibility": 0.99})
    return {"frame_id": fid, "timestamp": fid / 30.0, "landmarks": lms, "avg_visibility": 0.99}


def test_calculate_angle_collinear_exact_180():
    ang = calculate_angle(np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    assert abs(ang - 180.0) < 1e-6
    assert calculate_angle(np.zeros(3), np.zeros(3), np.array([1.0, 0.0, 0.0])) == 0.0


def test_get_center_of_mass_ignores_none_landmarks():
    com = get_center_of_mass({
        "left_hip": np.array([0.2, 0.5, 0.0]),
        "right_hip": np.array([0.4, 0.5, 0.0]),
        "left_shoulder": None,
        "right_shoulder": None,
    })
    np.testing.assert_allclose(com, np.array([0.3, 0.5, 0.0]))


def test_feature_extractor_missing_shoulders_safe():
    fe = BiomechanicalFeatureExtractor(fps=30.0)
    seq_lj = [_make_frame(i, shoulder_l=None, shoulder_r=None) for i in range(10)]
    lj = fe.extract_long_jump_features(seq_lj)
    assert lj.shape == (6,) and not np.isnan(lj).any()

    seq_hj = [_make_frame(i, shoulder_l=[0.4, 0.3, 0.0], shoulder_r=None) for i in range(10)]
    hj = fe.extract_high_jump_features(seq_hj)
    assert hj.shape == (6,) and not np.isnan(hj).any()


def test_feature_extractor_invalid_fps_raises():
    with pytest.raises(ValueError):
        BiomechanicalFeatureExtractor(fps=0.0)
    with pytest.raises(ValueError):
        BiomechanicalFeatureExtractor(fps=-10.0)


def test_fastapi_zero_fps_validation():
    poses = np.zeros((10, dl_config.NUM_JOINTS, 3), dtype=np.float32).tolist()
    with TestClient(fastapi_app) as client:
        res = client.post("/predict", json={"poses": poses, "fps": 0.0})
        assert res.status_code == 422

    with pytest.raises(ValueError):
        preprocess_pipeline(np.zeros((10, dl_config.NUM_JOINTS, 3), dtype=np.float32), fps=0.0)


def test_flask_corrupt_and_empty_video_return_400():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        for fname, payload in [("corrupt.mp4", b"NOT_VALID_BYTES"), ("empty.mp4", b"")]:
            res = client.post(
                "/analyze",
                data={"sport": "long_jump", "video": (io.BytesIO(payload), fname)},
                content_type="multipart/form-data",
            )
            assert res.status_code == 400
            body = json.loads(res.data)
            assert "error" in body
            assert "C:\\" not in body["error"]


def test_evaluation_logger_closes_sqlite_handle(tmp_path):
    db_file = tmp_path / "handle_check.db"
    el = EvaluationLogger(db_file)
    el.log_evaluation("Ridge_v3", "ridge_v3", "test", "long_jump", "ATH_1", "T1", 6.5)
    rows = el.list_evaluations()
    assert len(rows) == 1
    # Must unlink cleanly on Windows without PermissionError
    db_file.unlink()
    assert not db_file.exists()


def test_visualization_uses_non_gui_agg_backend():
    assert "agg" in matplotlib.get_backend().lower()

