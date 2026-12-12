"""
Comprehensive integration tests for the API layer:
1. Flask REST API (app.py) - client endpoints, validations, error responses.
2. FastAPI DL Server (src/pipeline/api.py) - health, predict validation, inference.
"""
import io
import json
import numpy as np
import pytest
from starlette.testclient import TestClient

# Import Flask app
from app import app as flask_app

# Import FastAPI app
from src.pipeline.api import app as fastapi_app
import src.pipeline.api as fastapi_module
from src.pipeline.model import AthletePerformanceNet
from src.pipeline import config


# ══════════════════════════════════════════════════════════════════════════════
# 1. Flask API Tests
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def flask_client():
    """Create Flask test client."""
    flask_app.config['TESTING'] = True
    with flask_app.test_client() as client:
        yield client


class TestFlaskEndpoints:
    def test_root_documentation(self, flask_client):
        """GET / returns API documentation and supported endpoints."""
        response = flask_client.get('/')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['service'] == 'Sports Biomechanics AI Pipeline'
        assert 'endpoints' in data
        assert '/analyze' in data['endpoints']
        assert 'long_jump' in data['supported_sports']
        assert 'high_jump' in data['supported_sports']

    def test_health_check(self, flask_client):
        """GET /health returns healthy status."""
        response = flask_client.get('/health')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['status'] == 'healthy'
        assert data['service'] == 'Sports Biomechanics AI'
        assert 'timestamp' in data

    def test_models_info(self, flask_client):
        """GET /models/info returns available model information."""
        response = flask_client.get('/models/info')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert 'models' in data
        assert 'count' in data
        assert isinstance(data['models'], list)

    def test_analyze_missing_video(self, flask_client):
        """POST /analyze returns 400 when video is missing."""
        response = flask_client.post('/analyze', data={'sport': 'long_jump'})
        assert response.status_code == 400
        data = json.loads(response.data)
        assert 'error' in data
        assert 'video' in data['error'].lower()

    def test_analyze_missing_sport(self, flask_client):
        """POST /analyze returns 400 when sport is missing."""
        dummy_video = (io.BytesIO(b"fake mp4 content"), 'test.mp4')
        response = flask_client.post(
            '/analyze',
            data={'video': dummy_video},
            content_type='multipart/form-data'
        )
        assert response.status_code == 400
        data = json.loads(response.data)
        assert 'error' in data
        assert 'sport' in data['error'].lower()

    def test_analyze_invalid_sport(self, flask_client):
        """POST /analyze returns 400 for unsupported sports."""
        dummy_video = (io.BytesIO(b"fake mp4 content"), 'test.mp4')
        response = flask_client.post(
            '/analyze',
            data={'video': dummy_video, 'sport': 'pole_vault'},
            content_type='multipart/form-data'
        )
        assert response.status_code == 400
        data = json.loads(response.data)
        assert 'error' in data
        assert 'invalid sport' in data['error'].lower()

    def test_analyze_invalid_file_extension(self, flask_client):
        """POST /analyze rejects disallowed file extensions."""
        dummy_file = (io.BytesIO(b"not a video"), 'test.txt')
        response = flask_client.post(
            '/analyze',
            data={'video': dummy_file, 'sport': 'long_jump'},
            content_type='multipart/form-data'
        )
        assert response.status_code == 400
        data = json.loads(response.data)
        assert 'invalid file type' in data['error'].lower()

    def test_train_invalid_sport(self, flask_client):
        """POST /train returns 400 when given an invalid sport."""
        response = flask_client.post(
            '/train',
            json={'sport': 'cricket', 'model_type': 'xgboost'}
        )
        assert response.status_code == 400
        data = json.loads(response.data)
        assert 'invalid sport' in data['error'].lower()

    def test_serve_output_not_found(self, flask_client):
        """GET /output/<nonexistent> returns 404."""
        response = flask_client.get('/output/nonexistent_artifact_xyz123.png')
        assert response.status_code == 404
        data = json.loads(response.data)
        assert 'error' in data

    def test_auth_and_profile_flow(self, flask_client):
        """Test full user registration, login, profile update, and assessment history."""
        import uuid
        unique_email = f"user_{uuid.uuid4().hex[:8]}@jump.com"

        # 1. Register
        reg_payload = {
            "email": unique_email,
            "password": "securepassword123",
            "role": "athlete"
        }
        res_reg = flask_client.post('/api/v1/auth/register', json=reg_payload)
        assert res_reg.status_code == 201
        reg_data = json.loads(res_reg.data)
        assert "access_token" in reg_data
        token = reg_data["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # 2. Duplicate registration returns 409
        res_dup = flask_client.post('/api/v1/auth/register', json=reg_payload)
        assert res_dup.status_code == 409

        # 3. Login
        res_login = flask_client.post('/api/v1/auth/login', json={
            "email": unique_email,
            "password": "securepassword123"
        })
        assert res_login.status_code == 200

        # 4. Get Current User /me
        res_me = flask_client.get('/api/v1/auth/me', headers=headers)
        assert res_me.status_code == 200
        assert json.loads(res_me.data)["user"]["email"] == unique_email

        # 5. Create / Update Profile
        res_prof = flask_client.post('/api/v1/athletes/profile', headers=headers, json={
            "full_name": "Taylor Jump",
            "sport_preference": "long_jump",
            "height_cm": 182.5,
            "weight_kg": 75.0,
            "experience_level": "advanced"
        })
        assert res_prof.status_code == 200
        assert json.loads(res_prof.data)["profile"]["full_name"] == "Taylor Jump"

        # 6. Get Assessment History
        res_hist = flask_client.get('/api/v1/assessments/history', headers=headers)
        assert res_hist.status_code == 200
        assert "assessments" in json.loads(res_hist.data)

    def test_overview_stats_endpoint(self, flask_client):
        """GET /api/v1/overview/stats returns database counts and metrics."""
        response = flask_client.get('/api/v1/overview/stats')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert "total_athletes" in data
        assert "total_sessions" in data
        assert "active_monitored" in data
        assert "total_assessments" in data
        assert "avg_technique_score" in data
        assert "recent_sessions" in data

    def test_athletes_and_sessions_endpoints(self, flask_client):
        """POST and GET /api/v1/athletes and /api/v1/sessions."""
        import uuid
        name = f"Athlete_{uuid.uuid4().hex[:6]}"
        res_create_ath = flask_client.post('/api/v1/athletes', json={
            "full_name": name,
            "sport_preference": "long_jump",
            "height_cm": 180,
            "weight_kg": 72,
            "experience_level": "advanced"
        })
        assert res_create_ath.status_code == 201
        ath_data = json.loads(res_create_ath.data)["athlete"]
        athlete_id = ath_data["id"]

        # List athletes
        res_list = flask_client.get('/api/v1/athletes')
        assert res_list.status_code == 200
        assert any(a["id"] == athlete_id for a in json.loads(res_list.data)["athletes"])

        # Create session
        res_create_sess = flask_client.post('/api/v1/sessions', json={
            "session_name": "Test Track Session",
            "sport": "long_jump",
            "athlete_id": athlete_id,
            "duration_seconds": 45.2,
            "summary_metrics": {"rep_count": 5}
        })
        assert res_create_sess.status_code == 201
        sess_data = json.loads(res_create_sess.data)["session"]
        assert sess_data["athlete_id"] == athlete_id
        assert sess_data["duration_seconds"] == 45.2

        # List sessions
        res_get_sess = flask_client.get(f'/api/v1/sessions?athlete_id={athlete_id}')
        assert res_get_sess.status_code == 200
        assert len(json.loads(res_get_sess.data)["sessions"]) >= 1

    def test_session_video_upload(self, flask_client):
        """POST /api/v1/sessions/upload accepts webm video blob and stores it."""
        import io
        fake_video = (io.BytesIO(b"fake webm video bytes 123"), 'recording.webm')
        res = flask_client.post(
            '/api/v1/sessions/upload',
            data={'video': fake_video},
            content_type='multipart/form-data'
        )
        assert res.status_code == 200
        data = json.loads(res.data)
        assert data["status"] == "success"
        assert "filename" in data
        assert data["filename"].endswith(".webm")
        assert "url" in data


# ══════════════════════════════════════════════════════════════════════════════
# 2. FastAPI Pipeline Server Tests
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def fast_client():
    """Create FastAPI test client with loaded model."""
    # Ensure model is initialized
    if fastapi_module._model is None:
        fastapi_module._model = AthletePerformanceNet()
        fastapi_module._model.eval()
        fastapi_module._device = "cpu"
    client = TestClient(fastapi_app)
    return client


class TestFastAPIEndpoints:
    def test_fastapi_health(self, fast_client):
        """GET /health returns server & model status."""
        response = fast_client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["ok", "no_model"]
        assert "device" in data
        assert "model_parameters" in data

    def test_fastapi_predict_invalid_shape(self, fast_client):
        """POST /predict rejects poses with incorrect joint dimension."""
        bad_poses = [[[0.0, 0.0, 0.0]]]  # (1, 1, 3) instead of (T, 17, 3)
        response = fast_client.post(
            "/predict",
            json={"poses": bad_poses, "fps": 30.0}
        )
        assert response.status_code == 400
        assert "Expected shape" in response.json()["detail"]

    def test_fastapi_predict_valid_synthetic_sequence(self, fast_client):
        """POST /predict with valid synthetic (T, 17, 3) sequence returns metrics."""
        np.random.seed(42)
        # Create synthetic valid pose sequence of 40 frames, 17 joints, 3 coords
        poses = np.random.randn(40, config.NUM_JOINTS, 3).astype(np.float32).tolist()

        response = fast_client.post(
            "/predict",
            json={"poses": poses, "fps": 30.0, "athlete_id": "test_athlete_1"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "distance" in data
        assert "speed" in data
        assert "angle" in data
        assert "performance_score" in data
        assert "components" in data

    def test_fastapi_analyze_batch(self, fast_client):
        """POST /analyze handles multiple athletes and produces ranking."""
        np.random.seed(42)
        poses_1 = np.random.randn(35, config.NUM_JOINTS, 3).astype(np.float32).tolist()
        poses_2 = np.random.randn(35, config.NUM_JOINTS, 3).astype(np.float32).tolist()

        batch_payload = {
            "athletes": [
                {"athlete_id": "ath_1", "poses": poses_1, "fps": 30.0},
                {"athlete_id": "ath_2", "poses": poses_2, "fps": 30.0}
            ]
        }
        response = fast_client.post("/analyze", json=batch_payload)
        assert response.status_code == 200
        data = response.json()
        assert data["n_athletes"] == 2
        assert len(data["rankings"]) == 2
        # Verify ranking order
        assert data["rankings"][0]["rank"] == 1
        assert data["rankings"][1]["rank"] == 2
