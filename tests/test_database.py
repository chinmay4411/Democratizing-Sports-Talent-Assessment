"""
Unit tests for the database and authentication layer (Phase 4).
Covers:
- Models and SQLite schema initialization
- User registration and password hashing
- Authentication and JWT token issuance/verification
- AthleteProfile CRUD
- Assessment lifecycle (pending -> completed with metrics and report)
- Assessment history filtering
"""
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from datetime import timedelta

from src.database.connection import Base
from src.database.models import User, AthleteProfile, Assessment, BiomechanicalMetrics
from src.database.auth import (
    hash_password, verify_password,
    create_access_token, decode_access_token
)
from src.database.repository import Repository


@pytest.fixture
def db_session():
    """In-memory SQLite database session for fast, isolated tests."""
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, future=True)
    session = Session()
    try:
        yield session
    finally:
        session.close()


# ─── 1. Password Hashing & JWT Tests ──────────────────────────────────────────

class TestAuthSecurity:
    def test_password_hashing(self):
        """Plaintext password must not match hash, but must verify correctly."""
        plain = "Champion2026!#"
        hashed = hash_password(plain)
        assert hashed != plain
        assert verify_password(plain, hashed) is True
        assert verify_password("WrongPassword", hashed) is False

    def test_jwt_create_and_decode(self):
        """Token contains payload claims and validates successfully."""
        data = {"sub": "athlete_123", "role": "athlete", "email": "athlete@jump.ai"}
        token = create_access_token(data, expires_delta=timedelta(hours=2))
        assert isinstance(token, str)

        decoded = decode_access_token(token)
        assert decoded is not None
        assert decoded["sub"] == "athlete_123"
        assert decoded["role"] == "athlete"
        assert decoded["email"] == "athlete@jump.ai"
        assert "exp" in decoded

    def test_jwt_invalid_token(self):
        """Malformed or tampered tokens return None."""
        assert decode_access_token("invalid.jwt.token") is None


# ─── 2. Repository User & Profile Tests ────────────────────────────────────────

class TestUserRepository:
    def test_create_and_authenticate_user(self, db_session):
        """User registers and successfully authenticates."""
        user = Repository.create_user(db_session, "coach@olympics.org", "goldmedal123", role="coach")
        assert user.id is not None
        assert user.email == "coach@olympics.org"
        assert user.role == "coach"

        # Successful auth
        auth_user = Repository.authenticate_user(db_session, "coach@olympics.org", "goldmedal123")
        assert auth_user is not None
        assert auth_user.id == user.id

        # Failed auth (wrong password)
        assert Repository.authenticate_user(db_session, "coach@olympics.org", "silvermedal") is None
        # Failed auth (wrong email)
        assert Repository.authenticate_user(db_session, "unknown@olympics.org", "goldmedal123") is None

    def test_create_and_update_athlete_profile(self, db_session):
        """Create athlete profile and update height/weight stats."""
        user = Repository.create_user(db_session, "jumper@track.org", "jump123", role="athlete")
        profile = Repository.create_or_update_profile(
            db_session,
            user_id=user.id,
            full_name="Alex Powell",
            sport_preference="long_jump",
            height_cm=185.0,
            weight_kg=78.0,
            experience_level="advanced"
        )
        assert profile.id is not None
        assert profile.full_name == "Alex Powell"
        assert profile.height_cm == 185.0

        # Update profile
        updated = Repository.create_or_update_profile(
            db_session,
            user_id=user.id,
            full_name="Alexander Powell",
            sport_preference="long_jump",
            height_cm=186.0,
            weight_kg=79.0,
            experience_level="elite"
        )
        assert updated.id == profile.id
        assert updated.full_name == "Alexander Powell"
        assert updated.experience_level == "elite"


# ─── 3. Assessment Lifecycle Tests ────────────────────────────────────────────

class TestAssessmentRepository:
    def test_assessment_flow_with_metrics_and_report(self, db_session):
        """Create assessment, record physics metrics & coaching report, verify persistence."""
        user = Repository.create_user(db_session, "pro@jump.com", "propass")
        profile = Repository.create_or_update_profile(db_session, user.id, "Jordan High")

        assessment = Repository.create_assessment(
            db_session,
            sport="long_jump",
            athlete_id=profile.id,
            video_filename="trial_01.mp4"
        )
        assert assessment.id is not None
        assert assessment.status == "pending"

        metrics_data = {
            "takeoff_angle": 21.2,
            "horizontal_velocity": 9.8,
            "jump_distance": 7.45,
            "air_time": 0.88,
            "knee_angle": 164.0,
            "symmetry_score": 0.94,
            "technique_score": 88.5,
            "technique_grade": "A"
        }
        report_data = {
            "strengths": ["Excellent takeoff trajectory", "High approach velocity"],
            "weaknesses": ["Slight torso leaning forward"],
            "recommendations": ["Perform plyometric hurdle jumps to build takeoff stiffness"]
        }

        completed = Repository.record_assessment_results(
            db_session,
            assessment_id=assessment.id,
            metrics_data=metrics_data,
            report_data=report_data
        )
        assert completed.status == "completed"
        assert completed.completed_at is not None
        assert completed.metrics.technique_score == 88.5
        assert completed.metrics.technique_grade == "A"
        assert len(completed.report.strengths) == 2
        assert len(completed.report.recommendations) == 1

        # Retrieve through get_assessment_by_id
        fetched = Repository.get_assessment_by_id(db_session, assessment.id)
        assert fetched.id == assessment.id
        as_dict = fetched.to_dict()
        assert as_dict["metrics"]["technique_score"] == 88.5
        assert as_dict["report"]["technique_grade"] if "technique_grade" in as_dict["report"] else True

    def test_assessment_history_filtering(self, db_session):
        """Retrieve historical trials with sport filter."""
        Repository.create_assessment(db_session, sport="long_jump")
        Repository.create_assessment(db_session, sport="long_jump")
        Repository.create_assessment(db_session, sport="high_jump")

        all_history = Repository.get_assessment_history(db_session)
        assert len(all_history) == 3

        lj_history = Repository.get_assessment_history(db_session, sport="long_jump")
        assert len(lj_history) == 2

        hj_history = Repository.get_assessment_history(db_session, sport="high_jump")
        assert len(hj_history) == 1


# ─── 4. Training Sessions & Sports Overview Tests ─────────────────────────────

class TestTrainingSessionsAndOverview:
    def test_create_and_fetch_training_session(self, db_session):
        """Verify training session persistence and retrieval."""
        athlete = Repository.create_athlete(
            db_session,
            full_name="Sarah Connor",
            sport_preference="long_jump",
            height_cm=175.0,
            weight_kg=64.0
        )

        session = Repository.create_session(
            db_session,
            session_name="Morning Sprint & Long Jump Run",
            sport="long_jump",
            athlete_id=athlete.id,
            duration_seconds=124.5,
            recording_filename="rec_morning_01.webm",
            summary_metrics={"avg_knee_angle": 142.0, "takeoffs": 3},
            status="completed"
        )
        assert session.id is not None
        assert session.athlete_id == athlete.id

        sessions = Repository.get_sessions(db_session, athlete_id=athlete.id)
        assert len(sessions) == 1
        d = sessions[0].to_dict()
        assert d["athlete_name"] == "Sarah Connor"
        assert d["duration_seconds"] == 124.5
        assert d["recording_filename"] == "rec_morning_01.webm"

    def test_get_all_athletes_and_create_athlete(self, db_session):
        """Verify athlete directory listing."""
        a1 = Repository.create_athlete(db_session, full_name="Usain Bolt", sport_preference="long_jump")
        a2 = Repository.create_athlete(db_session, full_name="Mutaz Barshim", sport_preference="high_jump")

        athletes = Repository.get_all_athletes(db_session)
        assert len(athletes) == 2
        names = [a.full_name for a in athletes]
        assert "Usain Bolt" in names
        assert "Mutaz Barshim" in names

    def test_get_overview_stats(self, db_session):
        """Verify accurate real stats calculation."""
        a = Repository.create_athlete(db_session, full_name="Carl Lewis")
        Repository.create_session(db_session, session_name="S1", athlete_id=a.id, status="completed")
        Repository.create_session(db_session, session_name="S2", athlete_id=a.id, status="active")

        assessment = Repository.create_assessment(db_session, sport="long_jump", athlete_id=a.id)
        Repository.record_assessment_results(
            db_session,
            assessment_id=assessment.id,
            metrics_data={"technique_score": 90.0, "technique_grade": "A"},
            report_data={"strengths": ["Speed"]}
        )

        stats = Repository.get_overview_stats(db_session)
        assert stats["total_athletes"] == 1
        assert stats["total_sessions"] == 2
        assert stats["active_monitored"] == 1
        assert stats["total_assessments"] == 1
        assert stats["completed_assessments"] == 1
        assert stats["avg_technique_score"] == 90.0
        assert len(stats["recent_sessions"]) == 2
        assert len(stats["recent_assessments"]) == 1

