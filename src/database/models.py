"""
SQLAlchemy ORM models for Sports Biomechanics AI.
Directly implements Section 9 (Database Schema / ERD) of the System Architecture.
"""
import uuid
from datetime import datetime
from sqlalchemy import (
    Column, String, Float, Boolean, DateTime,
    ForeignKey, Text, JSON
)
from sqlalchemy.orm import relationship

from src.database.connection import Base


def generate_uuid() -> str:
    """Generate string UUID."""
    return str(uuid.uuid4())


class User(Base):
    """User account entity (Athletes, Coaches, Admins)."""
    __tablename__ = "users"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(50), nullable=False, default="athlete")  # athlete, coach, admin
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    profile = relationship("AthleteProfile", back_populates="user", uselist=False, cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "email": self.email,
            "role": self.role,
            "is_active": self.is_active,
            "created_at": self.created_at.isoformat() if self.created_at else None
        }


class AthleteProfile(Base):
    """Athlete demographic and athletic baseline profile."""
    __tablename__ = "athlete_profiles"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, unique=True)
    full_name = Column(String(255), nullable=False)
    sport_preference = Column(String(50), default="long_jump", nullable=False)
    height_cm = Column(Float, nullable=True)
    weight_kg = Column(Float, nullable=True)
    experience_level = Column(String(50), default="intermediate", nullable=False)  # beginner, intermediate, advanced, elite
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    user = relationship("User", back_populates="profile")
    assessments = relationship("Assessment", back_populates="athlete", cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "full_name": self.full_name,
            "sport_preference": self.sport_preference,
            "height_cm": self.height_cm,
            "weight_kg": self.weight_kg,
            "experience_level": self.experience_level,
            "created_at": self.created_at.isoformat() if self.created_at else None
        }


class Assessment(Base):
    """A single jump technique assessment trial."""
    __tablename__ = "assessments"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    athlete_id = Column(String(36), ForeignKey("athlete_profiles.id", ondelete="CASCADE"), nullable=True, index=True)
    sport = Column(String(50), nullable=False)  # long_jump, high_jump
    status = Column(String(50), default="pending", nullable=False)  # pending, processing, completed, failed
    video_filename = Column(String(255), nullable=True)
    keypoints_url = Column(String(255), nullable=True)
    error_message = Column(Text, nullable=True)
    submitted_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime, nullable=True)

    # Relationships
    athlete = relationship("AthleteProfile", back_populates="assessments")
    metrics = relationship("BiomechanicalMetrics", back_populates="assessment", uselist=False, cascade="all, delete-orphan")
    report = relationship("AssessmentReport", back_populates="assessment", uselist=False, cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "athlete_id": self.athlete_id,
            "athlete_name": self.athlete.full_name if self.athlete else None,
            "sport": self.sport,
            "status": self.status,
            "video_filename": self.video_filename,
            "error_message": self.error_message,
            "submitted_at": self.submitted_at.isoformat() if self.submitted_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "metrics": self.metrics.to_dict() if self.metrics else None,
            "report": self.report.to_dict() if self.report else None,
        }


class BiomechanicalMetrics(Base):
    """Calculated physics and biomechanical metrics from keypoint trajectories."""
    __tablename__ = "biomechanical_metrics"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    assessment_id = Column(String(36), ForeignKey("assessments.id", ondelete="CASCADE"), nullable=False, unique=True)
    approach_speed = Column(Float, nullable=True)
    takeoff_angle = Column(Float, nullable=True)
    jump_height = Column(Float, nullable=True)
    jump_distance = Column(Float, nullable=True)
    air_time = Column(Float, nullable=True)
    knee_angle = Column(Float, nullable=True)
    torso_angle = Column(Float, nullable=True)
    symmetry_score = Column(Float, nullable=True)
    technique_score = Column(Float, nullable=False)  # 0 to 100
    technique_grade = Column(String(10), nullable=False)  # A+, A, B, etc.

    assessment = relationship("Assessment", back_populates="metrics")

    def to_dict(self):
        return {
            "id": self.id,
            "assessment_id": self.assessment_id,
            "approach_speed": self.approach_speed,
            "takeoff_angle": self.takeoff_angle,
            "jump_height": self.jump_height,
            "jump_distance": self.jump_distance,
            "air_time": self.air_time,
            "knee_angle": self.knee_angle,
            "torso_angle": self.torso_angle,
            "symmetry_score": self.symmetry_score,
            "technique_score": self.technique_score,
            "technique_grade": self.technique_grade
        }


class AssessmentReport(Base):
    """Personalized feedback report and drill recommendations."""
    __tablename__ = "assessment_reports"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    assessment_id = Column(String(36), ForeignKey("assessments.id", ondelete="CASCADE"), nullable=False, unique=True)
    report_json = Column(JSON, nullable=True)
    strengths = Column(JSON, nullable=True)
    weaknesses = Column(JSON, nullable=True)
    recommendations = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    assessment = relationship("Assessment", back_populates="report")

    def to_dict(self):
        return {
            "id": self.id,
            "assessment_id": self.assessment_id,
            "report_json": self.report_json,
            "strengths": self.strengths or [],
            "weaknesses": self.weaknesses or [],
            "recommendations": self.recommendations or [],
            "created_at": self.created_at.isoformat() if self.created_at else None
        }


class ModelVersion(Base):
    """Tracks deployed machine learning models, weights, and evaluation metrics."""
    __tablename__ = "model_versions"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    version_tag = Column(String(100), nullable=False)
    sport = Column(String(50), nullable=False)
    model_type = Column(String(50), nullable=False)
    test_mae = Column(Float, nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    trained_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self):
        return {
            "id": self.id,
            "version_tag": self.version_tag,
            "sport": self.sport,
            "model_type": self.model_type,
            "test_mae": self.test_mae,
            "is_active": self.is_active,
            "trained_at": self.trained_at.isoformat() if self.trained_at else None
        }


class TrainingSession(Base):
    """A live or recorded sports monitoring and training session."""
    __tablename__ = "training_sessions"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    athlete_id = Column(String(36), ForeignKey("athlete_profiles.id", ondelete="SET NULL"), nullable=True, index=True)
    session_name = Column(String(255), nullable=False)
    sport = Column(String(50), nullable=False, default="long_jump")
    status = Column(String(50), default="completed", nullable=False)  # active, completed, discarded
    duration_seconds = Column(Float, default=0.0, nullable=False)
    recording_filename = Column(String(255), nullable=True)
    summary_metrics = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    athlete = relationship("AthleteProfile", backref="training_sessions")

    def to_dict(self):
        return {
            "id": self.id,
            "athlete_id": self.athlete_id,
            "athlete_name": self.athlete.full_name if self.athlete else "Unassigned Athlete",
            "session_name": self.session_name,
            "sport": self.sport,
            "status": self.status,
            "duration_seconds": round(float(self.duration_seconds or 0.0), 1),
            "recording_filename": self.recording_filename,
            "summary_metrics": self.summary_metrics or {},
            "created_at": self.created_at.isoformat() if self.created_at else None
        }

