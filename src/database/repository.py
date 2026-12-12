"""
Data access repository for Users, Athlete Profiles, Assessments, and Reports.
"""
from datetime import datetime
from typing import Optional, List, Dict, Any
from sqlalchemy.orm import Session

from src.database.models import (
    User, AthleteProfile, Assessment,
    BiomechanicalMetrics, AssessmentReport, ModelVersion, TrainingSession
)
from src.database.auth import hash_password, verify_password


class Repository:
    """Encapsulates database operations for Sports Biomechanics AI."""

    @staticmethod
    def create_user(db: Session, email: str, password: str, role: str = "athlete") -> User:
        """Register a new user account."""
        hashed = hash_password(password)
        user = User(email=email.lower().strip(), hashed_password=hashed, role=role)
        db.add(user)
        db.commit()
        db.refresh(user)
        return user

    @staticmethod
    def get_user_by_email(db: Session, email: str) -> Optional[User]:
        """Fetch user by unique email."""
        return db.query(User).filter(User.email == email.lower().strip()).first()

    @staticmethod
    def get_user_by_id(db: Session, user_id: str) -> Optional[User]:
        """Fetch user by ID."""
        return db.query(User).filter(User.id == user_id).first()

    @staticmethod
    def authenticate_user(db: Session, email: str, password: str) -> Optional[User]:
        """Verify credentials and return user if valid."""
        user = Repository.get_user_by_email(db, email)
        if not user or not user.is_active:
            return None
        if not verify_password(password, user.hashed_password):
            return None
        return user

    @staticmethod
    def create_or_update_profile(
        db: Session,
        user_id: str,
        full_name: str,
        sport_preference: str = "long_jump",
        height_cm: Optional[float] = None,
        weight_kg: Optional[float] = None,
        experience_level: str = "intermediate"
    ) -> AthleteProfile:
        """Create or update an athlete profile."""
        profile = db.query(AthleteProfile).filter(AthleteProfile.user_id == user_id).first()
        if profile:
            profile.full_name = full_name
            profile.sport_preference = sport_preference
            profile.height_cm = height_cm
            profile.weight_kg = weight_kg
            profile.experience_level = experience_level
        else:
            profile = AthleteProfile(
                user_id=user_id,
                full_name=full_name,
                sport_preference=sport_preference,
                height_cm=height_cm,
                weight_kg=weight_kg,
                experience_level=experience_level
            )
            db.add(profile)

        db.commit()
        db.refresh(profile)
        return profile

    @staticmethod
    def get_profile_by_user_id(db: Session, user_id: str) -> Optional[AthleteProfile]:
        """Get profile for a user ID."""
        return db.query(AthleteProfile).filter(AthleteProfile.user_id == user_id).first()

    @staticmethod
    def create_assessment(
        db: Session,
        sport: str,
        athlete_id: Optional[str] = None,
        video_filename: Optional[str] = None,
        status: str = "pending"
    ) -> Assessment:
        """Create a new assessment record."""
        assessment = Assessment(
            sport=sport,
            athlete_id=athlete_id,
            video_filename=video_filename,
            status=status,
            submitted_at=datetime.utcnow()
        )
        db.add(assessment)
        db.commit()
        db.refresh(assessment)
        return assessment

    @staticmethod
    def record_assessment_results(
        db: Session,
        assessment_id: str,
        metrics_data: Dict[str, Any],
        report_data: Dict[str, Any],
        status: str = "completed"
    ) -> Optional[Assessment]:
        """Persist biomechanical metrics, report feedback, and update assessment status."""
        assessment = db.query(Assessment).filter(Assessment.id == assessment_id).first()
        if not assessment:
            return None

        assessment.status = status
        assessment.completed_at = datetime.utcnow()

        # Add or update metrics
        metrics = BiomechanicalMetrics(
            assessment_id=assessment_id,
            approach_speed=metrics_data.get("approach_speed") or metrics_data.get("horizontal_velocity"),
            takeoff_angle=metrics_data.get("takeoff_angle"),
            jump_height=metrics_data.get("jump_height") or metrics_data.get("com_max_height") or metrics_data.get("com_peak_height"),
            jump_distance=metrics_data.get("jump_distance") or metrics_data.get("predicted_distance"),
            air_time=metrics_data.get("air_time") or metrics_data.get("flight_time"),
            knee_angle=metrics_data.get("knee_angle") or metrics_data.get("knee_power_index"),
            torso_angle=metrics_data.get("torso_angle") or metrics_data.get("arch_angle"),
            symmetry_score=metrics_data.get("symmetry_score") or metrics_data.get("landing_stability"),
            technique_score=float(metrics_data.get("technique_score", metrics_data.get("normalized_score", 0.0))),
            technique_grade=str(metrics_data.get("technique_grade", metrics_data.get("grade", "N/A")))
        )
        db.add(metrics)

        # Add report
        report = AssessmentReport(
            assessment_id=assessment_id,
            report_json=report_data,
            strengths=report_data.get("strengths", []),
            weaknesses=report_data.get("weaknesses", report_data.get("improvements", [])),
            recommendations=report_data.get("recommendations", [])
        )
        db.add(report)

        db.commit()
        db.refresh(assessment)
        return assessment

    @staticmethod
    def get_assessment_by_id(db: Session, assessment_id: str) -> Optional[Assessment]:
        """Fetch assessment with related metrics and report."""
        return db.query(Assessment).filter(Assessment.id == assessment_id).first()

    @staticmethod
    def get_assessment_history(
        db: Session,
        athlete_id: Optional[str] = None,
        sport: Optional[str] = None,
        limit: int = 50
    ) -> List[Assessment]:
        """Retrieve chronological history of completed assessments."""
        query = db.query(Assessment)
        if athlete_id:
            query = query.filter(Assessment.athlete_id == athlete_id)
        if sport:
            query = query.filter(Assessment.sport == sport)

        return query.order_by(Assessment.submitted_at.desc()).limit(limit).all()

    @staticmethod
    def create_session(
        db: Session,
        session_name: str,
        sport: str = "long_jump",
        athlete_id: Optional[str] = None,
        duration_seconds: float = 0.0,
        recording_filename: Optional[str] = None,
        summary_metrics: Optional[Dict[str, Any]] = None,
        status: str = "completed"
    ) -> TrainingSession:
        """Create a new live or recorded training session."""
        session = TrainingSession(
            session_name=session_name,
            sport=sport,
            athlete_id=athlete_id,
            duration_seconds=duration_seconds,
            recording_filename=recording_filename,
            summary_metrics=summary_metrics or {},
            status=status,
            created_at=datetime.utcnow()
        )
        db.add(session)
        db.commit()
        db.refresh(session)
        return session

    @staticmethod
    def get_sessions(
        db: Session,
        athlete_id: Optional[str] = None,
        sport: Optional[str] = None,
        limit: int = 50
    ) -> List[TrainingSession]:
        """Fetch list of training sessions."""
        query = db.query(TrainingSession)
        if athlete_id:
            query = query.filter(TrainingSession.athlete_id == athlete_id)
        if sport:
            query = query.filter(TrainingSession.sport == sport)
        return query.order_by(TrainingSession.created_at.desc()).limit(limit).all()

    @staticmethod
    def get_session_by_id(db: Session, session_id: str) -> Optional[TrainingSession]:
        """Fetch a single training session by ID."""
        return db.query(TrainingSession).filter(TrainingSession.id == session_id).first()

    @staticmethod
    def get_all_athletes(db: Session) -> List[AthleteProfile]:
        """Fetch all registered athlete profiles."""
        return db.query(AthleteProfile).order_by(AthleteProfile.created_at.desc()).all()

    @staticmethod
    def create_athlete(
        db: Session,
        full_name: str,
        sport_preference: str = "long_jump",
        height_cm: Optional[float] = None,
        weight_kg: Optional[float] = None,
        experience_level: str = "intermediate",
        user_id: Optional[str] = None
    ) -> AthleteProfile:
        """Create a new athlete profile directly."""
        if not user_id:
            import uuid
            email = f"athlete_{uuid.uuid4().hex[:8]}@biomex.internal"
            user = Repository.create_user(db, email=email, password=uuid.uuid4().hex, role="athlete")
            user_id = user.id

        return Repository.create_or_update_profile(
            db,
            user_id=user_id,
            full_name=full_name,
            sport_preference=sport_preference,
            height_cm=height_cm,
            weight_kg=weight_kg,
            experience_level=experience_level
        )

    @staticmethod
    def get_overview_stats(db: Session) -> Dict[str, Any]:
        """Fetch real system telemetry and counts across athletes, sessions, and assessments."""
        from sqlalchemy import func
        total_athletes = db.query(AthleteProfile).count()
        total_sessions = db.query(TrainingSession).count()
        active_monitored = db.query(TrainingSession).filter(TrainingSession.status == "active").count()
        total_assessments = db.query(Assessment).count()
        completed_assessments = db.query(Assessment).filter(Assessment.status == "completed").count()

        avg_score = db.query(func.avg(BiomechanicalMetrics.technique_score)).scalar()
        avg_score = round(float(avg_score), 1) if avg_score is not None else 0.0

        recent_assessments = db.query(Assessment).order_by(Assessment.submitted_at.desc()).limit(5).all()
        recent_sessions = db.query(TrainingSession).order_by(TrainingSession.created_at.desc()).limit(5).all()

        return {
            "total_athletes": total_athletes,
            "total_sessions": total_sessions,
            "active_monitored": active_monitored,
            "total_assessments": total_assessments,
            "completed_assessments": completed_assessments,
            "avg_technique_score": avg_score,
            "recent_assessments": [a.to_dict() for a in recent_assessments],
            "recent_sessions": [s.to_dict() for s in recent_sessions]
        }

