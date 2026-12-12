"""
Database module for Sports Biomechanics AI.
Provides SQLAlchemy connection engine, models, and session management.
"""
from src.database.connection import get_db, init_db, engine, SessionLocal
from src.database.models import (
    Base, User, AthleteProfile, Assessment,
    BiomechanicalMetrics, AssessmentReport, ModelVersion
)

__all__ = [
    "get_db",
    "init_db",
    "engine",
    "SessionLocal",
    "Base",
    "User",
    "AthleteProfile",
    "Assessment",
    "BiomechanicalMetrics",
    "AssessmentReport",
    "ModelVersion",
]
