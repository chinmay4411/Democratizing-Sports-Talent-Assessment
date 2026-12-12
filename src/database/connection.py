"""
Database connection and session management for Sports Biomechanics AI.
Supports PostgreSQL (production) and SQLite (zero-config local dev & testing).
"""
import os
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

try:
    from src.logger import get_logger
except ImportError:
    import logging
    get_logger = logging.getLogger

logger = get_logger(__name__)

# Base path for database storage
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_SQLITE_URL = f"sqlite:///{DATA_DIR / 'sports_ai.db'}"
DATABASE_URL = os.environ.get("DATABASE_URL", DEFAULT_SQLITE_URL)

# Configure engine arguments
connect_args = {}
if DATABASE_URL.startswith("sqlite"):
    connect_args["check_same_thread"] = False

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    echo=os.environ.get("SQL_ECHO", "false").lower() == "true",
    future=True
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def init_db():
    """Create all registered database tables."""
    # Import models to ensure they are registered with Base metadata
    import src.database.models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    logger.info(f"Database initialized: {DATABASE_URL}")


def get_db():
    """FastAPI & Flask database session dependency."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
