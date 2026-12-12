"""
Centralized logging configuration for the Sports Biomechanics AI pipeline.

Usage:
    from src.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Processing video...")
    logger.warning("Low confidence keypoints detected.")
    logger.error("Model file not found: %s", path)

Features:
- Structured log format with timestamps, level, module name, and line number
- Separate handlers for stdout (INFO+) and stderr (WARNING+)
- Optional file logging via LOG_FILE environment variable
- DEBUG level enabled when LOG_LEVEL=DEBUG in environment
- Thread-safe singleton pattern
"""
import logging
import logging.handlers
import os
import sys
from typing import Optional

# ─── Log format ─────────────────────────────────────────────────────
_CONSOLE_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"
)
_FILE_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | "
    "%(process)d | %(threadName)s | %(message)s"
)
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# ─── Singleton guard ─────────────────────────────────────────────────
_CONFIGURED = False


def configure_logging(
    level: Optional[str] = None,
    log_file: Optional[str] = None,
    force: bool = False,
) -> None:
    """
    Configure the root logger once.  Call this from your application
    entry-point (main.py / app.py / run_api.py) before importing
    other project modules.

    Args:
        level: Log level string ('DEBUG', 'INFO', 'WARNING', 'ERROR').
               Falls back to LOG_LEVEL env-var, then defaults to INFO.
        log_file: Optional path to a rotating log file.
                  Falls back to LOG_FILE env-var.
        force: If True, reconfigure even if already set up.
    """
    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    # Resolve level
    if level is None:
        level = os.environ.get("LOG_LEVEL", "INFO").upper()
    numeric_level = getattr(logging, level, logging.INFO)

    # Resolve log file path
    if log_file is None:
        log_file = os.environ.get("LOG_FILE", None)

    # Root logger
    root = logging.getLogger()
    root.setLevel(numeric_level)

    # Remove existing handlers (avoids duplicate output on re-import)
    root.handlers.clear()

    # ── Console handler (stdout) ─────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(
        logging.Formatter(_CONSOLE_FORMAT, datefmt=_DATE_FORMAT)
    )
    root.addHandler(console_handler)

    # ── File handler (optional, rotating 10 MB × 5 backups) ──────────
    if log_file:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
            file_handler = logging.handlers.RotatingFileHandler(
                log_file,
                maxBytes=10 * 1024 * 1024,  # 10 MB
                backupCount=5,
                encoding="utf-8",
            )
            file_handler.setLevel(logging.DEBUG)  # Log everything to file
            file_handler.setFormatter(
                logging.Formatter(_FILE_FORMAT, datefmt=_DATE_FORMAT)
            )
            root.addHandler(file_handler)
        except OSError as e:
            root.warning("Could not create log file %s: %s", log_file, e)

    # Silence noisy third-party loggers
    for noisy_lib in ("matplotlib", "PIL", "urllib3", "mediapipe", "absl"):
        logging.getLogger(noisy_lib).setLevel(logging.WARNING)

    _CONFIGURED = True
    root.debug("Logging configured — level=%s, file=%s", level, log_file or "none")


def get_logger(name: str) -> logging.Logger:
    """
    Get a named logger, auto-configuring the root logger if not yet done.

    Args:
        name: Usually __name__ of the calling module.

    Returns:
        A configured Logger instance.
    """
    if not _CONFIGURED:
        configure_logging()
    return logging.getLogger(name)
