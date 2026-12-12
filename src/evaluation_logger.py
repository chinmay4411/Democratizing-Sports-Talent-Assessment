"""
Non-breaking Model Evaluation Logger for Real-World & Benchmark Validation.

Records predictions alongside independently verified ground-truth measurements in a
dedicated SQLite table (`model_evaluations`), keeping predicted outputs strictly
separated from verified ground-truth measurements.
"""

import contextlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "sports_ai.db"


class EvaluationLogger:
    """Stores and queries model evaluation records in SQLite."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_table()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _ensure_table(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS model_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    sport TEXT NOT NULL,
                    anonymized_athlete_id TEXT NOT NULL,
                    trial_id TEXT NOT NULL,
                    predicted_measurement REAL NOT NULL,
                    actual_measurement REAL,
                    prediction_error REAL,
                    abs_error REAL,
                    measurement_unit TEXT NOT NULL DEFAULT 'meters',
                    is_verified_ground_truth INTEGER NOT NULL DEFAULT 0,
                    evaluation_date TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_evaluation(
        self,
        model_name: str,
        model_version: str,
        dataset_version: str,
        sport: str,
        anonymized_athlete_id: str,
        trial_id: str,
        predicted_measurement: float,
        actual_measurement: Optional[float] = None,
        measurement_unit: str = "meters",
        is_verified_ground_truth: bool = False,
    ) -> int:
        error = None
        abs_err = None
        if actual_measurement is not None:
            error = float(predicted_measurement) - float(actual_measurement)
            abs_err = abs(error)

        eval_date = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_evaluations (
                    model_name, model_version, dataset_version, sport,
                    anonymized_athlete_id, trial_id, predicted_measurement,
                    actual_measurement, prediction_error, abs_error,
                    measurement_unit, is_verified_ground_truth, evaluation_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_name,
                    model_version,
                    dataset_version,
                    sport,
                    anonymized_athlete_id,
                    trial_id,
                    float(predicted_measurement),
                    float(actual_measurement) if actual_measurement is not None else None,
                    error,
                    abs_err,
                    measurement_unit,
                    1 if is_verified_ground_truth else 0,
                    eval_date,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_evaluations(self, sport: Optional[str] = None, limit: int = 100) -> List[Dict]:
        query = "SELECT * FROM model_evaluations"
        params: List[object] = []
        if sport:
            query += " WHERE sport = ?"
            params.append(sport)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

