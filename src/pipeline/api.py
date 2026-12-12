"""
FastAPI inference server for the Athlete Performance Prediction pipeline.

Endpoints:
    POST /predict  — Single-sequence prediction
    POST /analyze  — Full analysis with scoring and ranking
    GET  /health   — Health check
"""
import numpy as np
import torch
import json
import logging
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.pipeline import config
from src.pipeline.model import AthletePerformanceNet
from src.pipeline.preprocessing import preprocess_pipeline
from src.pipeline.physics_features import extract_all_features
from src.pipeline.performance import PerformanceCalculator, compute_batch_scores
from src.evaluation_logger import EvaluationLogger

logger = logging.getLogger(__name__)
_eval_logger = EvaluationLogger()

# ─── FastAPI App ─────────────────────────────────────────────────
app = FastAPI(
    title="Athlete Performance Prediction API",
    description="Physics-informed ML system for predicting athlete performance from 3D pose sequences",
    version="1.0.0",
)

# Global model reference (loaded at startup)
_model: Optional[AthletePerformanceNet] = None
_device: str = "cpu"


# ─── Pydantic Schemas ───────────────────────────────────────────

class PoseSequenceInput(BaseModel):
    """Input schema for a single pose sequence."""
    poses: List[List[List[float]]] = Field(
        ..., description="3D pose sequence, shape (T, J, 3)"
    )
    fps: float = Field(default=30.0, gt=0.0, description="Frames per second (must be > 0)")
    athlete_id: Optional[str] = Field(default=None, description="Athlete identifier")


class BatchInput(BaseModel):
    """Input schema for multiple athletes."""
    athletes: List[PoseSequenceInput]


class PredictionOutput(BaseModel):
    """Prediction result for one athlete."""
    distance: float
    speed: float
    angle: float
    score: float
    performance_score: float
    rank: Optional[int] = None
    growth_potential: Optional[str] = None
    growth_potential_index: Optional[float] = None
    components: Optional[dict] = None


# ─── Model Loading ──────────────────────────────────────────────

def load_model():
    """Load trained model from checkpoint."""
    global _model, _device

    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _model = AthletePerformanceNet()

    # Try loading best checkpoint
    for ckpt_path in [config.BEST_CHECKPOINT, config.FINETUNE_CHECKPOINT,
                      config.PRETRAIN_CHECKPOINT]:
        if Path(ckpt_path).exists():
            checkpoint = torch.load(ckpt_path, map_location=_device,
                                     weights_only=False)
            _model.load_state_dict(checkpoint["model_state_dict"])
            logger.info(f"Loaded model from {ckpt_path}")
            break
    else:
        logger.warning("No checkpoint found — model using random weights")

    _model.to(_device)
    _model.eval()


@app.on_event("startup")
async def startup():
    load_model()


# ─── Endpoints ──────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Health check endpoint."""
    model_loaded = _model is not None
    return {
        "status": "ok" if model_loaded else "no_model",
        "device": _device,
        "model_parameters": _model.count_parameters() if model_loaded else 0,
    }


@app.post("/predict", response_model=PredictionOutput)
async def predict(input_data: PoseSequenceInput):
    """
    Predict performance metrics from a single 3D pose sequence.

    Input: JSON with "poses" (TxJx3 array) and optional "fps".
    """
    if _model is None:
        raise HTTPException(503, "Model not loaded")

    try:
        poses = np.array(input_data.poses, dtype=np.float32)
    except Exception:
        raise HTTPException(400, "Invalid poses format. Expected (T, J, 3) array.")

    if poses.ndim != 3 or poses.shape[1] != config.NUM_JOINTS or poses.shape[2] != 3:
        raise HTTPException(
            400,
            f"Expected shape (T, {config.NUM_JOINTS}, 3), got {poses.shape}"
        )

    # Preprocess
    result = preprocess_pipeline(poses, input_data.fps)
    pose_fixed = result["poses"]
    takeoff = result["takeoff_frame"]

    # Physics features
    physics = extract_all_features(result["poses_raw"], input_data.fps, takeoff)

    # Model inference
    with torch.no_grad():
        pose_tensor = torch.from_numpy(
            pose_fixed.reshape(1, config.SEQ_LEN, -1)
        ).float().to(_device)
        physics_tensor = torch.from_numpy(
            physics.reshape(1, -1)
        ).float().to(_device)

        predictions = _model(pose_tensor, physics_tensor)

    dist_val = float(predictions["distance"].cpu().item())
    speed_val = float(predictions["speed"].cpu().item())
    angle_val = float(predictions["angle"].cpu().item())
    score_val = float(predictions["score"].cpu().item())

    # Performance scoring
    calc = PerformanceCalculator()
    perf = calc.compute_score(dist_val, speed_val, angle_val, physics[8])

    return PredictionOutput(
        distance=round(dist_val, 3),
        speed=round(speed_val, 3),
        angle=round(angle_val, 3),
        score=round(score_val, 3),
        performance_score=perf["performance_score"],
        components=perf["components"],
    )


@app.post("/analyze")
async def analyze(input_data: BatchInput):
    """
    Full analysis for multiple athletes: predictions, scores, rankings, growth potential.
    """
    if _model is None:
        raise HTTPException(503, "Model not loaded")

    athletes_data = []

    for ath in input_data.athletes:
        try:
            poses = np.array(ath.poses, dtype=np.float32)
            result = preprocess_pipeline(poses, ath.fps)
            pose_fixed = result["poses"]
            takeoff = result["takeoff_frame"]
            physics = extract_all_features(result["poses_raw"], ath.fps, takeoff)

            with torch.no_grad():
                pose_tensor = torch.from_numpy(
                    pose_fixed.reshape(1, config.SEQ_LEN, -1)
                ).float().to(_device)
                physics_tensor = torch.from_numpy(
                    physics.reshape(1, -1)
                ).float().to(_device)
                predictions = _model(pose_tensor, physics_tensor)

            athletes_data.append({
                "athlete_id": ath.athlete_id or f"athlete_{len(athletes_data)}",
                "distance": float(predictions["distance"].cpu().item()),
                "speed": float(predictions["speed"].cpu().item()),
                "angle": float(predictions["angle"].cpu().item()),
                "accel_efficiency": float(physics[8]),
            })
        except Exception as e:
            logger.warning(f"Failed to process athlete: {e}")

    # Rank all athletes
    calc = PerformanceCalculator()
    ranked = calc.rank_athletes(athletes_data)

    return {
        "n_athletes": len(ranked),
        "rankings": ranked,
    }


class EvaluationRecordInput(BaseModel):
    model_name: str
    model_version: str = "optimized_v2"
    dataset_version: str = "real_world_v1"
    sport: str
    anonymized_athlete_id: str
    trial_id: str
    predicted_measurement: float
    actual_measurement: Optional[float] = None
    is_verified_ground_truth: bool = False


@app.post("/evaluations")
async def record_evaluation(item: EvaluationRecordInput):
    """Record a model prediction alongside optional verified ground truth."""
    row_id = _eval_logger.log_evaluation(**item.model_dump())
    return {"status": "recorded", "evaluation_id": row_id}


@app.get("/evaluations")
async def get_evaluations(sport: Optional[str] = None, limit: int = 50):
    """Retrieve recorded model evaluations (predictions vs verified ground truth)."""
    rows = _eval_logger.list_evaluations(sport=sport, limit=limit)
    return {"count": len(rows), "evaluations": rows}
