"""
Flask REST API for Sports Biomechanics Analysis Pipeline.
"""
from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import sys
import pickle
import time
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import logging
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from pose_extractor import PoseExtractor
from feature_engineering import BiomechanicalFeatureExtractor
from model_training import SportsPerformanceModel
from scoring_engine import PerformanceScorer
from feedback_engine import FeedbackEngine
from visualization import TrajectoryVisualizer

from src.database.connection import init_db, SessionLocal
from src.database.repository import Repository
from src.database.models import User, AthleteProfile
from src.database.auth import create_access_token, decode_access_token
from src.evaluation_logger import EvaluationLogger
from train_models import engineer_features, LONG_JUMP_FEATURES, HIGH_JUMP_FEATURES

# Initialize database tables
init_db()
eval_logger = EvaluationLogger()

# Configure logging
try:
    from src.logger import get_logger
    logger = get_logger(__name__)
except ImportError:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration (anchor to repository directory so CWD changes never break paths)
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = str(BASE_DIR / 'uploads')
OUTPUT_FOLDER = str(BASE_DIR / 'output')
MODELS_FOLDER = str(BASE_DIR / 'models')
KEYPOINTS_DIR = BASE_DIR / 'data' / 'keypoints_cache'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'webm'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max

# Create directories
Path(UPLOAD_FOLDER).mkdir(exist_ok=True)
Path(OUTPUT_FOLDER).mkdir(exist_ok=True)
Path(MODELS_FOLDER).mkdir(exist_ok=True)


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_current_user_from_request(db=None):
    """Extract authenticated User from Bearer token in Authorization header."""
    auth_header = request.headers.get('Authorization')
    if not auth_header or not auth_header.startswith('Bearer '):
        return None
    token = auth_header.split(' ', 1)[1].strip()
    payload = decode_access_token(token)
    if not payload or 'sub' not in payload:
        return None

    from sqlalchemy.orm import joinedload
    session = db or SessionLocal()
    try:
        user = session.query(User).options(joinedload(User.profile)).filter(User.id == payload['sub']).first()
        return user
    finally:
        if db is None:
            session.close()


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'service': 'Sports Biomechanics AI',
        'timestamp': datetime.now().isoformat()
    })


@app.route('/models/info', methods=['GET'])
def models_info():
    """Get information about available models."""
    models = []
    
    for model_file in sorted(Path(MODELS_FOLDER).glob('*.pkl')):
        if 'scaler' in model_file.name:
            continue
        if model_file.name.endswith('_optimized.pkl') or model_file.name.endswith('_ensemble.pkl') or model_file.name.endswith('_ridge_v3.pkl'):
            metrics_file = model_file.with_name(model_file.stem + '_metrics.json')
            meta = json.loads(metrics_file.read_text(encoding='utf-8')) if metrics_file.exists() else {}
            models.append({
                'filename': model_file.name,
                'sport': meta.get('sport', 'long_jump' if 'long_jump' in model_file.name else 'high_jump'),
                'model_type': meta.get('selected_model', meta.get('model_name', meta.get('model_type', 'StackingEnsemble'))),
                'metrics': meta.get('test_metrics', meta)
            })
            continue
        try:
            model = SportsPerformanceModel.load_model(str(model_file))
            models.append({
                'filename': model_file.name,
                'sport': model.sport,
                'model_type': model.model_type,
                'metrics': model.metrics
            })
        except Exception as e:
            logger.error(f"Error loading {model_file}: {e}")
    
    return jsonify({
        'models': models,
        'count': len(models)
    })


def _build_studio_payload(sport: str, features: np.ndarray, keypoints: list, feedback: dict, grade: str) -> dict:
    """Build structured dashboard metrics, trajectory, radar, and drills from real extracted data."""
    if sport == 'long_jump':
        metrics = [
            {'label': 'Takeoff Angle', 'value': f'{features[0]:.1f}°', 'benchmark': '18° - 22°'},
            {'label': 'Approach Speed (Norm)', 'value': f'{features[1]:.2f} u/s', 'benchmark': 'Calibrated ref'},
            {'label': 'Flight Time', 'value': f'{features[2]:.2f} s', 'benchmark': '0.80 - 1.00 s'},
            {'label': 'Knee Power Index', 'value': f'{features[3]:.2f}', 'benchmark': '>= 0.70'},
            {'label': 'COM Peak (Norm)', 'value': f'{features[4]:.2f}', 'benchmark': '0.70 - 0.90'},
            {'label': 'Landing Stability', 'value': f'{features[5]:.3f}', 'benchmark': '<= 0.250'},
        ]
        radar_labels = ['Angle', 'Speed', 'Flight', 'Power', 'Landing']
        radar_scores = [
            round(max(0.0, min(100.0, 100.0 - abs(float(features[0]) - 20.0) * 4.0)), 1),
            round(max(0.0, min(100.0, float(features[1]) * 100.0 if features[1] < 1.5 else float(features[1]) * 9.0)), 1),
            round(max(0.0, min(100.0, (float(features[2]) / 1.0) * 100.0)), 1),
            round(max(0.0, min(100.0, float(features[3]) * 100.0)), 1),
            round(max(0.0, min(100.0, (1.0 - min(1.0, float(features[5]))) * 100.0)), 1),
        ]
        radar_benchmarks = [90, 90, 90, 85, 85]
    else:
        metrics = [
            {'label': 'Takeoff Angle', 'value': f'{features[0]:.1f}°', 'benchmark': '60° - 75°'},
            {'label': 'Vertical Vel (Norm)', 'value': f'{features[1]:.2f} u/s', 'benchmark': 'Calibrated ref'},
            {'label': 'COM Peak (Norm)', 'value': f'{features[2]:.2f}', 'benchmark': '0.75 - 0.95'},
            {'label': 'Back Arch Angle', 'value': f'{features[3]:.1f}°', 'benchmark': '135° - 150°'},
            {'label': 'Arm Swing (Norm)', 'value': f'{features[4]:.2f} u/s', 'benchmark': '2.00 - 3.50'},
            {'label': 'Curve Efficiency', 'value': f'{features[5]:.2f}', 'benchmark': '0.65 - 0.85'},
        ]
        radar_labels = ['Takeoff', 'Vertical', 'COM Peak', 'Arch', 'Curve']
        radar_scores = [
            round(max(0.0, min(100.0, (float(features[0]) / 70.0) * 100.0)), 1),
            round(max(0.0, min(100.0, float(features[1]) * 25.0)), 1),
            round(max(0.0, min(100.0, float(features[2]) * 100.0)), 1),
            round(max(0.0, min(100.0, 100.0 - abs(float(features[3]) - 142.0) * 1.2)), 1),
            round(max(0.0, min(100.0, float(features[5]) * 100.0)), 1),
        ]
        radar_benchmarks = [90, 88, 90, 88, 85]

    # Sample up to 24 real hip/shoulder midpoint COM coordinates along detected frames
    traj_pts = []
    if keypoints:
        step = max(1, len(keypoints) // 24)
        for frame in keypoints[::step][:24]:
            coords = [
                (lm['x'], lm['y'])
                for lm in frame.get('landmarks', [])
                if lm.get('name') in ('left_hip', 'right_hip', 'left_shoulder', 'right_shoulder')
            ]
            if coords:
                traj_pts.append({
                    'x': round(float(np.mean([c[0] for c in coords])), 4),
                    'y': round(float(np.mean([c[1] for c in coords])), 4),
                })

    drills = [
        {'name': f'Strength: {s.split(" - ")[0]}', 'description': s}
        for s in feedback.get('strengths', [])
    ] + [
        {'name': f'Improvement Priority #{idx + 1}', 'description': imp}
        for idx, imp in enumerate(feedback.get('improvements', []))
    ]
    return {
        'grade': grade,
        'metrics': metrics,
        'trajectory_points': traj_pts,
        'radar_labels': radar_labels,
        'radar_scores': radar_scores,
        'radar_benchmarks': radar_benchmarks,
        'feedback': {**feedback, 'drills': drills},
    }


@app.route('/analyze', methods=['POST'])
def analyze_performance():
    """
    Main analysis endpoint.
    
    Expects:
        - video: MP4/AVI/MOV file
        - sport: 'long_jump' or 'high_jump'
        - fps: Optional frame rate (default: 30)
    
    Returns:
        - Full analysis with prediction, score, feedback, visualizations
    """
    try:
        # Validate request
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
        
        if 'sport' not in request.form:
            return jsonify({'error': 'Sport type not specified'}), 400
        
        video_file = request.files['video']
        sport = request.form['sport']
        explicit_fps = 'fps' in request.form and str(request.form.get('fps', '')).strip() != ''
        try:
            fps = float(request.form['fps']) if explicit_fps else None
        except ValueError:
            return jsonify({'error': 'Invalid fps parameter'}), 400
        if fps is not None and (not np.isfinite(fps) or fps <= 0):
            return jsonify({'error': 'fps must be greater than 0'}), 400
        
        # Validate sport
        if sport not in ['long_jump', 'high_jump']:
            return jsonify({'error': 'Invalid sport. Use long_jump or high_jump'}), 400
        
        # Validate file
        if video_file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400
        
        if not allowed_file(video_file.filename):
            return jsonify({'error': 'Invalid file type. Use MP4, AVI, MOV, or WEBM'}), 400
        
        # Save uploaded file
        filename = secure_filename(video_file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{timestamp}_{filename}")
        video_file.save(video_path)

        # Resolve true container FPS when caller did not specify one
        if fps is None:
            cap_probe = cv2.VideoCapture(video_path)
            raw_fps = float(cap_probe.get(cv2.CAP_PROP_FPS) or 0.0) if cap_probe.isOpened() else 0.0
            cap_probe.release()
            fps = raw_fps if (np.isfinite(raw_fps) and 1.0 <= raw_fps <= 240.0) else 30.0
        
        logger.info(f"Processing {sport} video: {video_path} (fps={fps:.2f})")
        t_start = time.perf_counter()
        
        # Step 1: Extract pose keypoints
        logger.info("Step 1/5: Extracting pose keypoints...")
        extractor = PoseExtractor(model_complexity=1, max_width=640)
        KEYPOINTS_DIR.mkdir(parents=True, exist_ok=True)
        keypoints_path = str(KEYPOINTS_DIR / f"{timestamp}_keypoints.json")
        try:
            keypoints = extractor.extract_from_video(video_path, keypoints_path)
        except ValueError:
            return jsonify({
                'error': 'Unable to read uploaded video file. It may be corrupted, empty, or unsupported.'
            }), 400
        
        if len(keypoints) < 5:
            return jsonify({
                'error': 'Insufficient pose data extracted. Ensure clear athlete visibility.'
            }), 400
        
        # Step 2: Extract biomechanical features
        logger.info("Step 2/5: Extracting biomechanical features...")
        feature_extractor = BiomechanicalFeatureExtractor(fps=fps)
        
        if sport == 'long_jump':
            features = feature_extractor.extract_long_jump_features(keypoints)
            raw_cols = LONG_JUMP_FEATURES
        else:
            features = feature_extractor.extract_high_jump_features(keypoints)
            raw_cols = HIGH_JUMP_FEATURES
        
        # Step 3: Load best 16-feature model by validation R2 (ridge_v3 vs optimized_v2), else fallback
        logger.info("Step 3/5: Making prediction...")
        candidates = []
        for stem, ver in [(f"{sport}_ridge_v3", "ridge_v3"), (f"{sport}_optimized", "optimized_v2")]:
            m_path = Path(MODELS_FOLDER) / f"{stem}.pkl"
            s_path = Path(MODELS_FOLDER) / f"{stem}_scaler.pkl"
            meta_path = Path(MODELS_FOLDER) / f"{stem}_metrics.json"
            if m_path.exists() and s_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
                val_r2 = float(meta.get("val_R2", meta.get("test_metrics", {}).get("val_R2", -1e9)))
                candidates.append((val_r2, m_path, s_path, meta, ver))

        if candidates:
            # Prefer highest validation R2; break ties in favor of simpler ridge_v3
            _, best_m_path, best_s_path, opt_meta, model_version_label = max(
                candidates, key=lambda item: (item[0], 1 if item[4] == "ridge_v3" else 0)
            )
            with open(best_m_path, "rb") as f_m:
                opt_model = pickle.load(f_m)
            with open(best_s_path, "rb") as f_s:
                opt_scaler = pickle.load(f_s)
            raw_for_ml = np.array(features, dtype=float).copy()
            ood_flag = False
            if sport == 'long_jump':
                if raw_for_ml[2] > 2.5 or raw_for_ml[1] < 0.2:
                    ood_flag = True
                raw_for_ml[2] = float(np.clip(raw_for_ml[2], 0.1, 1.5))
            else:
                if raw_for_ml[1] < 0.2:
                    ood_flag = True
            df_raw = pd.DataFrame([raw_for_ml], columns=raw_cols)
            X_eng = engineer_features(df_raw, raw_cols, sport).values
            X_scaled = opt_scaler.transform(X_eng)
            raw_pred = float(opt_model.predict(X_scaled)[0])
            predicted_value = float(np.clip(raw_pred, 1.0, 9.5) if sport == 'long_jump' else np.clip(raw_pred, 0.8, 2.6))
            model_type_label = opt_meta.get("selected_model", opt_meta.get("model_name", "Optimized_StackingEnsemble"))
            model_metrics = opt_meta.get("test_metrics", opt_meta)
        else:
            ood_flag = False
            model_files = list(Path(MODELS_FOLDER).glob(f"{sport}_*.pkl"))
            if not model_files:
                return jsonify({
                    'error': f'No trained model found for {sport}. Train models first.'
                }), 500
            xgb_model = [f for f in model_files if 'xgb' in f.name]
            model_path = str(xgb_model[0] if xgb_model else model_files[0])
            model = SportsPerformanceModel.load_model(model_path)
            predicted_value = float(model.predict(features.reshape(1, -1))[0])
            model_type_label = model.model_type
            model_version_label = "baseline_v1"
            model_metrics = model.metrics
        
        # Step 4: Calculate score
        logger.info("Step 4/5: Calculating performance score...")
        scorer = PerformanceScorer(sport)
        score_data = scorer.calculate_score(predicted_value)
        grade_label = scorer.get_grade(score_data['normalized_score'])
        score_data['grade'] = grade_label
        
        # Step 5: Generate feedback
        logger.info("Step 5/5: Generating feedback...")
        feedback_engine = FeedbackEngine(sport)
        feedback = feedback_engine.generate_feedback(
            features, predicted_value, score_data['normalized_score']
        )
        studio_payload = _build_studio_payload(sport, features, keypoints, feedback, grade_label)
        
        # Generate visualizations
        logger.info("Creating visualizations...")
        visualizer = TrajectoryVisualizer(sport)
        
        vis_dir = f"{OUTPUT_FOLDER}/{timestamp}"
        Path(vis_dir).mkdir(parents=True, exist_ok=True)
        
        # COM trajectory
        traj_path = f"{vis_dir}/trajectory.png"
        visualizer.plot_com_trajectory(keypoints, traj_path)
        
        # Angle timeline
        angles_path = f"{vis_dir}/angles.png"
        visualizer.plot_angle_timeline(keypoints, angles_path)
        
        # Feature radar
        feature_names = {
            'long_jump': ['Takeoff\nAngle', 'Horizontal\nVelocity', 'Flight\nTime',
                         'Knee\nPower', 'COM\nHeight', 'Landing\nStability'],
            'high_jump': ['Takeoff\nAngle', 'Vertical\nVelocity', 'COM\nPeak',
                         'Arch\nAngle', 'Arm\nSwing', 'Curve\nEfficiency']
        }
        radar_path = f"{vis_dir}/radar.png"
        visualizer.plot_feature_radar(features, feature_names[sport], radar_path)
        
        # Annotated video (optional, can be time-consuming)
        # annotated_path = f"{vis_dir}/annotated.mp4"
        # extractor.visualize_pose(video_path, annotated_path)
        
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        mean_vis = round(float(np.mean([k.get('avg_visibility', 0.0) for k in keypoints])), 4)

        # Build response (preserving API keys + exposing real UI studio fields)
        response = {
            'status': 'success',
            'sport': sport,
            'analysis': feedback,
            'feedback': studio_payload['feedback'],
            'score_details': score_data,
            'grade': grade_label,
            'metrics': studio_payload['metrics'],
            'trajectory_points': studio_payload['trajectory_points'],
            'radar_labels': studio_payload['radar_labels'],
            'radar_scores': studio_payload['radar_scores'],
            'radar_benchmarks': studio_payload['radar_benchmarks'],
            'is_verified_ground_truth': False,
            'prediction_disclaimer': 'AI model estimate; not an independently verified physical measurement.',
            'model_info': {
                'type': model_type_label,
                'version': model_version_label,
                'metrics': model_metrics
            },
            'data_quality': {
                'frames_processed': len(keypoints),
                'mean_landmark_visibility': mean_vis,
                'out_of_distribution': ood_flag,
                'quality_status': 'OOD_WARNING' if ood_flag else ('GOOD' if mean_vis >= 0.75 else 'MODERATE')
            },
            'visualizations': {
                'trajectory': f"/output/{timestamp}/trajectory.png",
                'angles': f"/output/{timestamp}/angles.png",
                'radar': f"/output/{timestamp}/radar.png"
            },
            'processing_info': {
                'frames_processed': len(keypoints),
                'processing_time_ms': elapsed_ms,
                'fps': fps,
                'timestamp': timestamp
            }
        }
        
        # Save full report
        report_path = f"{vis_dir}/report.json"
        with open(report_path, 'w') as f:
            json.dump(response, f, indent=2)

        # Persist assessment trial to database with real extracted biomechanical telemetry
        db = None
        try:
            db = SessionLocal()
            current_user = get_current_user_from_request(db)
            req_athlete_id = request.form.get('athlete_id') or None
            if req_athlete_id and not db.query(AthleteProfile).filter(AthleteProfile.id == req_athlete_id).first():
                req_athlete_id = None
            athlete_id = req_athlete_id or (current_user.profile.id if (current_user and current_user.profile) else None)
            assessment = Repository.create_assessment(
                db, sport=sport, athlete_id=athlete_id, video_filename=filename
            )
            feat_bk = feedback.get('feature_breakdown', {})
            db_metrics = {
                **feat_bk,
                "technique_score": round(float(score_data.get('normalized_score', 0.0)), 2),
                "technique_grade": grade_label,
            }
            if sport == 'long_jump':
                db_metrics["jump_distance"] = predicted_value
            else:
                db_metrics["jump_height"] = predicted_value
            Repository.record_assessment_results(
                db,
                assessment_id=assessment.id,
                metrics_data=db_metrics,
                report_data=feedback
            )
            response['assessment_id'] = assessment.id
            logger.info(f"Persisted assessment {assessment.id} to database")
        except Exception as db_err:
            logger.warning(f"Failed to persist assessment to database: {db_err}")
        finally:
            if db is not None:
                db.close()

        logger.info(f"[OK] Analysis complete for {sport}")
        
        return jsonify(response)
    
    except Exception as e:
        logger.error(f"Analysis error: {str(e)}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/output/<path:filename>', methods=['GET'])
def serve_output(filename):
    """Serve generated output files."""
    file_path = os.path.join(OUTPUT_FOLDER, filename)
    if os.path.exists(file_path):
        return send_file(file_path)
    return jsonify({'error': 'File not found'}), 404


@app.route('/train', methods=['POST'])
def train_model():
    """
    Admin endpoint to train new models.
    
    Expects:
        - sport: 'long_jump' or 'high_jump'
        - model_type: 'random_forest' or 'xgboost'
        - n_samples: Number of synthetic samples (optional)
    """
    try:
        data = request.get_json()
        sport = data.get('sport')
        model_type = data.get('model_type', 'xgboost')
        n_samples = data.get('n_samples', 200)
        
        if sport not in ['long_jump', 'high_jump']:
            return jsonify({'error': 'Invalid sport'}), 400
        
        logger.info(f"Training {model_type} for {sport} with {n_samples} samples...")
        
        # Generate synthetic data
        from model_training import create_synthetic_dataset
        X, y = create_synthetic_dataset(sport, n_samples)
        
        # Train model
        trainer = SportsPerformanceModel(sport, model_type)
        metrics = trainer.train(X, y)
        
        # Save model
        model_path = f"{MODELS_FOLDER}/{sport}_{model_type}.pkl"
        trainer.save_model(model_path)
        
        return jsonify({
            'status': 'success',
            'model_path': model_path,
            'metrics': metrics
        })
    
    except Exception as e:
        logger.error(f"Training error: {str(e)}", exc_info=True)
        return jsonify({'error': str(e)}), 500


# ══════════════════════════════════════════════════════════════════════════════
# Phase 4: Database & Authentication Endpoints
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/api/v1/auth/register', methods=['POST'])
def api_register():
    """Register a new user account (athlete, coach, admin)."""
    data = request.get_json() or {}
    email = data.get('email', '').strip()
    password = data.get('password', '')
    role = data.get('role', 'athlete')

    if not email or '@' not in email:
        return jsonify({'error': 'Valid email is required'}), 400
    if not password or len(password) < 6:
        return jsonify({'error': 'Password must be at least 6 characters'}), 400

    db = SessionLocal()
    try:
        existing = Repository.get_user_by_email(db, email)
        if existing:
            return jsonify({'error': 'User with this email already exists'}), 409

        user = Repository.create_user(db, email=email, password=password, role=role)
        token = create_access_token({'sub': user.id, 'email': user.email, 'role': user.role})
        return jsonify({
            'status': 'success',
            'user': user.to_dict(),
            'access_token': token,
            'token_type': 'bearer'
        }), 201
    finally:
        db.close()


@app.route('/api/v1/auth/login', methods=['POST'])
def api_login():
    """Authenticate with email and password to receive JWT token."""
    data = request.get_json() or {}
    email = data.get('email', '').strip()
    password = data.get('password', '')

    if not email or not password:
        return jsonify({'error': 'Email and password are required'}), 400

    db = SessionLocal()
    try:
        user = Repository.authenticate_user(db, email, password)
        if not user:
            return jsonify({'error': 'Invalid credentials'}), 401

        token = create_access_token({'sub': user.id, 'email': user.email, 'role': user.role})
        profile = Repository.get_profile_by_user_id(db, user.id)
        return jsonify({
            'status': 'success',
            'user': user.to_dict(),
            'profile': profile.to_dict() if profile else None,
            'access_token': token,
            'token_type': 'bearer'
        })
    finally:
        db.close()


@app.route('/api/v1/auth/me', methods=['GET'])
def api_me():
    """Retrieve current authenticated user and profile."""
    db = SessionLocal()
    try:
        current_user = get_current_user_from_request(db)
        if not current_user:
            return jsonify({'error': 'Unauthorized or invalid token'}), 401
        profile = Repository.get_profile_by_user_id(db, current_user.id)
        return jsonify({
            'user': current_user.to_dict(),
            'profile': profile.to_dict() if profile else None
        })
    finally:
        db.close()


@app.route('/api/v1/athletes/profile', methods=['GET', 'POST'])
def api_profile():
    """Get or update current athlete's profile."""
    db = SessionLocal()
    try:
        current_user = get_current_user_from_request(db)
        if not current_user:
            return jsonify({'error': 'Authentication required'}), 401

        if request.method == 'GET':
            profile = Repository.get_profile_by_user_id(db, current_user.id)
            if not profile:
                return jsonify({'profile': None})
            return jsonify({'profile': profile.to_dict()})

        data = request.get_json() or {}
        profile = Repository.create_or_update_profile(
            db,
            user_id=current_user.id,
            full_name=data.get('full_name', 'Athlete'),
            sport_preference=data.get('sport_preference', 'long_jump'),
            height_cm=float(data['height_cm']) if data.get('height_cm') else None,
            weight_kg=float(data['weight_kg']) if data.get('weight_kg') else None,
            experience_level=data.get('experience_level', 'intermediate')
        )
        return jsonify({'status': 'success', 'profile': profile.to_dict()})
    finally:
        db.close()


@app.route('/api/v1/assessments/history', methods=['GET'])
def api_assessment_history():
    """Retrieve historical assessments with metrics, reports, and scores."""
    sport = request.args.get('sport')
    limit = int(request.args.get('limit', 50))
    db = SessionLocal()
    try:
        current_user = get_current_user_from_request(db)
        athlete_id = current_user.profile.id if (current_user and current_user.profile) else None
        assessments = Repository.get_assessment_history(db, athlete_id=athlete_id, sport=sport, limit=limit)
        return jsonify({
            'count': len(assessments),
            'assessments': [a.to_dict() for a in assessments]
        })
    finally:
        db.close()


@app.route('/api/v1/assessments/<assessment_id>', methods=['GET'])
def api_assessment_detail(assessment_id):
    """Fetch details, metrics, and report for a specific assessment."""
    db = SessionLocal()
    try:
        assessment = Repository.get_assessment_by_id(db, assessment_id)
        if not assessment:
            return jsonify({'error': 'Assessment not found'}), 404
        return jsonify({'assessment': assessment.to_dict()})
    finally:
        db.close()


@app.route('/api/v1/overview/stats', methods=['GET'])
def api_overview_stats():
    """Retrieve verified aggregated database statistics for sports overview dashboard."""
    db = SessionLocal()
    try:
        stats = Repository.get_overview_stats(db)
        return jsonify(stats)
    finally:
        db.close()


@app.route('/api/v1/athletes', methods=['GET', 'POST'])
def api_athletes_collection():
    """List all registered athletes or create a new athlete record."""
    db = SessionLocal()
    try:
        if request.method == 'POST':
            data = request.get_json() or {}
            full_name = data.get('full_name')
            if not full_name:
                return jsonify({'error': 'full_name is required'}), 400
            
            athlete = Repository.create_athlete(
                db,
                full_name=full_name,
                sport_preference=data.get('sport_preference', 'long_jump'),
                height_cm=float(data['height_cm']) if data.get('height_cm') else None,
                weight_kg=float(data['weight_kg']) if data.get('weight_kg') else None,
                experience_level=data.get('experience_level', 'intermediate')
            )
            return jsonify({'status': 'success', 'athlete': athlete.to_dict()}), 201

        athletes = Repository.get_all_athletes(db)
        return jsonify({
            'count': len(athletes),
            'athletes': [a.to_dict() for a in athletes]
        })
    finally:
        db.close()


@app.route('/api/v1/sessions', methods=['GET', 'POST'])
def api_sessions_collection():
    """List recorded training sessions or save a new session with live telemetry."""
    db = SessionLocal()
    try:
        if request.method == 'POST':
            data = request.get_json() or {}
            session_name = data.get('session_name') or f"Session {datetime.now().strftime('%Y-%m-%d %H:%M')}"
            sport = data.get('sport', 'long_jump')
            athlete_id = data.get('athlete_id')
            duration_seconds = float(data.get('duration_seconds', 0.0))
            recording_filename = data.get('recording_filename')
            summary_metrics = data.get('summary_metrics', {})
            status = data.get('status', 'completed')

            session = Repository.create_session(
                db,
                session_name=session_name,
                sport=sport,
                athlete_id=athlete_id,
                duration_seconds=duration_seconds,
                recording_filename=recording_filename,
                summary_metrics=summary_metrics,
                status=status
            )
            return jsonify({'status': 'success', 'session': session.to_dict()}), 201

        athlete_id = request.args.get('athlete_id')
        sport = request.args.get('sport')
        limit = int(request.args.get('limit', 50))
        sessions = Repository.get_sessions(db, athlete_id=athlete_id, sport=sport, limit=limit)
        return jsonify({
            'count': len(sessions),
            'sessions': [s.to_dict() for s in sessions]
        })
    finally:
        db.close()


@app.route('/api/v1/sessions/upload', methods=['POST'])
def api_session_upload_video():
    """Upload recorded video blob from live monitoring session."""
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400

    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': f"File type not allowed. Supported: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = secure_filename(f"live_rec_{timestamp}_{file.filename}")
    filepath = Path(app.config['UPLOAD_FOLDER']) / filename
    file.save(str(filepath))

    logger.info(f"Recorded session footage saved to {filepath}")
    return jsonify({
        'status': 'success',
        'filename': filename,
        'filepath': str(filepath),
        'url': f"/uploads/{filename}"
    })


@app.route('/uploads/<path:filename>', methods=['GET'])
def serve_uploaded_footage(filename):
    """Stream or download uploaded/recorded session video."""
    upload_path = Path(app.config['UPLOAD_FOLDER']) / filename
    if not upload_path.exists():
        return jsonify({'error': 'Video file not found'}), 404
    return send_file(upload_path)



@app.route('/api/v1/evaluations', methods=['GET', 'POST'])
def handle_evaluations():
    """List or record model evaluations (predicted vs verified ground truth)."""
    if request.method == 'GET':
        sport = request.args.get('sport')
        limit = int(request.args.get('limit', 50))
        rows = eval_logger.list_evaluations(sport=sport, limit=limit)
        return jsonify({'count': len(rows), 'evaluations': rows})

    data = request.get_json(silent=True) or {}
    required = ['model_name', 'sport', 'anonymized_athlete_id', 'trial_id', 'predicted_measurement']
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({'error': f'Missing required fields: {missing}'}), 400
    row_id = eval_logger.log_evaluation(
        model_name=str(data['model_name']),
        model_version=str(data.get('model_version', 'optimized_v2')),
        dataset_version=str(data.get('dataset_version', 'real_world_v1')),
        sport=str(data['sport']),
        anonymized_athlete_id=str(data['anonymized_athlete_id']),
        trial_id=str(data['trial_id']),
        predicted_measurement=float(data['predicted_measurement']),
        actual_measurement=float(data['actual_measurement']) if data.get('actual_measurement') is not None else None,
        is_verified_ground_truth=bool(data.get('is_verified_ground_truth', False)),
    )
    return jsonify({'status': 'recorded', 'evaluation_id': row_id}), 201


@app.route('/app', methods=['GET'])
@app.route('/', methods=['GET'])
def index():
    """API documentation (JSON) or Web Dashboard (HTML in browser)."""
    dist_html = Path(__file__).parent / 'frontend' / 'dist' / 'index.html'
    accept = request.headers.get('Accept', '')

    # Serve built web frontend if requested from browser or at /app
    if ('text/html' in accept or request.path == '/app') and dist_html.exists():
        return send_file(dist_html)

    return jsonify({
        'service': 'Sports Biomechanics AI Pipeline',
        'version': '1.0.0',
        'web_dashboard': '/app',
        'endpoints': {
            '/health': 'GET - Health check',
            '/models/info': 'GET - List available models',
            '/analyze': 'POST - Analyze video (multipart: video file + sport)',
            '/train': 'POST - Train new model (admin)',
            '/output/<filename>': 'GET - Download output files',
            '/api/v1/auth/register': 'POST - Register athlete or coach',
            '/api/v1/auth/login': 'POST - Login for JWT bearer token',
            '/api/v1/auth/me': 'GET - Current user profile',
            '/api/v1/athletes/profile': 'GET/POST - Athlete biometric profile',
            '/api/v1/assessments/history': 'GET - Historical performance assessments',
            '/api/v1/assessments/<id>': 'GET - Single assessment report & metrics',
            '/api/v1/overview/stats': 'GET - Aggregated system statistics',
            '/api/v1/athletes': 'GET/POST - List and create athlete profiles',
            '/api/v1/sessions': 'GET/POST - List and create training sessions',
            '/api/v1/sessions/upload': 'POST - Upload live recorded session footage'
        },
        'supported_sports': ['long_jump', 'high_jump'],
        'video_formats': ['mp4', 'avi', 'mov', 'webm'],
    })


@app.route('/assets/<path:filename>', methods=['GET'])
def serve_dist_assets(filename):
    """Serve frontend static build assets (CSS, JS, media)."""
    dist_assets = Path(__file__).parent / 'frontend' / 'dist' / 'assets'
    if dist_assets.exists():
        return send_from_directory(dist_assets, filename)
    return jsonify({'error': 'Asset not found'}), 404


@app.route('/favicon.ico', methods=['GET'])
def favicon():
    """Avoid spurious browser 404 errors on /favicon.ico."""
    return ('', 204)


if __name__ == '__main__':
    print("\n" + "="*60)
    print("  SPORTS BIOMECHANICS AI PIPELINE")
    print("="*60)
    print("\nStarting Flask API server...")
    print("API Endpoints:")
    print("  - POST /analyze  : Analyze athlete video")
    print("  - GET  /models/info : View model information")
    print("  - POST /train    : Train new models")
    print("\nAccess API documentation at http://localhost:3456/")
    print("="*60 + "\n")
    
    app.run(debug=True, host='localhost', port=3456)
