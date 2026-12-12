"""
Quick start script to demonstrate the pipeline.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import numpy as np
from scoring_engine import PerformanceScorer
from feedback_engine import FeedbackEngine
from model_training import SportsPerformanceModel

print("\n" + "="*60)
print("  AI SPORTS BIOMECHANICS PIPELINE - DEMO")
print("="*60)

# Demo with synthetic feature vectors
print("\n[*] LONG JUMP ANALYSIS DEMO\n")

# Simulate extracted features from a video
long_jump_features = np.array([
    20.5,  # Takeoff angle (degrees)
    9.2,   # Horizontal velocity
    0.85,  # Flight time (seconds)
    0.72,  # Knee power index
    0.78,  # COM max height
    0.28   # Landing stability (lower is better)
])

# Load trained model
print("Loading trained Long Jump XGBoost model...")
lj_model = SportsPerformanceModel.load_model('models/long_jump_xgboost.pkl')

# Predict performance
predicted_distance = float(lj_model.predict(long_jump_features.reshape(1, -1))[0])
print(f"[OK] Model loaded. Test R2: {lj_model.metrics.get('test_r2', 'N/A'):.3f}")

# Calculate score
scorer = PerformanceScorer('long_jump')
score_data = scorer.calculate_score(predicted_distance)

# Generate feedback
feedback_engine = FeedbackEngine('long_jump')
feedback = feedback_engine.generate_feedback(
    long_jump_features, predicted_distance, score_data['normalized_score']
)

# Display results
print("\n" + "-"*60)
print("RESULTS:")
print("-"*60)
print(f"Predicted Distance: {predicted_distance:.2f}m")
print(f"Performance Score:  {score_data['normalized_score']:.1f}/100")
print(f"Category:           {score_data['category']}")
print(f"Grade:              {scorer.get_grade(score_data['normalized_score'])}")


print(f"\n[+] STRENGTHS:")
for strength in feedback['strengths']:
    print(f"  • {strength}")

print(f"\n[>] IMPROVEMENTS:")
for improvement in feedback['improvements']:
    print(f"  • {improvement}")

print("\n" + "="*60)
print("\n[*] HIGH JUMP ANALYSIS DEMO\n")

# Simulate high jump features
high_jump_features = np.array([
    68.0,  # Takeoff angle (degrees)
    3.4,   # Vertical velocity
    0.82,  # COM peak height
    142.0, # Back arch angle (degrees)
    2.3,   # Arm swing speed
    0.73   # Curve efficiency
])

print("Loading trained High Jump XGBoost model...")
hj_model = SportsPerformanceModel.load_model('models/high_jump_xgboost.pkl')
predicted_height = float(hj_model.predict(high_jump_features.reshape(1, -1))[0])
print(f"[OK] Model loaded")

scorer_hj = PerformanceScorer('high_jump')
score_data_hj = scorer_hj.calculate_score(predicted_height)

feedback_engine_hj = FeedbackEngine('high_jump')
feedback_hj = feedback_engine_hj.generate_feedback(
    high_jump_features, predicted_height, score_data_hj['normalized_score']
)

print("\n" + "-"*60)
print("RESULTS:")
print("-"*60)
print(f"Predicted Height:   {predicted_height:.2f}m")
print(f"Performance Score:  {score_data_hj['normalized_score']:.1f}/100")
print(f"Category:           {score_data_hj['category']}")
print(f"Grade:              {scorer_hj.get_grade(score_data_hj['normalized_score'])}")

print(f"\n[+] STRENGTHS:")
for strength in feedback_hj['strengths']:
    print(f"  • {strength}")

print(f"\n[>] IMPROVEMENTS:")
for improvement in feedback_hj['improvements']:
    print(f"  • {improvement}")

print("\n" + "="*60)
print("\n[OK] PIPELINE SUCCESSFULLY OPERATIONAL!")
print("\nNext Steps:")
print("  1. Add real athlete videos to data/sample_videos/")
print("  2. Run: python app.py (to start Flask API)")
print("  3. Use API endpoint: POST /analyze with video file")
print("\n" + "="*60 + "\n")
