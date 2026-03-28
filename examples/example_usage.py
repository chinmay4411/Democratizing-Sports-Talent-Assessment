"""
Complete Example Usage of the Sports ML Pipeline.

Demonstrates:
1. Training a model from scratch
2. Running inference on new data
3. Generating and saving reports
4. Batch processing

Author: ML Pipeline Team
Date: January 2026
"""

import numpy as np
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/..')

# Import pipeline modules
from dataset_schema import create_sample_dataset, load_dataset_from_csv
from train_model import train_from_csv, load_model_artifacts
from inference import run_inference, load_keypoints_from_file
from report_generator import create_report, print_report, save_report_json, save_report_text
import config


def example_1_train_from_scratch():
    """
    Example 1: Train a model from scratch using synthetic data.
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: TRAIN MODEL FROM SCRATCH")
    print("="*70)
    
    # Step 1: Generate sample dataset
    print("\n[1/4] Generating synthetic dataset...")
    dataset = create_sample_dataset(n_samples=150, sport='long_jump')
    
    # Save to CSV
    dataset_path = os.path.join(config.DATA_DIR, 'sample_dataset.csv')
    os.makedirs(config.DATA_DIR, exist_ok=True)
    dataset.to_csv(dataset_path, index=False)
    print(f"✓ Dataset saved: {dataset_path}")
    print(f"  Samples: {len(dataset)}")
    print(f"  Features: {len(config.FEATURE_NAMES)}")
    
    # Step 2: Train model
    print("\n[2/4] Training RandomForest model...")
    model, scaler, metrics = train_from_csv(
        csv_path=dataset_path,
        model_type='random_forest',
        save_artifacts=True
    )
    
    # Step 3: Display results
    print("\n[3/4] Training Results:")
    print(f"  Train RMSE: {metrics['train_rmse']:.2f}")
    print(f"  Test RMSE:  {metrics['test_rmse']:.2f}")
    print(f"  Test R²:    {metrics['test_r2']:.4f}")
    
    # Step 4: Feature importance
    if 'feature_importance' in metrics:
        print("\n[4/4] Top 3 Most Important Features:")
        importance = sorted(metrics['feature_importance'].items(), 
                          key=lambda x: x[1], reverse=True)
        for i, (feat, imp) in enumerate(importance[:3], 1):
            print(f"  {i}. {feat:20s}: {imp:.4f}")
    
    print("\n✓ Example 1 Complete!\n")
    return model, scaler


def example_2_run_inference():
    """
    Example 2: Run inference on synthetic athlete data.
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: RUN INFERENCE ON NEW ATHLETE")
    print("="*70)
    
    # Generate synthetic keypoints (simulating a real video)
    print("\n[1/3] Generating synthetic pose keypoints...")
    num_frames = 120  # 4 seconds at 30 fps
    num_keypoints = 17  # COCO format
    
    # Create realistic-looking keypoints
    keypoints = np.random.rand(num_frames, num_keypoints, 3)
    
    # Add some structure: simulate jumping motion
    # Hip height increases then decreases
    for frame_idx in range(num_frames):
        t = frame_idx / num_frames
        jump_curve = -(t - 0.5)**2 + 0.25  # Parabola
        
        # Apply to hip keypoints
        left_hip_idx = config.COCO_KEYPOINTS['left_hip']
        right_hip_idx = config.COCO_KEYPOINTS['right_hip']
        
        keypoints[frame_idx, left_hip_idx, 1] += jump_curve * 20
        keypoints[frame_idx, right_hip_idx, 1] += jump_curve * 20
    
    # Set realistic confidences
    keypoints[:, :, 2] = np.random.uniform(0.7, 0.99, (num_frames, num_keypoints))
    
    fps = 30.0
    
    print(f"✓ Keypoints shape: {keypoints.shape}")
    print(f"  Frames: {num_frames}")
    print(f"  FPS: {fps}")
    
    # Run inference
    print("\n[2/3] Running ML inference...")
    results = run_inference(
        keypoints=keypoints,
        fps=fps,
        sport='long_jump',
        athlete_id='EXAMPLE_ATH_001'
    )
    
    # Print report
    print("\n[3/3] Generated Report:")
    print_report(results)
    
    print("\n✓ Example 2 Complete!\n")
    return results


def example_3_save_reports():
    """
    Example 3: Generate and save reports in multiple formats.
    """
    print("\n" + "="*70)
    print("EXAMPLE 3: SAVE REPORTS (JSON & TEXT)")
    print("="*70)
    
    # Create example report data
    print("\n[1/3] Creating sample report...")
    report = create_report(
        athlete_id='ATH_DEMO_001',
        sport='long_jump',
        metrics={
            'approach_speed': 10.5,
            'takeoff_angle': 22.0,
            'jump_height': 1.05,
            'air_time': 0.88,
            'knee_angle': 168.0,
            'torso_angle': 16.5,
            'symmetry_score': 0.94
        },
        ml_score=87.3,
        technique_grade='Good',
        insights={
            'strengths': [
                'Excellent approach speed: 10.50',
                'Optimal takeoff angle: 22.00'
            ],
            'weaknesses': [
                'Knee angle slightly below optimal'
            ],
            'recommendations': [
                'Focus on explosive leg power',
                'Practice full knee extension drills',
                'Maintain current speed training'
            ]
        },
        additional_info={
            'coach_name': 'John Smith',
            'training_facility': 'National Sports Complex',
            'session_date': '2026-01-16'
        }
    )
    
    # Save as JSON
    print("\n[2/3] Saving as JSON...")
    os.makedirs('reports', exist_ok=True)
    json_path = 'reports/example_report.json'
    save_report_json(report, json_path)
    
    # Save as text
    print("\n[3/3] Saving as text...")
    text_path = 'reports/example_report.txt'
    save_report_text(report, text_path)
    
    print("\n✓ Example 3 Complete!")
    print(f"  Files saved in: ./reports/\n")


def example_4_batch_processing():
    """
    Example 4: Process multiple athletes in batch.
    """
    print("\n" + "="*70)
    print("EXAMPLE 4: BATCH PROCESSING (3 ATHLETES)")
    print("="*70)
    
    num_athletes = 3
    reports = []
    
    for i in range(num_athletes):
        print(f"\n[{i+1}/{num_athletes}] Processing Athlete {i+1}...")
        
        # Generate synthetic keypoints
        keypoints = np.random.rand(100, 17, 3)
        keypoints[:, :, 2] = np.random.uniform(0.6, 0.95, (100, 17))
        
        # Run inference
        result = run_inference(
            keypoints=keypoints,
            fps=30.0,
            sport='long_jump',
            athlete_id=f'BATCH_ATH_{i+1:03d}'
        )
        
        reports.append(result)
        
        # Save individual report
        os.makedirs('reports/batch', exist_ok=True)
        save_report_json(result, f'reports/batch/athlete_{i+1:03d}.json')
    
    # Generate comparison
    print("\n" + "-"*70)
    print("BATCH SUMMARY")
    print("-"*70)
    for report in reports:
        print(f"{report['athlete_id']:15s} | Score: {report['ml_score']:5.1f} | Grade: {report['technique_grade']}")
    
    print("\n✓ Example 4 Complete!")
    print(f"  {num_athletes} reports saved in: ./reports/batch/\n")


def example_5_load_and_retrain():
    """
    Example 5: Load existing model and extend training.
    """
    print("\n" + "="*70)
    print("EXAMPLE 5: LOAD EXISTING MODEL")
    print("="*70)
    
    try:
        # Load model
        print("\n[1/2] Loading trained model...")
        model, scaler, metrics = load_model_artifacts()
        
        print(f"✓ Model loaded successfully")
        print(f"  Previous Test RMSE: {metrics['test_rmse']:.2f}")
        
        # Use for prediction
        print("\n[2/2] Testing loaded model...")
        from dataset_schema import features_to_array
        
        test_features = {
            'approach_speed': 10.0,
            'takeoff_angle': 21.0,
            'jump_height': 0.95,
            'air_time': 0.82,
            'knee_angle': 170.0,
            'torso_angle': 17.0,
            'symmetry_score': 0.91
        }
        
        feature_array = features_to_array(test_features).reshape(1, -1)
        feature_scaled = scaler.transform(feature_array)
        prediction = model.predict(feature_scaled)[0]
        
        print(f"✓ Prediction: {prediction:.1f} / 100")
        print("\n✓ Example 5 Complete!\n")
        
    except FileNotFoundError:
        print("✗ No trained model found. Run Example 1 first to train a model.\n")


def run_all_examples():
    """
    Run all examples in sequence.
    """
    print("\n" + "="*70)
    print("SPORTS ML PIPELINE - COMPLETE EXAMPLE SUITE")
    print("="*70)
    print("\nThis will demonstrate all major features of the pipeline.")
    print("Running 5 examples...\n")
    
    # Example 1: Train
    example_1_train_from_scratch()
    
    # Example 2: Inference
    example_2_run_inference()
    
    # Example 3: Reports
    example_3_save_reports()
    
    # Example 4: Batch
    example_4_batch_processing()
    
    # Example 5: Load model
    example_5_load_and_retrain()
    
    print("\n" + "="*70)
    print("ALL EXAMPLES COMPLETE!")
    print("="*70)
    print("\nYou now have:")
    print("  ✓ Trained model in ./models/")
    print("  ✓ Sample dataset in ./data/")
    print("  ✓ Example reports in ./reports/")
    print("\nNext steps:")
    print("  - Replace synthetic keypoints with real MediaPipe pose data")
    print("  - Collect and label your own athlete dataset")
    print("  - Retrain model on real data")
    print("  - Deploy to production!")
    print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    """
    Main entry point - run all examples
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Sports ML Pipeline Examples')
    parser.add_argument('--example', type=int, choices=[1,2,3,4,5], 
                       help='Run specific example (1-5). If not specified, runs all.')
    
    args = parser.parse_args()
    
    if args.example:
        examples = {
            1: example_1_train_from_scratch,
            2: example_2_run_inference,
            3: example_3_save_reports,
            4: example_4_batch_processing,
            5: example_5_load_and_retrain
        }
        examples[args.example]()
    else:
        run_all_examples()
