# Real-World Dataset Integration & Ground-Truth Annotation Report

---

## 1. Current Real-World Data Status

An exhaustive inspection of `C:\code\sports-biomechanics-ai` confirms:
- `data/sample_videos/` contains only `.gitkeep` (0 videos).
- `data/sports_ai.db` contains 0 rows in `assessments`, `biomechanical_metrics`, and `assessment_reports`.
- `uploads/` contains 7 non-empty `.webm` webcam recordings (representing 3 distinct file sizes: 7,126,753 B; 6,604,416 B; 5,862,070 B) and 4 empty 25-byte stubs, with **zero verified ground-truth jump distances or bar heights**.
- **Conclusion:** No labeled real-world long jump or high jump dataset is currently present in the repository.

---

## 2. Implemented Real-World Data Integration Pipeline

To enable reproducible real-world dataset creation without modifying the core application workflow, `scripts/prepare_real_world_dataset.py` was implemented and verified:

1. **Manifest Validation:** Reads `data/real_world_manifest_template.csv` requiring `video_path`, `athlete_id`, `trial_id`, `sport`, `ground_truth_value`, `athlete_height_m`, `camera_fps`, and `consent_verified`. Trials without `consent_verified=true` are automatically rejected and logged.
2. **OpenCV Frame Extraction & MediaPipe 33-Landmark Detection:** Uses `PoseExtractor` (`model_complexity=2`) to extract `(id, name, x, y, z, visibility)` for all 33 landmarks.
3. **Low-Confidence / Occlusion Handling:** `interpolate_low_confidence_frames()` identifies landmarks with `visibility < 0.5` and linearly interpolates `(x, y, z)` across valid neighboring frames while logging frame-level visibility statistics.
4. **Metric-Scale Calibration:** `estimate_metric_scale()` computes a normalized-to-meter conversion factor from standing nose-to-ankle span and `athlete_height_m` (meters).
5. **Biomechanical Feature Extraction:** `BiomechanicalFeatureExtractor` computes the 6 raw sport-specific features (`takeoff_angle`, `horizontal_velocity`/`vertical_velocity`, `flight_time`/`com_peak_height`, etc.).
6. **Anonymization & Audit Trail:** Athlete IDs are hashed deterministically via SHA-256 (`ATH_<10-HEX>`) and written to `data/real_world_long_jump.csv` / `data/real_world_high_jump.csv` plus `data/real_world_ingestion_audit.json`.

---

## 3. Ground-Truth Annotation & Calibration Protocol

For valid real-world evaluation, **model predictions must never be used as ground truth**. Required reference measurements:

| Sport | Required Ground-Truth Measurements | Reference Instrument / Method | Units | Potential Error Sources |
|---|---|---|---|---|
| **Long Jump** | Actual jump distance, take-off board position, heel landing mark, take-off angle | Calibrated measuring tape / laser EDM from take-off board to nearest sand mark; side-view 60+ FPS camera for angle | meters (`m`), degrees (`°`) | Sand mark reading (±0.01 m), perspective parallax if camera is off-axis |
| **High Jump** | Official bar height, clearance outcome (`1` cleared / `0` missed), take-off & bar-clearance frames | Official crossbar height gauge; manual frame-level event annotation | meters (`m`), binary (`0/1`) | Bar sag/measurement tolerance (±0.005 m), occlusion near standards |
| **Camera Calibration** | Known vertical reference (`athlete_height_m` or calibration pole in plane of motion) | Standing calibration frame or 1 m / 2 m reference object at takeoff plane | `m / normalized_unit` | Out-of-plane movement, lens barrel distortion, variable webcam FPS |

### Ethics & Privacy
All self-recorded athlete videos must include signed informed consent, institutional/coach permission, and SHA-256 athlete ID anonymization before ingestion.

