# API, Video Processing & Database Audit Report

**Evidence Logs:** [qa_phase11_to_15_results.json](file:///C:/code/sports-biomechanics-ai/reports/logs/qa_phase11_to_15_results.json), [qa_phase7_and_8_post.json](file:///C:/code/sports-biomechanics-ai/reports/logs/qa_phase7_and_8_post.json), [qa_phase6_to_10_results.json](file:///C:/code/sports-biomechanics-ai/reports/logs/qa_phase6_to_10_results.json)

---

## 1. FastAPI Service ([src/pipeline/api.py](file:///C:/code/sports-biomechanics-ai/src/pipeline/api.py)) — **9/9 PASS (Post-Fix)**

| Endpoint | Test Case | Expected | Actual | Latency (ms) | Verified Outcome / Fix Note |
|---|---|---:|---:|---:|---|
| `GET /health` | Service & GPU model health | 200 | 200 | 3.15 | `status=ok`, `device=cuda`, `model_parameters=451044` |
| `POST /predict` | Valid `(30, 17, 3)` pose array | 200 | 200 | 924.51* | Returns `distance=0.974` + component scores (*cold start on 1st call; warm `p50=41.04 ms`) |
| `POST /predict` | Bad joint dimension `(30, 5, 3)` | 400 | 400 | 4.32 | Clean error `"Expected shape (T, 17, 3), got (30, 5, 3)"` |
| `POST /predict` | Missing `poses` payload field | 422 | 422 | 2.72 | Pydantic validation rejection |
| `POST /predict` | Zero `fps = 0.0` edge case | 400/422 | **422** | 6.57 | **Fixed:** Pre-fix raised `ZeroDivisionError` (500); now `gt=0.0` returns `"Input should be greater than 0"` |
| `POST /analyze` | Multi-athlete batch ranking (`n=2`) | 200 | 200 | 78.07 | Returns sorted rankings & `growth_potential` |
| `GET /evaluations` | Query evaluation log (`limit=5`) | 200 | 200 | 5.81 | JSON evaluation records returned |
| `POST /evaluations` | Incomplete JSON payload | 422 | 422 | 3.00 | Pydantic schema rejection |
| `POST /predict` | Case D: Simulated unloaded model (`None`) | 503 | 503 | 5.26 | Graceful `"Model not loaded"` (HTTP 503) |

---

## 2. Flask Backend ([app.py](file:///C:/code/sports-biomechanics-ai/app.py)) — **22/22 PASS**

| Endpoint | Test Case | Expected | Actual | Latency (ms) |
|---|---|---:|---:|---:|
| `GET /` | API capability index | 200 | 200 | 1.95 |
| `GET /app` | Built Vite frontend entry HTML | 200 | 200 | 102.01 |
| `GET /assets/index-DewEqQBy.js` | Built JS bundle delivery | 200 | 200 | 2.73 |
| `GET /health` | Flask server readiness | 200 | 200 | 0.96 |
| `GET /models/info` | Model metrics & metadata catalog | 200 | 200 | 23.51 |
| `GET /api/v1/overview/stats` | Aggregated DB stats | 200 | 200 | 90.67 |
| `GET /api/v1/athletes` | Athlete roster JSON | 200 | 200 | 3.53 |
| `GET /api/v1/sessions` | Live session list | 200 | 200 | 13.57 |
| `GET /api/v1/assessments/history` | Saved jump assessment history | 200 | 200 | 17.34 |
| `GET /api/v1/assessments/nonexistent_id_999` | Nonexistent assessment ID | 404 | 404 | 2.76 |
| `GET /output/missing_file_xyz.png` | Missing plot asset | 404 | 404 | 0.96 |
| `GET /uploads/missing_file_xyz.webm` | Missing video file | 404 | 404 | 0.77 |
| `GET /api/v1/evaluations?limit=5` | Stored real/synthetic evaluations | 200 | 200 | 2.22 |
| `GET /api/v1/auth/me` | Unauthenticated user lookup | 401 | 401 | 0.52 |
| `GET /api/v1/athletes/profile` | Unauthenticated profile lookup | 401 | 401 | 0.45 |
| `POST /api/v1/auth/register` | Invalid email rejected | 400 | 400 | <1 |
| `POST /api/v1/auth/login` | Bad credentials rejected | 401 | 401 | <1 |
| `POST /api/v1/athletes` | Missing athlete name rejected | 400 | 400 | <1 |
| `POST /api/v1/sessions/upload` | Missing multipart file rejected | 400 | 400 | <1 |
| `POST /api/v1/evaluations` | Incomplete evaluation body rejected | 400 | 400 | <1 |
| `POST /train` | Invalid `sport` rejected | 400 | 400 | <1 |
| `POST /analyze` | Case D: Missing model folder simulated | 500 | 500 | 1970.54 |

---

## 3. Video Upload & Feature Edge Cases — **6/6 Feature + 7/7 Negative Upload PASS (Post-Fix)**

### Feature Extraction Edge Verification ([qa_phase7_and_8_post.json](file:///C:/code/sports-biomechanics-ai/reports/logs/qa_phase7_and_8_post.json))

- `utils.calculate_angle_90_and_180`: `90.0°`, `180.0°` (fixed collinear float overshoot `179.9838°` -> `180.0°`) — **PASS**
- `extract_long_jump_controlled_projectile`: Flight time `0.6667 s` matching expected `20 / 30 s`, `has_nan = false` — **PASS**
- `missing_shoulders_long_jump`: `[20.0, 0.0, 0.0, 0.0, 0.5, 0.0]` without crashing — **PASS**
- `missing_right_shoulder_high_jump`: `[20.0, 0.0, 0.5, 168.58, 0.0, 0.0]` without `TypeError` — **PASS**
- `zero_fps_initialization`: Cleanly raises `ValueError: fps must be a positive finite number, got 0.0` — **PASS**
- `advanced_lj_and_3d_physics_features`: `15` advanced LJ features & `phys_3d_shape = [15]`, `has_nan = false` — **PASS**

### Negative `/analyze` Upload Handling

| Edge Case | Pre-Fix HTTP | Post-Fix HTTP | Path Leak? | Sanitized Error Message |
|---|---:|---:|---|---|
| Degenerate `25 B` `.webm` stub | 500 (Leaked `C:\...`) | **400** | No | `"Unable to read uploaded video file. It may be corrupted, empty, or unsupported."` |
| Black frames MP4 (no person) | 400 | **400** | No | `"Insufficient pose data extracted. Ensure clear athlete visibility."` |
| Black frames AVI (no person) | 400 | **400** | No | `"Insufficient pose data extracted. Ensure clear athlete visibility."` |
| Ultra-short 2-frame MP4 | 400 | **400** | No | `"Insufficient pose data extracted. Ensure clear athlete visibility."` |
| Corrupted bytes MP4 | 500 (Leaked `C:\...`) | **400** | No | `"Unable to read uploaded video file. It may be corrupted, empty, or unsupported."` |
| Empty `0 B` MP4 | 500 (Leaked `C:\...`) | **400** | No | `"Unable to read uploaded video file. It may be corrupted, empty, or unsupported."` |
| Invalid `.txt` upload | 400 | **400** | No | `"Invalid file type. Use MP4, AVI, MOV, or WEBM"` |

---

## 4. Database Schema & Integrity Audit (Phase 12) — **6/6 PASS**

Executed on an isolated temporary SQLite database (`crud_total_ms = 930.79 ms`):
- Verified all **7 SQLAlchemy ORM tables** (`users`, `athlete_profiles`, `assessments`, `biomechanical_metrics`, `assessment_reports`, `training_sessions`, `model_versions`).
- `user_insert_and_duplicate_email_blocked` (SQLite `IntegrityError` verified): **PASS**
- `profile_upsert_update`: **PASS**
- `assessment_create_read_consistency_timestamps` (non-null timestamps + `athlete_name` serialization): **PASS**
- `session_and_overview_aggregation`: **PASS**
- `cascade_delete_user_cleans_assessments`: **PASS**
- `evaluation_logger_insert_read_error_calc` + Windows `unlink()` handle closure test: **PASS**
