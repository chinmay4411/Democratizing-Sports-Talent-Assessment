# Performance, Latency & Stability Benchmark Report

**Evidence Logs:** [qa_phase11_to_15_results.json](file:///C:/code/sports-biomechanics-ai/reports/logs/qa_phase11_to_15_results.json), [qa_phase6_to_10_results.json](file:///C:/code/sports-biomechanics-ai/reports/logs/qa_phase6_to_10_results.json), [long_jump_ridge_v3_metrics.json](file:///C:/code/sports-biomechanics-ai/models/long_jump_ridge_v3_metrics.json), [long_jump_optimized_metrics.json](file:///C:/code/sports-biomechanics-ai/models/long_jump_optimized_metrics.json), [high_jump_optimized_metrics.json](file:///C:/code/sports-biomechanics-ai/models/high_jump_optimized_metrics.json)

---

## 1. API Response Latency & Concurrency (Phase 15)

| Benchmark | Sample Count | Min (ms) | Median p50 (ms) | p95 (ms) | Max (ms) | Notes |
|---|---:|---:|---:|---:|---:|---|
| FastAPI `POST /predict` (warm PyTorch GPU inference) | 25 calls | 35.28 | 41.04 | 47.20 | 49.71 | First cold call took `924.51 ms`; warm calls consistently under `50 ms` |
| Flask `GET /api/v1/overview/stats` (SQLite aggregation) | 20 calls | 18.95 | 21.08 | 22.84 | 24.20 | Fast SQLite aggregation with SQLAlchemy session cleanup |
| Flask `GET /health` Concurrent Stress (`ThreadPoolExecutor`) | 16 parallel | N/A | N/A | N/A | N/A | `concurrent_flask_health_16x = PASS` (`16/16` HTTP 200) |

---

## 2. Offline ML Regressor Throughput

| Model | Features | Inference Speed (`ms/sample`) |
|---|---:|---:|
| `long_jump_ridge_v3.pkl` (`Ridge_v3`) | 16 | **0.067** |
| `long_jump_optimized.pkl` (`Optimized_StackingEnsemble`) | 16 | **54.261** |
| `high_jump_optimized.pkl` (`Optimized_StackingEnsemble`) | 16 | **68.028** |

---

## 3. End-to-End Video & Pose Processing Latency

| Pipeline / Video Case | Frames Processed | Measured Wall Time | Effective Speed / Bottleneck |
|---|---:|---:|---|
| MediaPipe Pose loop (`20261023_000651_live_recorded.webm`) | 90 | ~6,650 ms | **13.54 FPS** on CPU XNNPACK delegate |
| Full Flask `POST /analyze` (`ui_sample_jump.mp4`, Long Jump) | 35 | **5,243.74 ms** | Pose extraction + 3 Matplotlib PNGs (`trajectory`, `angles`, `radar`) + DB commit |
| Full Flask `POST /analyze` (`ui_sample_jump.mp4`, High Jump) | 35 | **5,501.22 ms** | Pose extraction + 3 Matplotlib PNGs + DB commit |
| Full Flask `POST /analyze` (`20261024_114130_live_recorded.webm`) | 498 | **40,408.13 ms** | Dominant cost is frame-by-frame CPU MediaPipe inference |
| Negative invalid `.mp4` / `25 B .webm` stub rejection | 0 | **~660 – 2,290 ms** | Rejected cleanly with HTTP 400 |
| Full `pytest tests/` suite (206 tests) | 206 tests | **57,450 ms** (`57.45s`) | 0 failures, 0 skipped |

---

## 4. Process Memory & CPU Utilization Stability

Measured across Phases 11–15 (45+ API calls + 16 concurrent threads + isolated SQLite CRUD tests):
- **Process RSS Before Stress:** `1,018.49 MB`
- **Process RSS After Stress:** `1,019.64 MB`
- **Net RSS Growth:** **`+1.15 MB`** (no memory leak or Matplotlib GUI object retention after `Agg` fix)
- **Process CPU Delta:** `1.344 s` user CPU, `0.250 s` system CPU
- **Matplotlib Thread-Safety Fix Impact:** Pre-fix multi-threaded Flask requests crashed on teardown with `Tcl_AsyncDelete` under `TkAgg`. Switching [src/visualization.py](file:///C:/code/sports-biomechanics-ai/src/visualization.py) to `matplotlib.use("Agg")` resolved all thread/memory instability.
