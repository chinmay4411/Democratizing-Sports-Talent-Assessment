"""
Launch the Athlete Performance Prediction API server.
"""
import uvicorn
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  [API] ATHLETE PERFORMANCE PREDICTION API")
    print("=" * 55)
    print("  POST /predict  - Single sequence prediction")
    print("  POST /analyze  - Batch analysis + ranking")
    print("  GET  /health   - Health check")
    print("  GET  /docs     - Interactive API docs")
    print("=" * 55 + "\n")

    uvicorn.run(
        "src.pipeline.api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
