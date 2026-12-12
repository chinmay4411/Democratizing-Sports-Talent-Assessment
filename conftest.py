"""
Root conftest.py — ensures src/ is on the Python path for all tests,
so every test file can import from `src.pipeline.*` and `src.*` without
manually patching sys.path.
"""
import sys
from pathlib import Path

# Make the project root and src/ importable everywhere
_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / "src"

for _p in (_ROOT, _SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
