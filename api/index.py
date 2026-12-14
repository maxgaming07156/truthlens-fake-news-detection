"""
Vercel Python Serverless Function entrypoint for TruthLens FastAPI backend.

Vercel automatically discovers and serves the ASGI `app` object from `api/index.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"

for path in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from backend.app import app  # noqa: E402, F401
