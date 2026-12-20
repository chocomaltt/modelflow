from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

DATA_DIR = Path(os.environ.get("MODELFLOW_DATA_DIR", str(PROJECT_ROOT / "data"))).resolve()
DATASETS_DIR = DATA_DIR / "datasets"
JOBS_DIR = DATA_DIR / "jobs"

MAX_DOWNLOAD_MB = int(os.environ.get("MODELFLOW_MAX_DOWNLOAD_MB", "1024"))
MAX_DOWNLOAD_BYTES = MAX_DOWNLOAD_MB * 1024 * 1024

TF_PYTHON = os.environ.get(
    "MODELFLOW_TF_PYTHON",
    str(BACKEND_DIR / "runtimes" / "tf" / ".venv" / "bin" / "python"),
)
TORCH_PYTHON = os.environ.get(
    "MODELFLOW_TORCH_PYTHON",
    str(BACKEND_DIR / "runtimes" / "torch" / ".venv" / "bin" / "python"),
)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
