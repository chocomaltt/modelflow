from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

DATA_DIR = Path(os.environ.get("MODELFLOW_DATA_DIR", str(PROJECT_ROOT / "data"))).resolve()
DATASETS_DIR = DATA_DIR / "datasets"
JOBS_DIR = DATA_DIR / "jobs"

DIR_MODE = 0o700
FILE_MODE = 0o600

MAX_DOWNLOAD_MB = int(os.environ.get("MODELFLOW_MAX_DOWNLOAD_MB", "250"))
MAX_DOWNLOAD_BYTES = MAX_DOWNLOAD_MB * 1024 * 1024

MAX_PREPARE_BYTES = int(os.environ.get("MODELFLOW_MAX_PREPARE_BYTES", str(512 * 1024 * 1024)))
MAX_TOTAL_PARAMS = int(os.environ.get("MODELFLOW_MAX_TOTAL_PARAMS", "500000000"))
MAX_QUEUED_JOBS = int(os.environ.get("MODELFLOW_MAX_QUEUED_JOBS", "32"))

DOWNLOAD_CONNECT_TIMEOUT_SEC = float(os.environ.get("MODELFLOW_DOWNLOAD_CONNECT_TIMEOUT_SEC", "15"))
DOWNLOAD_READ_TIMEOUT_SEC = float(os.environ.get("MODELFLOW_DOWNLOAD_READ_TIMEOUT_SEC", "30"))
DOWNLOAD_TOTAL_TIMEOUT_SEC = float(os.environ.get("MODELFLOW_DOWNLOAD_TOTAL_TIMEOUT_SEC", "180"))
HF_INFO_TIMEOUT_SEC = float(os.environ.get("MODELFLOW_HF_INFO_TIMEOUT_SEC", "15"))

EXPORT_TIMEOUT_SEC = float(os.environ.get("MODELFLOW_EXPORT_TIMEOUT_SEC", "600"))
TRAIN_TIMEOUT_SEC = float(os.environ.get("MODELFLOW_TRAIN_TIMEOUT_SEC", "21600"))

DEBUG = os.environ.get("MODELFLOW_DEBUG", "").strip().lower() in ("1", "true", "yes")
_raw_hosts = os.environ.get("MODELFLOW_ALLOWED_HOSTS", "127.0.0.1,localhost,[::1]")
ALLOWED_HOSTS: list[str] = [h.strip() for h in _raw_hosts.split(",") if h.strip()] or [
    "127.0.0.1",
    "localhost",
    "[::1]",
]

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


def ensure_private_dir(path: Path) -> Path:
    """Create directory (and parents) and explicitly enforce 0o700 regardless of ambient umask."""
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, DIR_MODE)
    except OSError:
        pass
    return path


def chmod_private_file(path: Path) -> Path:
    """Explicitly enforce 0o600 on a written file regardless of ambient umask."""
    try:
        os.chmod(path, FILE_MODE)
    except OSError:
        pass
    return path


def ensure_data_subdir(target: Path) -> Path:
    """Ensure target directory (and DATA_DIR when target is directly inside it) exists with 0o700 mode."""
    if target.parent == DATA_DIR:
        ensure_private_dir(DATA_DIR)
    return ensure_private_dir(target)
