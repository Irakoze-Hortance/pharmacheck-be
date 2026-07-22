"""
app/config.py
=============
Single source of truth for all environment-driven configuration.
Loaded once at import time; every other module imports from here.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()

def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default

def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default


# ── Paths ──────────────────────────────────────────────────────────────────
DATA_ROOT    = Path(_env("DATA_ROOT",    "/data/Counterfeit_med_detection.v4i.multiclass"))
ARTIFACT_DIR = Path(_env("ARTIFACT_DIR", "/data/artifacts"))
MODEL_TFLITE = ARTIFACT_DIR / _env("MODEL_TFLITE_NAME", "pharmacheck_mobilenetv3.tflite")
MODEL_KERAS  = ARTIFACT_DIR / _env("MODEL_KERAS_NAME",  "pharmacheck_mobilenetv3.keras")
PENDING_CAPTURE_DIR = Path(_env("PENDING_CAPTURE_DIR", str(ARTIFACT_DIR / "pending_captures")))

# ── Inference ──────────────────────────────────────────────────────────────
IMG_SIZE         = (_env_int("IMG_WIDTH", 224), _env_int("IMG_HEIGHT", 224))
CONF_THRESHOLD   = max(_env_float("CONF_THRESHOLD", 0.95), 0.95)
MAX_BATCH_IMAGES = _env_int("MAX_BATCH_IMAGES", 20)
MAX_IMAGE_BYTES  = _env_int("MAX_IMAGE_BYTES", 10 * 1024 * 1024)
CLASS_NAMES      = ["authentic", "counterfeit"]
SPLITS           = ["train", "valid", "test"]
ALLOWED_MIME     = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

# ── MongoDB ────────────────────────────────────────────────────────────────
MONGO_URI        = _env("MONGO_URI",         "mongodb+srv://hirakoze_db_user:5DZIHCcduTTzEsFn@pharmacheck.aerikip.mongodb.net/?appName=pharmacheck")
MONGO_DB         = _env("MONGO_DB_NAME",     "pharmacheck")
COL_OBSERVATIONS = _env("MONGO_COLLECTION_OBSERVATIONS", "observations")
MONGO_TIMEOUT_MS = _env_int("MONGO_TIMEOUT_MS", 5000)

# ── API server ─────────────────────────────────────────────────────────────
APP_VERSION  = _env("APP_VERSION", "2.1.0")
CORS_ORIGINS = [o.strip() for o in _env("CORS_ORIGINS", "*").split(",")]
LOG_LEVEL    = _env("LOG_LEVEL", "INFO").upper()

# ── Logging (configured here; all modules use logging.getLogger(__name__)) ─
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
