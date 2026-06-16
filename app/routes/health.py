"""
app/routes/health.py
====================
  GET /health  — server status, model info, MongoDB connectivity
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

from fastapi import APIRouter

from app.core import inference
from app.core.database import count_documents
from app.core.scanner import DATASET_INDEX
from app.models import HealthResponse

router = APIRouter(tags=["Utility"])

_SERVER_START = time.time()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """
    Returns current server status including:
    - Active model backend and version
    - MongoDB connectivity and observation count
    - Dataset index size
    - Server uptime
    """
    mongo_ok  = False
    obs_count = 0
    try:
        obs_count = count_documents()
        mongo_ok  = True
    except Exception:
        pass

    return HealthResponse(
        status             = "ok",
        model_backend      = inference.MODEL_BACKEND,
        model_version      = inference.MODEL_VERSION,
        mongo_connected    = mongo_ok,
        observations_count = obs_count,
        indexed_images     = len(DATASET_INDEX),
        uptime_s           = round(time.time() - _SERVER_START, 1),
        timestamp          = datetime.now(timezone.utc).isoformat(),
    )
