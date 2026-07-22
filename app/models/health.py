"""
app/models/health.py
======================
Pydantic schema for GET /health.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_backend: str = Field(..., description="tflite-int8 | keras | pixel-similarity")
    model_version: str
    mongo_connected: bool
    observations_count: int
    indexed_images: int
    uptime_s: float
    timestamp: str