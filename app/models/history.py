"""
app/models/history.py
=======================
Pydantic schemas for the /history endpoints.

ObservationSummary — lightweight, used for list views (GET /history).
ObservationDetail  — full record, used for single-item views
                      (GET /history/{observation_id}).
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from app.models.prediction import ClassProbability


class ObservationSummary(BaseModel):
    observation_id: str
    timestamp: str
    query_filename: str
    verdict: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class ObservationDetail(BaseModel):
    observation_id: str
    timestamp: str
    query_filename: str
    verdict: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: ClassProbability
    inference_ms: float
    model_version: str
    inspector_id: Optional[str] = None