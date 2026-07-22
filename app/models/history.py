"""
app/models/history.py
=======================
Pydantic schema for the /history endpoints.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from app.models.prediction import ClassProbability


class ObservationResponse(BaseModel):
    """Observation summary returned by /history endpoints."""

    observation_id: str
    timestamp: str
    query_filename: str
    best_match_filename: str
    best_match_split: str
    similarity_score: float
    verdict: Optional[str] = None
    confidence: Optional[float] = None
    probabilities: Optional[ClassProbability] = None
    inspector_id: Optional[str] = None
    status: str = Field(default="completed", description="completed | pending")