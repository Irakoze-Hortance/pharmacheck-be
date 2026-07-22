"""
app/models/prediction.py
=========================
Pydantic schema for per-class model output probabilities.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class ClassProbability(BaseModel):
    """Model confidence for each class, always summing to ~1.0."""

    authentic: float = Field(..., ge=0.0, le=1.0)
    counterfeit: float = Field(..., ge=0.0, le=1.0)