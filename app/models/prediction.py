"""
app/models/prediction.py
=========================
Pydantic schemas for model inference / matching output.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ClassProbability(BaseModel):
    """Per-class sigmoid probability from the CNN head."""

    authentic: float = Field(..., ge=0.0, le=1.0, description="Probability of authentic packaging")
    counterfeit: float = Field(..., ge=0.0, le=1.0, description="Probability of counterfeit packaging")


class MatchResult(BaseModel):
    """Full prediction result returned by /predict and /camera/predict."""

    observation_id: str
    timestamp: str
    query_filename: str
    # Pixel-similarity fields (baseline) — always populated
    best_match_filename: str
    best_match_split: str
    best_match_labels: Dict[str, int]
    similarity_score: float
    top_5_matches: List[Dict[str, Any]]
    # CNN fields (populated when a trained model is available)
    verdict: Optional[str] = None
    confidence: Optional[float] = None
    probabilities: Optional[ClassProbability] = None
    inference_ms: Optional[float] = None
    status: str = Field(default="completed", description="completed | pending")
    scope_note: str = Field(
        default="Packaging-level verification only. Not a chemical analysis.",
        description="Scope reminder included with every response.",
    )