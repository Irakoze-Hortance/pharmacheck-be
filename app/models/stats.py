"""
app/models/stats.py
=====================
Pydantic schema for GET /stats.
"""
from __future__ import annotations

from typing import Dict, Optional

from pydantic import BaseModel, Field


class StatsResponse(BaseModel):
    total_scans: int
    authentic_count: int
    counterfeit_count: int
    counterfeit_rate_pct: float = Field(..., description="Counterfeit scans as a percentage of total")
    scans_today: int = Field(..., description="Scans performed today")
    authentic_rate_pct: float = Field(..., description="Authentic scans as a percentage of total")
    avg_confidence: Optional[float] = Field(None, description="Mean confidence score across all scans")
    avg_inference_ms: Optional[float] = Field(None, description="Mean inference time in milliseconds")
    avg_similarity_score: Optional[float] = Field(None, description="Mean similarity score across all scans")
    verdict_distribution: Dict[str, int] = Field(default_factory=dict, description="Counts grouped by verdict class")