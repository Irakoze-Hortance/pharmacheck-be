"""
app/routes/history.py
=====================
Scan history routes backed by MongoDB:
  GET    /history                    — paginated list, newest first
  GET    /history/{observation_id}   — single observation detail
  DELETE /history/{observation_id}   — remove one observation
"""
from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query

from app.core.database import delete_one, fetch_observations, fetch_one
from app.models import ClassProbability, ObservationResponse

router = APIRouter(tags=["History"])


def _read_probabilities(doc: dict) -> Optional[ClassProbability]:
    authentic = doc.get("prob_authentic")
    counterfeit = doc.get("prob_counterfeit")
    if authentic is None and counterfeit is None:
        return None
    return ClassProbability(
        authentic=float(authentic or 0.0),
        counterfeit=float(counterfeit or 0.0),
    )


@router.get("/history", response_model=List[ObservationResponse])
def history(
    skip:    int           = Query(0,   ge=0,   description="Records to skip (pagination)"),
    limit:   int           = Query(100, ge=1, le=500, description="Max records to return"),
    verdict: Optional[str] = Query(None, description="Filter by 'authentic' or 'counterfeit'"),
) -> List[ObservationResponse]:
    """
    Return scan observations in reverse-chronological order.
    Supports cursor-style pagination via `skip` and `limit`,
    and optional filtering by CNN verdict.
    """
    docs = fetch_observations(verdict=verdict, skip=skip, limit=limit)
    return [
        ObservationResponse(
            observation_id      = d["observation_id"],
            timestamp           = d["timestamp"],
            query_filename      = d["query_filename"],
            best_match_filename = d.get("best_match_filename", ""),
            best_match_split    = d.get("best_match_split",    ""),
            similarity_score    = d.get("similarity_score",    0.0),
            verdict             = d.get("verdict"),
            confidence          = d.get("confidence"),
            probabilities       = _read_probabilities(d),
            inspector_id        = d.get("inspector_id"),
            status              = d.get("status", "completed"),
        )
        for d in docs
    ]


@router.get("/history/{observation_id}", response_model=ObservationResponse)
def history_detail(observation_id: str) -> ObservationResponse:
    """Retrieve a single observation by its ID."""
    doc = fetch_one(observation_id)
    if not doc:
        raise HTTPException(
            status_code=404,
            detail=f"Observation '{observation_id}' not found.",
        )
    return ObservationResponse(
        observation_id      = doc["observation_id"],
        timestamp           = doc["timestamp"],
        query_filename      = doc["query_filename"],
        best_match_filename = doc.get("best_match_filename", ""),
        best_match_split    = doc.get("best_match_split",    ""),
        similarity_score    = doc.get("similarity_score",    0.0),
        verdict             = doc.get("verdict"),
        confidence          = doc.get("confidence"),
        probabilities       = _read_probabilities(doc),
        inspector_id        = doc.get("inspector_id"),
        status              = doc.get("status", "completed"),
    )


@router.delete("/history/{observation_id}")
def history_delete(observation_id: str) -> dict:
    """
    Permanently delete a single observation from MongoDB.
    Returns the deleted ID for confirmation.
    """
    if not delete_one(observation_id):
        raise HTTPException(
            status_code=404,
            detail=f"Observation '{observation_id}' not found.",
        )
    return {"deleted": observation_id}
