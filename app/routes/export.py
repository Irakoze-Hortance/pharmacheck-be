"""
app/routes/export.py
====================
Data export routes:
  GET /export/csv    — full history as CSV download
  GET /export/json   — full history as JSON download
"""
from __future__ import annotations

import csv
import io
import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.core.database import fetch_observations

router = APIRouter(tags=["Export"])

_CSV_FIELDS = [
    "observation_id", "timestamp", "query_filename",
    "best_match_filename", "best_match_split", "similarity_score",
    "verdict", "confidence", "prob_authentic", "prob_counterfeit",
    "inference_ms", "model_version", "inspector_id",
]


@router.get(
    "/export/csv",
    responses={200: {"content": {"text/csv": {}}}},
    summary="Download full scan history as CSV",
)
def export_csv() -> StreamingResponse:
    """Stream all observations as a UTF-8 CSV file."""
    docs = fetch_observations(limit=50_000)
    if not docs:
        raise HTTPException(status_code=404, detail="No observations to export.")

    def _generate():
        sio    = io.StringIO()
        writer = csv.DictWriter(sio, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for doc in docs:
            writer.writerow(doc)
        yield sio.getvalue().encode("utf-8")

    return StreamingResponse(
        _generate(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=pharmacheck_history.csv"},
    )


@router.get(
    "/export/json",
    responses={200: {"content": {"application/json": {}}}},
    summary="Download full scan history as JSON",
)
def export_json() -> StreamingResponse:
    """Stream all observations as a pretty-printed JSON file."""
    docs = fetch_observations(limit=50_000)
    if not docs:
        raise HTTPException(status_code=404, detail="No observations to export.")

    def _generate():
        yield json.dumps(docs, indent=2, ensure_ascii=False).encode("utf-8")

    return StreamingResponse(
        _generate(),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=pharmacheck_history.json"},
    )
