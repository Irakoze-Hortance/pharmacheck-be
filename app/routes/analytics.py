"""
app/routes/analytics.py
========================
Read-only analytics routes:
  GET /stats              — aggregate scan statistics
  GET /heatmap            — similarity heatmap PNG by dataset split
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from app.config import SPLITS
from app.core.database import count_documents, fetch_observations
from app.models import StatsResponse

log = logging.getLogger(__name__)
router = APIRouter(tags=["Analytics"])


@router.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    """
    Aggregate statistics across all MongoDB observations:
    counterfeit rate, per-verdict counts, and today's scan total.
    """
    today = datetime.now(timezone.utc).date().isoformat()
    try:
        from app.core.database import get_collection
        col     = get_collection()
        total   = col.count_documents({})
        auth_n  = col.count_documents({"verdict": "authentic"})
        count_n = col.count_documents({"verdict": "counterfeit"})
        today_n = col.count_documents({"timestamp": {"$regex": f"^{today}"}})
    except HTTPException:
        total = auth_n = count_n = today_n = 0

    return StatsResponse(
        total_scans          = total,
        authentic_count      = auth_n,
        counterfeit_count    = count_n,
        counterfeit_rate_pct = round(count_n / total * 100, 2) if total else 0.0,
        scans_today          = today_n,
        authentic_rate_pct   = round(auth_n / total * 100, 2) if total else 0.0,
        avg_confidence_authentic = None,  # Could be implemented with an aggregation query
        avg_confidence_counterfeit = None, # Could be implemented with an aggregation query
    )


@router.get(
    "/heatmap",
    responses={200: {"content": {"image/png": {}}}},
    summary="Similarity heatmap by dataset split (PNG)",
)
def heatmap() -> Response:
    """
    Return a PNG heatmap showing mean similarity scores grouped by
    dataset split (train / valid / test).
    """
    docs = fetch_observations(limit=1_000)
    if not docs:
        raise HTTPException(status_code=404, detail="No scan history found.")

    rows = []
    for split in SPLITS:
        sims = [d["similarity_score"] for d in docs if d.get("best_match_split") == split]
        if sims:
            rows.append([split, len(sims), float(np.mean(sims)), float(np.max(sims))])

    if not rows:
        raise HTTPException(status_code=404, detail="No split data to visualise.")

    values = np.array([[r[2]] for r in rows])
    labels = [r[0] for r in rows]

    fig, ax = plt.subplots(figsize=(8, max(3, 0.6 * len(labels))))
    hm = ax.imshow(values, cmap="Reds", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_title("Similarity Heatmap by Dataset Split", fontweight="bold")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xticks([0])
    ax.set_xticklabels(["similarity"])
    for i, row in enumerate(rows):
        ax.text(
            0, i,
            f"n={row[1]}\nbest={row[3]:.3f}",
            ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75),
        )
    fig.colorbar(hm, ax=ax, label="Mean similarity")
    fig.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Response(content=buf.getvalue(), media_type="image/png")
