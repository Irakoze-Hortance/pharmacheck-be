"""
app/routes/analytics.py
========================
Read-only analytics routes:
  GET /stats              — aggregate scan statistics
  GET /heatmap            — similarity heatmap PNG by dataset split
"""
from __future__ import annotations

from collections import Counter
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


def _resolved_verdict(doc: dict) -> str | None:
    verdict = doc.get("verdict")
    if verdict in {"authentic", "counterfeit"}:
        return verdict

    authentic = doc.get("prob_authentic")
    counterfeit = doc.get("prob_counterfeit")
    if isinstance(authentic, (int, float)) and isinstance(counterfeit, (int, float)):
        return "authentic" if authentic >= counterfeit else "counterfeit"

    return None


@router.get("/stats", response_model=StatsResponse)


def stats() -> StatsResponse:
    """
    Aggregate statistics across all observations:
    - Total scans
    - Authentic/counterfeit counts
    - Rates
    - Today's scans
    - Average confidence
    - Average inference time (if field exists)
    - Average similarity score
    - Verdict distribution
    """

    today = datetime.now(timezone.utc).date().isoformat()

    try:
        from app.core.database import get_collection

        col = get_collection()

        docs = list(
            col.find(
                {},
                {
                    "_id": 0,
                    "timestamp": 1,
                    "verdict": 1,
                    "confidence": 1,
                    "prob_authentic": 1,
                    "prob_counterfeit": 1,
                    "similarity_score": 1,
                    "inference_ms": 1,
                },
            )
        )

        total = len(docs)

        verdict_distribution = Counter(
            verdict
            for verdict in (_resolved_verdict(d) for d in docs)
            if verdict is not None
        )

        auth_n = verdict_distribution.get("authentic", 0)
        count_n = verdict_distribution.get("counterfeit", 0)

        today_n = sum(
            1
            for d in docs
            if str(d.get("timestamp", "")).startswith(today)
        )

        confidences = [
            d["confidence"]
            for d in docs
            if isinstance(d.get("confidence"), (int, float))
        ]

        similarities = [
            d["similarity_score"]
            for d in docs
            if isinstance(d.get("similarity_score"), (int, float))
        ]

        inference_times = [
            d["inference_ms"]
            for d in docs
            if isinstance(d.get("inference_ms"), (int, float))
        ]

        avg_confidence = (
            round(sum(confidences) / len(confidences), 4)
            if confidences
            else None
        )

        avg_similarity_score = (
            round(sum(similarities) / len(similarities), 4)
            if similarities
            else None
        )

        avg_inference_ms = (
            round(sum(inference_times) / len(inference_times), 2)
            if inference_times
            else None
        )

    except HTTPException:
        total = auth_n = count_n = today_n = 0
        avg_confidence = None
        avg_similarity_score = None
        avg_inference_ms = None
        verdict_distribution = Counter()

    return StatsResponse(
        total_scans=total,
        authentic_count=auth_n,
        counterfeit_count=count_n,
        counterfeit_rate_pct=round((count_n / total) * 100, 2) if total else 0.0,
        authentic_rate_pct=round((auth_n / total) * 100, 2) if total else 0.0,
        scans_today=today_n,
        avg_confidence=avg_confidence,
        avg_inference_ms=avg_inference_ms,
        avg_similarity_score=avg_similarity_score,
        verdict_distribution=dict(verdict_distribution),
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