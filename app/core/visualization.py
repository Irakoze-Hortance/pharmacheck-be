"""
app/core/visualization.py
==========================
PNG chart generation for the analytics endpoints (/stats/heatmap,
/stats/heatmap/confidence).

IMPORTANT:
matplotlib.use("Agg") MUST be called before `pyplot` is imported, and before
any other code imports pyplot transitively. Without this, matplotlib tries
to auto-detect a GUI backend (TkAgg / Qt5Agg) which requires a display.
On headless servers (Render, Docker, CI) this can hang indefinitely at
import time — which blocks uvicorn from ever binding the port.
"""
from __future__ import annotations

import io
import logging
from collections import defaultdict
from datetime import datetime
from typing import List

import matplotlib
matplotlib.use("Agg")  # noqa: E402  — must precede pyplot import, no display on server

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

log = logging.getLogger(__name__)

_DAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_timestamp(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp, tolerating a trailing 'Z'."""
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _empty_placeholder_png(message: str, figsize: tuple = (8, 4)) -> bytes:
    """Return a small PNG with a centered message, used when there's no data."""
    fig, ax = plt.subplots(figsize=figsize, dpi=100)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=13, color="#666666")
    ax.axis("off")
    return _fig_to_png_bytes(fig)


def _fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)  # release memory — important under repeated requests
    buf.seek(0)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Public chart builders
# ---------------------------------------------------------------------------

def build_heatmap_png(records: List[dict]) -> bytes:
    """
    Scan-activity heatmap: day-of-week (rows) x hour-of-day (cols).
    Cell value = number of scans in that day/hour bucket.
    """
    if not records:
        return _empty_placeholder_png("No scan history yet.")

    counts = np.zeros((7, 24), dtype=int)

    for r in records:
        try:
            dt = _parse_timestamp(r["timestamp"])
        except (KeyError, ValueError) as exc:
            log.warning("Skipping record with bad timestamp: %s", exc)
            continue
        day_idx = dt.weekday()  # 0 = Monday
        hour_idx = dt.hour
        counts[day_idx, hour_idx] += 1

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=100)
    im = ax.imshow(counts, aspect="auto", cmap="YlOrRd")

    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)], fontsize=8)
    ax.set_yticks(range(7))
    ax.set_yticklabels(_DAY_LABELS)
    ax.set_xlabel("Hour of day (UTC)")
    ax.set_title("Scan activity heatmap")

    fig.colorbar(im, ax=ax, label="Scan count")
    fig.tight_layout()

    return _fig_to_png_bytes(fig)


def build_confidence_dist_png(records: List[dict]) -> bytes:
    """
    Histogram of model confidence scores, split by verdict
    (authentic vs counterfeit) so the two distributions are visually
    comparable.
    """
    if not records:
        return _empty_placeholder_png("No scan history yet.")

    by_verdict = defaultdict(list)
    for r in records:
        try:
            by_verdict[r["verdict"]].append(float(r["confidence"]))
        except (KeyError, ValueError, TypeError) as exc:
            log.warning("Skipping record with bad confidence/verdict: %s", exc)
            continue

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=100)

    bins = np.linspace(0.0, 1.0, 21)  # 5%-wide bins
    colors = {"authentic": "#2e7d32", "counterfeit": "#c62828"}

    for verdict, values in by_verdict.items():
        ax.hist(
            values,
            bins=bins,
            alpha=0.6,
            label=f"{verdict} (n={len(values)})",
            color=colors.get(verdict, "#607d8b"),
        )

    ax.set_xlabel("Confidence")
    ax.set_ylabel("Count")
    ax.set_title("Confidence distribution by verdict")
    ax.legend()
    fig.tight_layout()

    return _fig_to_png_bytes(fig)