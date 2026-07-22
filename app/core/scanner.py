"""
app/core/scanner.py
=====================
Orchestration layer tying together decoding, similarity search, inference,
and persistence for the /predict and /camera/* routes. Routes stay thin;
this module owns the actual "what happens when a scan comes in" logic.

    run_scan()               decode -> similarity search -> inference
                             -> persist (Mongo + history.json) -> MatchResult
    create_pending_capture() offline capture -> save to disk, defer everything
    preprocess_for_preview() decode -> brightness-adjust -> PIL.Image (debug)
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from PIL import Image

from app.config import PENDING_CAPTURE_DIR
from app.core.database import insert_observation
from app.core.history import append_observation
from app.core.inference import run_inference
from app.core.preprocessing import decode_image, enhance_for_preview
from app.core.similarity import find_matches
from app.models import ClassProbability, MatchResult

log = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_observation_id() -> str:
    return uuid.uuid4().hex


def run_scan(
    raw: bytes,
    filename: str,
    inspector_id: Optional[str] = None,
) -> MatchResult:
    """
    Full synchronous scan pipeline:
    decode -> similarity search (always) -> CNN inference -> persist -> respond.

    Persists to MongoDB via database.insert_observation() (the system of
    record), and mirrors the write to history.json via core.history so
    /history, /stats, and /export — which currently read from the flat
    file, not Mongo — see the same data. Drop the append_observation()
    call if you'd rather those endpoints read from Mongo directly.
    """
    image = decode_image(raw)

    # --- Similarity search: always runs, independent of model backend ---
    top_matches = find_matches(image, top_k=5)
    if top_matches:
        best = top_matches[0]
        best_match_filename = best["filename"]
        best_match_split = best["split"]
        best_match_labels = best["labels"]
        similarity_score = best["similarity_score"]
    else:
        # No reference dataset available — degrade gracefully rather than 500.
        log.warning("Similarity index empty; best_match fields will be placeholders.")
        best_match_filename = "unavailable"
        best_match_split = "unavailable"
        best_match_labels = {}
        similarity_score = 0.0

    # --- CNN inference ---
    verdict, confidence, probs, inference_ms = run_inference(image)

    from app.core.inference import MODEL_VERSION  # live value, read at call time

    observation_id = _new_observation_id()
    timestamp = _now_iso()

    record = {
        "observation_id": observation_id,
        "timestamp": timestamp,
        "query_filename": filename,
        "best_match_filename": best_match_filename,
        "best_match_split": best_match_split,
        "best_match_labels": best_match_labels,
        "similarity_score": similarity_score,
        "verdict": verdict,
        "confidence": confidence,
        "prob_authentic": probs.authentic,
        "prob_counterfeit": probs.counterfeit,
        "inference_ms": inference_ms,
        "model_version": MODEL_VERSION,
        "inspector_id": inspector_id,
        "status": "completed",
    }

    # NOTE: insert_observation() -> pymongo's insert_one() mutates the dict
    # it's given, injecting a non-JSON-serializable `_id` (ObjectId). Pass a
    # copy here so that mutation never leaks into `record`, which we still
    # need to hand to append_observation() (and which backs the MatchResult
    # below) as a plain, JSON-safe dict.
    try:
        insert_observation(dict(record))
    except HTTPException:
        log.error("Mongo write failed for observation_id=%s; continuing.", observation_id)

    try:
        append_observation(record)
    except HTTPException as exc:
        log.warning("Local history write failed for observation_id=%s: %s", observation_id, exc.detail)

    return MatchResult(
        observation_id=observation_id,
        timestamp=timestamp,
        query_filename=filename,
        best_match_filename=best_match_filename,
        best_match_split=best_match_split,
        best_match_labels=best_match_labels,
        similarity_score=similarity_score,
        top_5_matches=top_matches,
        verdict=verdict,
        confidence=confidence,
        probabilities=ClassProbability(
            authentic=probs.authentic,
            counterfeit=probs.counterfeit,
        ),
        inference_ms=inference_ms,
        status="completed",
    )


def create_pending_capture(
    raw: bytes,
    filename: str,
    inspector_id: Optional[str] = None,
) -> MatchResult:
    """
    Persist an offline camera capture to disk without running inference or
    similarity search. Assumption: "offline_capture=True" means the device
    had no connectivity at capture time, so neither Mongo nor a fresh
    similarity/model computation is assumed reachable/necessary right now —
    a later sync job is expected to call run_scan() on each queued file.
    """
    observation_id = _new_observation_id()
    timestamp = _now_iso()

    try:
        PENDING_CAPTURE_DIR.mkdir(parents=True, exist_ok=True)

        image_path = PENDING_CAPTURE_DIR / f"{observation_id}_{filename}"
        image_path.write_bytes(raw)

        meta_path = PENDING_CAPTURE_DIR / f"{observation_id}.json"
        meta_path.write_text(
            json.dumps(
                {
                    "observation_id": observation_id,
                    "timestamp": timestamp,
                    "query_filename": filename,
                    "inspector_id": inspector_id,
                    "image_file": image_path.name,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        log.info("Pending capture queued: observation_id=%s", observation_id)

    except OSError as exc:
        log.error("Failed to write pending capture: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Failed to save offline capture.",
        ) from exc

    # best_match_* fields have no meaningful value yet since no matching
    # ran — placeholders here are honest about that, and status="pending"
    # signals the client not to treat similarity_score as real.
    return MatchResult(
        observation_id=observation_id,
        timestamp=timestamp,
        query_filename=filename,
        best_match_filename="pending",
        best_match_split="pending",
        best_match_labels={},
        similarity_score=0.0,
        top_5_matches=[],
        status="pending",
    )


def preprocess_for_preview(raw: bytes, brightness: float = 1.15) -> Image.Image:
    """
    Decode + brightness-adjust an image for the /camera/preprocess debug
    endpoint. Uses only the brightness knob (contrast/sharpness left
    neutral) since that's the only parameter the route exposes.
    """
    image = decode_image(raw)
    return enhance_for_preview(
        image,
        contrast=1.0,
        sharpness=1.0,
        brightness=brightness,
    )