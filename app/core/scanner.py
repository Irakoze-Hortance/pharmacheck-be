"""
app/core/scanner.py
===================
Dataset index (pixel-similarity baseline) and the run_scan() orchestrator
that ties together: preprocessing -> similarity search -> CNN inference ->
MongoDB persistence -> MatchResult assembly.

This is the single entry point called by every prediction route.
"""
from __future__ import annotations

import logging
import json
import uuid
from csv import DictReader
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from app.config import CLASS_NAMES, CONF_THRESHOLD, DATA_ROOT, PENDING_CAPTURE_DIR, SPLITS
from app.core import database as db
from app.core import inference
from app.models import ClassProbability, MatchResult

log = logging.getLogger(__name__)

# Minimum similarity score required to consider a medicine authentic.
# Any scan whose best-match similarity falls below this threshold is
# classified as counterfeit, regardless of CNN output.
SIMILARITY_THRESHOLD = 0.80


# ---------------------------------------------------------------------------
# Dataset item
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DatasetItem:
    split:    str
    filename: str
    labels:   Dict[str, int]
    feature:  np.ndarray


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def decode_image(raw: bytes) -> Image.Image:
    """Decode raw bytes to a PIL RGB image."""
    try:
        return Image.open(BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot decode image: {exc}") from exc


def preprocess_for_similarity(raw: bytes, brightness: float = 1.15) -> np.ndarray:
    """
    Produce a normalised L2 feature vector for cosine similarity search.
    Uses the same enhancement pipeline as the preprocessing preview endpoint.
    """
    image = decode_image(raw)
    image = ImageOps.autocontrast(image)
    image = ImageEnhance.Brightness(image).enhance(brightness)
    image = image.filter(ImageFilter.MedianFilter(size=3))
    image = image.filter(ImageFilter.SHARPEN)
    image = image.resize((64, 64))
    feat  = np.asarray(image).astype("float32").reshape(-1) / 255.0
    norm  = float(np.linalg.norm(feat))
    if norm == 0.0:
        raise HTTPException(status_code=400, detail="Image produced a zero feature vector.")
    return feat / norm


def preprocess_for_preview(raw: bytes, brightness: float = 1.15) -> Image.Image:
    """Return the enhanced (but not resized) image for the preprocess preview endpoint."""
    image = decode_image(raw)
    image = ImageOps.autocontrast(image)
    image = ImageEnhance.Brightness(image).enhance(brightness)
    image = image.filter(ImageFilter.MedianFilter(size=3))
    image = image.filter(ImageFilter.SHARPEN)
    return image


# ---------------------------------------------------------------------------
# Dataset index
# ---------------------------------------------------------------------------

def _load_labels(split: str) -> Dict[str, Dict[str, int]]:
    label_path = DATA_ROOT / split / "_classes.csv"
    if not label_path.exists():
        raise FileNotFoundError(f"Missing label file: {label_path}")
    result: Dict[str, Dict[str, int]] = {}
    with label_path.open("r", encoding="utf-8", newline="") as f:
        for row in DictReader(f):
            fname = row.pop("filename")
            result[fname] = {k: int(v) for k, v in row.items()}
    return result


def build_dataset_index() -> List[DatasetItem]:
    """
    Walk DATA_ROOT splits and build a feature-vector index for similarity search.
    Logs a warning and returns an empty list if the dataset is not present
    (e.g. first-run before the dataset is downloaded).
    """
    index: List[DatasetItem] = []
    if not DATA_ROOT.exists():
        log.warning("DATA_ROOT not found (%s). Dataset index will be empty.", DATA_ROOT)
        return index
    for split in SPLITS:
        try:
            labels_map = _load_labels(split)
        except FileNotFoundError as exc:
            log.warning("%s", exc)
            continue
        for img_path in sorted((DATA_ROOT / split).iterdir()):
            if not img_path.is_file() or img_path.name == "_classes.csv":
                continue
            try:
                feat = preprocess_for_similarity(img_path.read_bytes())
                index.append(DatasetItem(
                    split    = split,
                    filename = img_path.name,
                    labels   = labels_map.get(img_path.name, {}),
                    feature  = feat,
                ))
            except Exception as exc:
                log.debug("Skipping %s: %s", img_path.name, exc)
    log.info("Dataset index built: %d images across %d splits", len(index), len(SPLITS))
    return index


# Built once at import time; shared across all requests
DATASET_INDEX: List[DatasetItem] = build_dataset_index()


# ---------------------------------------------------------------------------
# Similarity search
# ---------------------------------------------------------------------------

def _similarity_search(query_feature: np.ndarray) -> tuple:
    """
    Cosine dot-product search against DATASET_INDEX.
    Returns (top_item, top_score, top_5_list) or (None, 0.0, []) if index is empty.
    """
    if not DATASET_INDEX:
        return None, 0.0, []

    sims   = np.array([float(np.dot(query_feature, item.feature)) for item in DATASET_INDEX])
    ranked = np.argsort(sims)[::-1]
    top    = DATASET_INDEX[int(ranked[0])]
    score  = float(sims[ranked[0]])
    top_5: List[Dict[str, Any]] = [
        {
            "filename":         DATASET_INDEX[int(r)].filename,
            "split":            DATASET_INDEX[int(r)].split,
            "labels":           DATASET_INDEX[int(r)].labels,
            "similarity_score": float(sims[r]),
        }
        for r in ranked[:5]
    ]
    return top, score, top_5


def _resolve_label_verdict(labels: Dict[str, int]) -> Optional[str]:
    """Pick a verdict from dataset labels when the CNN backend is unavailable."""
    authentic = int(labels.get("authentic", 0))
    counterfeit = int(labels.get("counterfeit", 0))

    if authentic > counterfeit:
        return "authentic"
    if counterfeit > authentic:
        return "counterfeit"
    return None


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_scan(
    raw:          bytes,
    filename:     str,
    inspector_id: Optional[str] = None,
) -> MatchResult:
    """
    Full scan pipeline:
      1. Preprocess image -> feature vector
      2. Cosine similarity search against dataset index
      3. CNN inference (TFLite / Keras / heuristic)
      4. Apply similarity threshold override:
             similarity_score < SIMILARITY_THRESHOLD  =>  verdict = "counterfeit"
         This rule takes precedence over the CNN output because a low visual
         similarity to any known-authentic reference image is a strong
         packaging-level signal of counterfeiting.
                 When no CNN backend is available, the best-match dataset labels are
                 used to resolve the verdict for high-similarity scans.
            Any inference confidence below CONF_THRESHOLD is also forced to
            counterfeit.
      5. Assemble MongoDB document and persist
      6. Return MatchResult
    """
    query_feature = preprocess_for_similarity(raw)
    image         = decode_image(raw)

    # Step 2 — similarity search
    top, top_score, top_5 = _similarity_search(query_feature)

    # Step 3 — CNN
    verdict = conf = probs = inf_ms = None
    if inference.MODEL_BACKEND != "none":
        verdict, conf, probs, inf_ms = inference.run_inference(image)

    # Step 4 — similarity threshold override
    # A score below SIMILARITY_THRESHOLD means the query image does not
    # resemble any authentic reference closely enough to trust the CNN verdict.
    # If the dataset index is empty (top is None) skip the override so the
    # CNN can still return meaningful predictions during development/testing.
    if top is None:
        log.warning(
            "dataset index empty — skipping similarity threshold override; "
            "relying on CNN verdict for file=%s",
            filename,
        )
    elif top_score < SIMILARITY_THRESHOLD:
        if verdict != "counterfeit":
            log.info(
                "threshold override: similarity %.4f < %.2f, "
                "CNN said '%s' -> forcing 'counterfeit'  file=%s",
                top_score, SIMILARITY_THRESHOLD, verdict or "n/a", filename,
            )
        verdict = "counterfeit"
    elif verdict is None and top is not None:
        label_verdict = _resolve_label_verdict(top.labels)
        verdict = label_verdict or "counterfeit"
        log.info(
            "label fallback: similarity %.4f >= %.2f, verdict='%s'  file=%s",
            top_score,
            SIMILARITY_THRESHOLD,
            verdict,
            filename,
        )

    if conf is not None and conf < CONF_THRESHOLD:
        if verdict != "counterfeit":
            log.info(
                "confidence override: confidence %.4f < %.2f, CNN said '%s' -> forcing 'counterfeit'  file=%s",
                conf,
                CONF_THRESHOLD,
                verdict or "n/a",
                filename,
            )
        verdict = "counterfeit"

    # Step 5 — persist
    now = datetime.now(timezone.utc)
    oid = now.strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:8]

    doc: dict = {
        "observation_id":      oid,
        "timestamp":           now.isoformat(),
        "query_filename":      filename,
        "best_match_filename": top.filename if top else "",
        "best_match_split":    top.split    if top else "",
        "best_match_labels":   top.labels   if top else {},
        "similarity_score":    round(top_score, 6),
        "top_5_matches":       top_5,
        "verdict":             verdict,
        "confidence":          round(conf,             6) if conf    is not None else None,
        "prob_authentic":      round(probs.authentic,  6) if probs   is not None else None,
        "prob_counterfeit":    round(probs.counterfeit,6) if probs   is not None else None,
        "inference_ms":        round(inf_ms,           3) if inf_ms  is not None else None,
        "model_version":       inference.MODEL_VERSION,
        "inspector_id":        inspector_id,
    }
    db.insert_observation(doc)

    log.info(
        "scan  verdict=%-12s  conf=%s  sim=%.4f  file=%s",
        verdict or "n/a",
        f"{conf:.4f}" if conf is not None else "n/a",
        top_score,
        filename,
    )

    # Step 6 — return
    return MatchResult(
        observation_id      = oid,
        timestamp           = now.isoformat(),
        query_filename      = filename,
        best_match_filename = top.filename if top else "",
        best_match_split    = top.split    if top else "",
        best_match_labels   = top.labels   if top else {},
        similarity_score    = top_score,
        top_5_matches       = top_5,
        verdict             = verdict,
        confidence          = conf,
        probabilities       = probs,
        inference_ms        = inf_ms,
        status              = "completed",
    )


def create_pending_capture(
    raw: bytes,
    filename: str,
    inspector_id: Optional[str] = None,
) -> MatchResult:
    """
    Persist a capture for later processing and return a pending observation.
    Used by offline camera flows where inference must be deferred.
    """
    now = datetime.now(timezone.utc)
    oid = now.strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:8]

    # Store the raw photo so it can be processed once connectivity/workers are available.
    pending_dir: Path = PENDING_CAPTURE_DIR
    pending_dir.mkdir(parents=True, exist_ok=True)
    image_path = pending_dir / f"{oid}.jpg"
    image_path.write_bytes(raw)

    doc: dict = {
        "observation_id": oid,
        "timestamp": now.isoformat(),
        "query_filename": filename,
        "best_match_filename": "",
        "best_match_split": "",
        "best_match_labels": {},
        "similarity_score": 0.0,
        "top_5_matches": [],
        "verdict": None,
        "confidence": None,
        "prob_authentic": None,
        "prob_counterfeit": None,
        "inference_ms": None,
        "model_version": inference.MODEL_VERSION,
        "inspector_id": inspector_id,
        "status": "pending",
        "pending_image_path": str(image_path),
    }
    try:
        db.insert_observation(doc)
    except HTTPException:
        queue_file = pending_dir / "pending_queue.jsonl"
        with queue_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(doc) + "\n")
        log.warning(
            "MongoDB unavailable; queued pending capture locally  observation_id=%s  queue=%s",
            oid,
            queue_file,
        )

    return MatchResult(
        observation_id=oid,
        timestamp=now.isoformat(),
        query_filename=filename,
        best_match_filename="",
        best_match_split="",
        best_match_labels={},
        similarity_score=0.0,
        top_5_matches=[],
        verdict=None,
        confidence=None,
        probabilities=None,
        inference_ms=None,
        status="pending",
    )