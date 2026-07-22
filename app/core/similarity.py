"""
app/core/similarity.py
========================
Pixel-similarity nearest-neighbor search against the reference dataset
(DATA_ROOT/{train,valid,test}), used to populate MatchResult's
best_match_* and top_5_matches fields on every scan — independent of
which inference backend (tflite/keras/pixel-heuristic) produced the
verdict/confidence.

ASSUMPTION (please confirm / correct): dataset layout is a Roboflow
"multiclass" export — one _classes.csv per split with columns
[filename, authentic, counterfeit] and 0/1 values per row. If your
actual export uses a different label format (e.g. class subfolders),
_load_split_labels() below needs to change.

The index (thumbnails + labels for every reference image) is built
once on first use and cached in memory — rebuilding it per-request
against a dataset of any real size would be far too slow.
"""
from __future__ import annotations

import csv
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from app.config import DATA_ROOT, SPLITS

log = logging.getLogger(__name__)

_THUMB_SIZE = (32, 32)  # small + grayscale keeps per-comparison cost trivial


@dataclass
class _IndexedImage:
    path: Path
    split: str
    labels: Dict[str, int]
    thumbnail: np.ndarray  # shape (32,32) float32, 0-1 range


_index: Optional[List[_IndexedImage]] = None
_index_lock = threading.Lock()


def _load_split_labels(split_dir: Path) -> Dict[str, Dict[str, int]]:
    """
    Parse _classes.csv for one split.
    Returns {filename: {class_name: 0|1, ...}}.
    Missing/malformed CSV -> empty dict, logged, not fatal.
    """
    csv_path = split_dir / "_classes.csv"
    labels: Dict[str, Dict[str, int]] = {}

    if not csv_path.exists():
        log.warning("No _classes.csv found in %s — split will be unlabeled.", split_dir)
        return labels

    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return labels
            class_cols = [c for c in reader.fieldnames if c.strip().lower() != "filename"]
            for row in reader:
                fname = row.get("filename", "").strip()
                if not fname:
                    continue
                labels[fname] = {
                    col.strip(): int(row.get(col, 0) or 0)
                    for col in class_cols
                }
    except (OSError, csv.Error, ValueError) as exc:
        log.error("Failed to parse %s: %s", csv_path, exc)

    return labels


def _make_thumbnail(image_path: Path) -> Optional[np.ndarray]:
    try:
        with Image.open(image_path) as img:
            img = img.convert("L").resize(_THUMB_SIZE, Image.LANCZOS)
            return np.asarray(img, dtype=np.float32) / 255.0
    except Exception as exc:
        log.warning("Skipping unreadable reference image %s: %s", image_path, exc)
        return None


def build_index() -> List[_IndexedImage]:
    """
    Scan DATA_ROOT/{split} for every image referenced in that split's
    _classes.csv, building an in-memory thumbnail + label index.
    """
    entries: List[_IndexedImage] = []

    if not DATA_ROOT.exists():
        log.warning("DATA_ROOT %s does not exist — similarity index will be empty.", DATA_ROOT)
        return entries

    for split in SPLITS:
        split_dir = DATA_ROOT / split
        if not split_dir.exists():
            continue

        labels_by_file = _load_split_labels(split_dir)

        for fname, labels in labels_by_file.items():
            image_path = split_dir / fname
            if not image_path.exists():
                continue
            thumb = _make_thumbnail(image_path)
            if thumb is None:
                continue
            entries.append(_IndexedImage(path=image_path, split=split, labels=labels, thumbnail=thumb))

    log.info("Similarity index built: %d reference image(s) across %d split(s).", len(entries), len(SPLITS))
    return entries


def get_index() -> List[_IndexedImage]:
    """Lazy singleton — index is built once, on first call, then cached."""
    global _index
    if _index is None:
        with _index_lock:
            if _index is None:  # re-check inside the lock
                _index = build_index()
    return _index


def index_size() -> int:
    """Used by /health to report indexed_images."""
    return len(get_index())


def _similarity(query_thumb: np.ndarray, ref_thumb: np.ndarray) -> float:
    """
    1 - normalized MSE, clamped to [0, 1]. Simple, fast, and matches the
    'pixel-similarity heuristic' already referenced in inference.py's
    baseline fallback — this is the same idea applied to nearest-neighbor
    search rather than classification.
    """
    mse = float(np.mean((query_thumb - ref_thumb) ** 2))
    return max(0.0, 1.0 - mse)


def find_matches(image: Image.Image, top_k: int = 5) -> List[dict]:
    """
    Return the top_k most similar reference images, sorted descending by
    similarity_score. Each result: {filename, split, labels, similarity_score}.
    Empty list if the index has no entries (e.g. DATA_ROOT missing).
    """
    index = get_index()
    if not index:
        return []

    query_thumb = np.asarray(
        image.convert("L").resize(_THUMB_SIZE, Image.LANCZOS), dtype=np.float32
    ) / 255.0

    scored = [
        {
            "filename": entry.path.name,
            "split": entry.split,
            "labels": entry.labels,
            "similarity_score": _similarity(query_thumb, entry.thumbnail),
        }
        for entry in index
    ]
    scored.sort(key=lambda r: r["similarity_score"], reverse=True)
    return scored[:top_k]