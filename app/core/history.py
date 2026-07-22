"""
app/core/history.py
=====================
Flat-file observation history store.

This is intentionally separate from app/core/database.py (MongoDB).
Mongo is the durable system of record for insert_observation(); this
module provides a fast, dependency-free read/rewrite path for the
analytics, export, and history-list endpoints so they don't need a
live Mongo connection to function (e.g. read-only demo mode).

If MONGO_URI is your actual source of truth, treat this file as a
local cache/mirror that predict.py should write to alongside Mongo.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import List

from fastapi import HTTPException

from app.config import ARTIFACT_DIR

log = logging.getLogger(__name__)

HISTORY_FILE: Path = ARTIFACT_DIR / "history.json"


def _ensure_parent_dir() -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)


def read_history() -> List[dict]:
    """
    Return all observation records, in insertion order.

    Returns an empty list if the history file doesn't exist yet
    (e.g. fresh deployment, no scans recorded). Raises HTTPException(500)
    only on genuine corruption, since callers (analytics/export/history
    routes) all treat "no data" as a normal, expected state.
    """
    if not HISTORY_FILE.exists():
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        log.error("History file corrupt: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="History store is corrupted. Contact an administrator.",
        ) from exc
    except OSError as exc:
        log.error("History file read failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Failed to read history store.",
        ) from exc

    if not isinstance(data, list):
        log.error("History file has unexpected shape (expected list).")
        raise HTTPException(
            status_code=500,
            detail="History store is corrupted. Contact an administrator.",
        )

    return data


def rewrite_history(records: List[dict]) -> None:
    """
    Atomically overwrite the entire history store with `records`.

    Writes to a temp file in the same directory, then renames over the
    original — os.replace() is atomic on both POSIX and Windows, so a
    crash mid-write can never leave a half-written / corrupt file.
    """
    _ensure_parent_dir()

    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=HISTORY_FILE.parent,
            prefix=".history_",
            suffix=".tmp",
        )
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)

        os.replace(tmp_path, HISTORY_FILE)
        log.info("History rewritten: %d record(s)", len(records))

    except OSError as exc:
        log.error("History rewrite failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Failed to persist history changes.",
        ) from exc


def append_observation(record: dict) -> None:
    """
    Convenience helper for predict.py: append one record and persist.
    Not currently imported anywhere, but avoids read-modify-write
    duplication if/when predict.py needs to write to this store too.
    """
    records = read_history()
    records.append(record)
    rewrite_history(records)