"""
app/core/database.py
====================
MongoDB connection pool and all query helpers.
Pure data-access layer — no route logic here.
"""
from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import HTTPException
from pymongo import DESCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.errors import ConnectionFailure, PyMongoError

from app.config import (
    COL_OBSERVATIONS,
    MONGO_DB,
    MONGO_TIMEOUT_MS,
    MONGO_URI,
)

log = logging.getLogger(__name__)

_mongo_client: Optional[MongoClient] = None
_observations_col: Optional[Collection] = None


def get_collection() -> Collection:
    """
    Return the observations collection, creating the connection and indexes
    on first call.  Raises HTTP 503 if MongoDB is unreachable.
    """
    global _mongo_client, _observations_col
    if _observations_col is not None:
        return _observations_col
    try:
        _mongo_client = MongoClient(
            MONGO_URI,
            serverSelectionTimeoutMS=MONGO_TIMEOUT_MS,
            socketTimeoutMS=MONGO_TIMEOUT_MS,
            connectTimeoutMS=MONGO_TIMEOUT_MS,
        )
        _mongo_client.admin.command("ping")
        col = _mongo_client[MONGO_DB][COL_OBSERVATIONS]
        col.create_index("observation_id", unique=True)
        col.create_index([("timestamp", DESCENDING)])
        col.create_index("verdict")
        col.create_index("inspector_id")
        _observations_col = col
        log.info("MongoDB connected  db=%s  col=%s", MONGO_DB, COL_OBSERVATIONS)
        return _observations_col
    except ConnectionFailure as exc:
        log.error("MongoDB connection failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Database unavailable. Check MONGO_URI in .env.",
        ) from exc


def close_connection() -> None:
    """Called on application shutdown."""
    if _mongo_client:
        _mongo_client.close()
        log.info("MongoDB connection closed.")


# ---------------------------------------------------------------------------
# CRUD helpers
# ---------------------------------------------------------------------------

def insert_observation(doc: dict) -> None:
    try:
        get_collection().insert_one(doc)
    except PyMongoError as exc:
        log.error("MongoDB insert failed: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to persist observation.") from exc


def fetch_observations(
    verdict: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
) -> List[dict]:
    filt: dict = {}
    if verdict:
        filt["verdict"] = verdict
    try:
        return list(
            get_collection()
            .find(filt, {"_id": 0})
            .sort("timestamp", DESCENDING)
            .skip(skip)
            .limit(limit)
        )
    except PyMongoError as exc:
        log.error("MongoDB find failed: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to read observations.") from exc


def fetch_one(observation_id: str) -> Optional[dict]:
    try:
        return get_collection().find_one({"observation_id": observation_id}, {"_id": 0})
    except PyMongoError as exc:
        raise HTTPException(status_code=500, detail="Database read error.") from exc


def delete_one(observation_id: str) -> int:
    try:
        return get_collection().delete_one({"observation_id": observation_id}).deleted_count
    except PyMongoError as exc:
        raise HTTPException(status_code=500, detail="Database delete error.") from exc


def count_documents(filt: Optional[dict] = None) -> int:
    try:
        return get_collection().count_documents(filt or {})
    except Exception:
        return 0
