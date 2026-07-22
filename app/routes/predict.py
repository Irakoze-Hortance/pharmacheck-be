"""
app/routes/predict.py
=====================
Prediction routes:
  POST /predict              — multipart image upload
  POST /camera/predict       — base64 camera capture
  POST /camera/preprocess    — preprocessing preview
"""
from __future__ import annotations

import base64
import uuid
from io import BytesIO
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.config import ALLOWED_MIME, MAX_IMAGE_BYTES
from app.core.scanner import create_pending_capture, preprocess_for_preview, run_scan
from app.models import CameraCaptureRequest, MatchResult, PreprocessResponse

router = APIRouter(tags=["Prediction"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _decode_base64_image(image_base64: str) -> bytes:
    """
    Decode a base64 image payload, stripping a leading data-URI prefix
    (e.g. `data:image/png;base64,`) if present. Raises HTTPException(400)
    on any decode failure.
    """
    payload = image_base64.strip()
    if payload.lower().startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]

    try:
        return base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 image payload.") from exc


# ---------------------------------------------------------------------------
# File upload
# ---------------------------------------------------------------------------

@router.post("/predict", response_model=MatchResult)
async def predict(
    file: UploadFile = File(...),
    inspector_id: Optional[str] = Query(None),
) -> MatchResult:
    if not file.content_type or file.content_type not in ALLOWED_MIME:
        raise HTTPException(415, f"Unsupported media type '{file.content_type}'.")

    raw = await file.read()
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image exceeds 10 MB limit.")

    filename = file.filename or f"upload_{uuid.uuid4().hex[:8]}.jpg"

    try:
        return await run_in_threadpool(run_scan, raw, filename, inspector_id)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Scan failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Camera (base64)
# ---------------------------------------------------------------------------

@router.post("/camera/predict", response_model=MatchResult)
async def camera_predict(payload: CameraCaptureRequest) -> MatchResult:
    """
    Classify a base64-encoded camera capture.
    The data URI prefix (`data:image/...;base64,`) is stripped automatically.
    Intended for the PharmaCheck Android camera flow / web upload flow.
    """
    raw = _decode_base64_image(payload.image_base64)
    filename = payload.filename or f"camera_{uuid.uuid4().hex[:8]}.jpg"

    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image exceeds 10 MB limit.")

    try:
        if payload.offline_capture:
            return await run_in_threadpool(
                create_pending_capture, raw, filename, payload.inspector_id
            )
        return await run_in_threadpool(run_scan, raw, filename, payload.inspector_id)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Scan failed: {exc}") from exc


@router.post("/camera/preprocess", response_model=PreprocessResponse)
async def camera_preprocess(payload: CameraCaptureRequest) -> PreprocessResponse:
    """
    Return a preprocessing preview for a camera capture.
    Useful for debugging the capture pipeline in the Android app.
    """
    raw = _decode_base64_image(payload.image_base64)

    brightness = 1.15
    try:
        image = preprocess_for_preview(raw, brightness)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Preprocess failed: {exc}") from exc

    buf = BytesIO()
    image.save(buf, format="PNG")

    return PreprocessResponse(
        filename          = payload.filename or "camera_capture.png",
        brightness_factor = brightness,
        output_size       = [image.width, image.height],
        preview_base64    = base64.b64encode(buf.getvalue()).decode("utf-8"),
    )