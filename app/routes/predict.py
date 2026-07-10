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

from app.config import ALLOWED_MIME, MAX_IMAGE_BYTES
from app.core.scanner import create_pending_capture, preprocess_for_preview, run_scan
from app.models import CameraCaptureRequest, MatchResult, PreprocessResponse

router = APIRouter(tags=["Prediction"])


# ---------------------------------------------------------------------------
# File upload
# ---------------------------------------------------------------------------

@router.post("/predict", response_model=MatchResult)
async def predict(
    file:         UploadFile = File(..., description="JPEG / PNG / WebP / BMP packaging image"),
    inspector_id: Optional[str] = Query(None, description="UUID of the inspecting officer"),
) -> MatchResult:
    """
    Upload a photo of medicine packaging for authentication.

    Returns **authentic** or **counterfeit** with a confidence score,
    the closest dataset match, and the top-5 similarity hits.

    > **Scope:** Packaging-level verification only — not chemical analysis.
    """
    if not file.content_type or file.content_type not in ALLOWED_MIME:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type '{file.content_type}'. "
                   f"Accepted: {sorted(ALLOWED_MIME)}",
        )
    raw = await file.read()
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")

    filename = file.filename or f"upload_{uuid.uuid4().hex[:8]}.jpg"
    return run_scan(raw, filename, inspector_id)


# ---------------------------------------------------------------------------
# Camera (base64)
# ---------------------------------------------------------------------------

@router.post("/camera/predict", response_model=MatchResult)
async def camera_predict(payload: CameraCaptureRequest) -> MatchResult:
    """
    Classify a base64-encoded camera capture.
    The data URI prefix (`data:image/...;base64,`) is stripped automatically.
    Intended for the PharmaCheck Android camera flow.
    """
    try:
        raw = base64.b64decode(payload.image_base64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 image payload.") from exc

    filename = payload.filename or f"camera_{uuid.uuid4().hex[:8]}.jpg"
    if payload.offline_capture:
        return create_pending_capture(raw, filename, payload.inspector_id)

    return run_scan(raw, filename, payload.inspector_id)


@router.post("/camera/preprocess", response_model=PreprocessResponse)
async def camera_preprocess(payload: CameraCaptureRequest) -> PreprocessResponse:
    """
    Return a preprocessing preview for a camera capture.
    Useful for debugging the capture pipeline in the Android app.
    """
    try:
        raw = base64.b64decode(payload.image_base64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 image payload.") from exc

    brightness = 1.15
    image = preprocess_for_preview(raw, brightness)
    buf   = BytesIO()
    image.save(buf, format="PNG")

    return PreprocessResponse(
        filename          = payload.filename or "camera_capture.png",
        brightness_factor = brightness,
        output_size       = [image.width, image.height],
        preview_base64    = base64.b64encode(buf.getvalue()).decode("utf-8"),
    )
