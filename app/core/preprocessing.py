"""
app/core/preprocessing.py
==========================
Image ingestion helpers: base64 decoding, validation, and a lightweight
"preview" enhancement pass used by the /predict response so the UI can show
the user a cleaned-up version of what the model actually saw.

Pipeline:
    decode_base64()      -> raw bytes
    decode_image()       -> validated PIL.Image (RGB)
    enhance_for_preview() -> PIL.Image, contrast/sharpness boosted for display

Note: enhance_for_preview() is for UI display only. Inference itself uses the
untouched decoded image (see core/inference.py) so enhancement never affects
the model's verdict.
"""
from __future__ import annotations

import base64
import binascii
import io
import logging

from fastapi import HTTPException
from PIL import Image, ImageEnhance, UnidentifiedImageError

from app.config import ALLOWED_MIME, MAX_IMAGE_BYTES

log = logging.getLogger(__name__)

# PIL format name -> MIME type, for validating against ALLOWED_MIME
_PIL_FORMAT_TO_MIME = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
}


def decode_base64(data: str) -> bytes:
    """
    Decode a base64-encoded image payload into raw bytes.

    Accepts both plain base64 and data-URI form
    (e.g. "data:image/png;base64,iVBORw0KG...").

    Raises
    ------
    HTTPException(400) if the payload isn't valid base64 or exceeds
    MAX_IMAGE_BYTES.
    """
    if not data:
        raise HTTPException(status_code=400, detail="Empty image payload.")

    # Strip data-URI prefix if present.
    if data.startswith("data:") and ";base64," in data:
        data = data.split(";base64,", 1)[1]

    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        log.warning("Base64 decode failed: %s", exc)
        raise HTTPException(
            status_code=400,
            detail="Invalid base64 image payload.",
        ) from exc

    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Image too large: {len(raw)} bytes "
                f"(max {MAX_IMAGE_BYTES} bytes)."
            ),
        )

    if not raw:
        raise HTTPException(status_code=400, detail="Decoded image is empty.")

    return raw


def decode_image(raw: bytes) -> Image.Image:
    """
    Decode raw image bytes into a validated, RGB-converted PIL Image.

    Raises
    ------
    HTTPException(400) if the bytes aren't a decodable image, or the
    detected format isn't in ALLOWED_MIME.
    """
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()  # force full decode now, not lazily on first use
    except UnidentifiedImageError as exc:
        log.warning("Image decode failed: unrecognized format")
        raise HTTPException(
            status_code=400,
            detail="Unrecognized or corrupt image data.",
        ) from exc
    except Exception as exc:
        log.warning("Image decode failed: %s", exc)
        raise HTTPException(
            status_code=400,
            detail="Failed to decode image.",
        ) from exc

    detected_mime = _PIL_FORMAT_TO_MIME.get(img.format or "", None)
    if detected_mime is None or detected_mime not in ALLOWED_MIME:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported image type '{img.format}'. "
                f"Allowed: {sorted(ALLOWED_MIME)}"
            ),
        )

    if img.mode != "RGB":
        img = img.convert("RGB")

    return img


def enhance_for_preview(
    image: Image.Image,
    *,
    contrast: float = 1.15,
    sharpness: float = 1.3,
    brightness: float = 1.05,
) -> Image.Image:
    """
    Produce a lightly enhanced copy of `image` for display purposes only
    (e.g. returned to the frontend so a user can better see packaging
    detail than the raw camera capture might show).

    This does NOT touch the image used for inference — enhancement here
    is purely cosmetic and applied to a copy.

    Parameters
    ----------
    contrast, sharpness, brightness : float
        Multipliers passed to PIL.ImageEnhance (1.0 = unchanged).
    """
    preview = image.copy()

    try:
        preview = ImageEnhance.Contrast(preview).enhance(contrast)
        preview = ImageEnhance.Sharpness(preview).enhance(sharpness)
        preview = ImageEnhance.Brightness(preview).enhance(brightness)
    except Exception as exc:
        # Enhancement is best-effort — never fail the request over it.
        log.warning("Preview enhancement failed, returning original: %s", exc)
        return image.copy()

    return preview