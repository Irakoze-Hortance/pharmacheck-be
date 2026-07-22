"""
app/models/capture.py
=======================
Pydantic schemas for the base64 camera-capture routes.
"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class CameraCaptureRequest(BaseModel):
    """Base64 camera capture payload (data URI prefix is stripped automatically)."""

    image_base64: str = Field(..., description="Base64-encoded image (data URI prefix optional)")
    filename: Optional[str] = Field(None, description="Optional original filename")
    inspector_id: Optional[str] = Field(None, description="UUID of the inspecting officer")
    offline_capture: bool = Field(
        False, description="If true, stores the capture as pending without running inference"
    )

    @field_validator("image_base64")
    @classmethod
    def _strip_data_uri(cls, v: str) -> str:
        """Strip 'data:image/...;base64,' prefix if present."""
        return v.split(",", 1)[1] if "," in v else v.strip()


class PreprocessResponse(BaseModel):
    """Returned by /camera/preprocess — preprocessing preview."""

    filename: str
    brightness_factor: float
    output_size: List[int] = Field(..., description="[width, height] of processed image")
    preview_base64: str = Field(..., description="PNG preview as base64 string")