"""
app/models.py
=============
All Pydantic request/response schemas for the PharmaCheck API.
No business logic lives here — only shape definitions.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Shared / nested
# ---------------------------------------------------------------------------

class ClassProbability(BaseModel):
    """Per-class sigmoid probability from the CNN head."""
    authentic:   float = Field(..., ge=0.0, le=1.0, description="Probability of authentic packaging")
    counterfeit: float = Field(..., ge=0.0, le=1.0, description="Probability of counterfeit packaging")


# ---------------------------------------------------------------------------
# Prediction responses
# ---------------------------------------------------------------------------

class MatchResult(BaseModel):
    """Full prediction result returned by /predict and /camera/predict."""
    observation_id:      str
    timestamp:           str
    query_filename:      str
    # Pixel-similarity fields (baseline)
    best_match_filename: str
    best_match_split:    str
    best_match_labels:   Dict[str, int]
    similarity_score:    float
    top_5_matches:       List[Dict[str, Any]]
    # CNN fields (populated when a trained model is available)
    verdict:             Optional[str]              = None
    confidence:          Optional[float]            = None
    probabilities:       Optional[ClassProbability] = None
    inference_ms:        Optional[float]            = None
    status:              str                        = Field(default="completed", description="completed | pending")
    scope_note:          str = Field(
        default="Packaging-level verification only. Not a chemical analysis.",
        description="Scope reminder included with every response.",
    )


# ---------------------------------------------------------------------------
# History / observation responses
# ---------------------------------------------------------------------------

class ObservationResponse(BaseModel):
    """Observation summary returned by /history endpoints."""
    observation_id:      str
    timestamp:           str
    query_filename:      str
    best_match_filename: str
    best_match_split:    str
    similarity_score:    float
    verdict:             Optional[str]   = None
    confidence:          Optional[float] = None
    probabilities:       Optional[ClassProbability] = None
    inspector_id:        Optional[str]   = None
    status:              str             = Field(default="completed", description="completed | pending")


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------

class CameraCaptureRequest(BaseModel):
    """Base64 camera capture payload (data URI prefix is stripped automatically)."""
    image_base64: str   = Field(..., description="Base64-encoded image (data URI prefix optional)")
    filename:     Optional[str] = Field(None, description="Optional original filename")
    inspector_id: Optional[str] = Field(None, description="UUID of the inspecting officer")
    offline_capture: bool = Field(False, description="If true, stores the capture as pending without running inference")

    @field_validator("image_base64")
    @classmethod
    def _strip_data_uri(cls, v: str) -> str:
        """Strip 'data:image/...;base64,' prefix if present."""
        return v.split(",", 1)[1] if "," in v else v.strip()


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

class PreprocessResponse(BaseModel):
    """Returned by /camera/preprocess — preprocessing preview."""
    filename:          str
    brightness_factor: float
    output_size:       List[int] = Field(..., description="[width, height] of processed image")
    preview_base64:    str       = Field(..., description="PNG preview as base64 string")


# ---------------------------------------------------------------------------
# Health & stats
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status:             str
    model_backend:      str  = Field(..., description="tflite-int8 | keras | pixel-similarity")
    model_version:      str
    mongo_connected:    bool
    observations_count: int
    indexed_images:     int
    uptime_s:           float
    timestamp:          str


class StatsResponse(BaseModel):
    total_scans:          int
    authentic_count:      int
    counterfeit_count:    int
    counterfeit_rate_pct: float = Field(..., description="Counterfeit scans as a percentage of total")
    scans_today:          int = Field(..., description="Scans performed today")
    authentic_rate_pct:   float = Field(..., description="Authentic scans as a percentage of total")
    avg_confidence:      Optional[float] = Field(None, description="Mean confidence score across all scans")
    avg_inference_ms:    Optional[float] = Field(None, description="Mean inference time in milliseconds")
    avg_similarity_score: Optional[float] = Field(None, description="Mean similarity score across all scans")
    verdict_distribution: Dict[str, int] = Field(default_factory=dict, description="Counts grouped by verdict class")

