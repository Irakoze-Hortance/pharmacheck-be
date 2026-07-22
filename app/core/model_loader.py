"""
app/core/model_loader.py
==========================
Backward-compatible alias module.

Historically some route modules imported model state from
`core.model_loader` while startup wiring (main.py) and the actual
loading logic live in `app.core.inference`. To avoid two independent
model instances (and MODEL_VERSION disagreeing between routes and the
model that actually ran a given prediction), this module re-exports
the real state from inference.py rather than loading anything itself.

Prefer importing directly from app.core.inference in new code.
"""
from __future__ import annotations

from app.core.inference import (  
    MODEL_BACKEND,
    MODEL_VERSION,
    init_model,
    run_inference,
)