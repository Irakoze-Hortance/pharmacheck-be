"""
main.py
=======
PharmaCheck FastAPI application entry point.

Responsibilities:
  - Create the FastAPI app instance
  - Register CORS middleware
  - Include all route routers
  - Wire startup / shutdown lifecycle hooks

Start (development):
    uvicorn main:app --reload --host 127.0.0.1 --port 8000

Swagger UI : http://127.0.0.1:8000/docs
ReDoc      : http://127.0.0.1:8000/redoc
"""
from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import APP_VERSION, CORS_ORIGINS, MONGO_URI
from app.core import inference
from app.core.database import close_connection, get_collection
from app.routes import analytics, export, health, history, predict

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
app = FastAPI(
    title       = "PharmaCheck API",
    description = (
        "CNN-based counterfeit medicine **packaging** authentication.\n\n"
        "> **Scope:** Packaging-level verification only — "
        "not chemical composition analysis.\n\n"
        "**Model:** MobileNetV3-Small (TFLite INT8 on-device | Keras fallback)\n\n"
        "**Storage:** MongoDB"
    ),
    version     = APP_VERSION,
    contact     = {"name": "PharmaCheck Project"},
    license_info= {"name": "MIT"},
)

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins  = CORS_ORIGINS,
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(health.router)
app.include_router(predict.router)
app.include_router(history.router)
app.include_router(analytics.router)
app.include_router(export.router)

# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def _startup() -> None:
    # Initialise CNN model (TFLite > Keras > pixel-similarity)
    inference.init_model()

    # Warm up MongoDB connection — fail gracefully if not yet available
    try:
        get_collection()
    except Exception:
        log.warning("MongoDB not reachable at startup — will retry on first request.")

    log.info(
        "PharmaCheck API v%s started  backend=%s  model=%s  mongo=%s",
        APP_VERSION,
        inference.MODEL_BACKEND,
        inference.MODEL_VERSION,
        MONGO_URI,
    )


@app.on_event("shutdown")
async def _shutdown() -> None:
    close_connection()
    log.info("PharmaCheck API shut down.")
