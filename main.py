"""
main.py
=======
PharmaCheck FastAPI application entry point.

Responsibilities:
  - Create the FastAPI app instance
  - Register CORS middleware
  - Include all route routers
  - Wire startup / shutdown lifecycle hooks

Production start (Render):
    uvicorn main:app --host 0.0.0.0 --port $PORT

Swagger UI:
    /docs

ReDoc:
    /redoc
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import APP_VERSION, CORS_ORIGINS, MONGO_URI
from app.core import inference
from app.core.database import close_connection, get_collection
from app.routes import analytics, export, health, history, predict


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application startup and shutdown lifecycle.
    """

    # -------------------------------
    # Startup
    # -------------------------------

    log.info("Starting PharmaCheck API...")

    # Load ML model
    try:
        inference.init_model()

        log.info(
            "Model initialized backend=%s version=%s",
            inference.MODEL_BACKEND,
            inference.MODEL_VERSION,
        )

    except Exception as exc:
        log.exception(
            "Model initialization failed: %s",
            exc,
        )

    # Do NOT block startup waiting for MongoDB.
    # Connection will happen lazily on first request.
    try:
        get_collection()

        log.info("MongoDB connection successful")

    except Exception as exc:
        log.warning(
            "MongoDB unavailable at startup. "
            "Will retry during requests. Error=%s",
            exc,
        )

    log.info(
        "PharmaCheck API v%s started | Mongo=%s",
        APP_VERSION,
        MONGO_URI,
    )


    yield


    # -------------------------------
    # Shutdown
    # -------------------------------

    log.info("Shutting down PharmaCheck API")

    try:
        close_connection()
        log.info("MongoDB connection closed")

    except Exception as exc:
        log.warning(
            "Mongo shutdown error: %s",
            exc,
        )


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="PharmaCheck API",
    description="""
CNN-based counterfeit medicine **packaging** authentication.

**Scope:**
Packaging-level verification only — not chemical composition analysis.

**Model:**
MobileNetV3-Small (TFLite INT8 / Keras fallback)

**Storage:**
MongoDB
""",
    version=APP_VERSION,
    contact={
        "name": "PharmaCheck Project"
    },
    license_info={
        "name": "MIT"
    },
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

app.include_router(health.router)
app.include_router(predict.router)
app.include_router(history.router)
app.include_router(analytics.router)
app.include_router(export.router)


# ---------------------------------------------------------------------------
# Root health endpoint
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return {
        "service": "PharmaCheck API",
        "version": APP_VERSION,
        "status": "running",
    }