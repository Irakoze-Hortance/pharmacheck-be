"""
app/models/__init__.py
========================
Re-exports so callers can do `from app.models import X` instead of
reaching into submodules directly. Keeps both import styles working
across the codebase (some route files use one, some the other).
"""
from app.models.history import ObservationDetail, ObservationSummary
from app.models.prediction import ClassProbability

__all__ = [
    "ObservationSummary",
    "ObservationDetail",
    "ClassProbability",
]