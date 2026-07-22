"""
app/core/inference.py
=====================
CNN model loader and inference dispatcher.

Priority order:
  1. TFLite INT8  — matches the Android on-device deployment exactly
  2. Keras        — development / training environment fallback
  3. Pixel-similarity heuristic — no model available (baseline)

Call init_model() once at startup, then run_inference() per request.
"""
from __future__ import annotations

import logging
import time
from typing import Optional, Tuple

import numpy as np
from fastapi import HTTPException
from PIL import Image

from app.config import CLASS_NAMES, CONF_THRESHOLD, IMG_SIZE, MODEL_KERAS, MODEL_TFLITE
from app.models import ClassProbability

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level state (loaded once at startup via init_model)
# ---------------------------------------------------------------------------
MODEL_BACKEND: str = "none"
MODEL_VERSION: str = "unavailable"

_tflite_interp   = None
_tflite_in_idx:  int = 0
_tflite_out_idx: int = 0
_tflite_in_dtype = None
_keras_model     = None

InferenceResult = Tuple[str, float, ClassProbability, float]
# (verdict, confidence, ClassProbability, inference_ms)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_tflite() -> bool:
    global _tflite_interp, _tflite_in_idx, _tflite_out_idx, _tflite_in_dtype
    if not MODEL_TFLITE.exists():
        return False
    try:
        try:
            import tflite_runtime.interpreter as tflite  # type: ignore
            interp = tflite.Interpreter(model_path=str(MODEL_TFLITE))
        except ImportError:
            import tensorflow as tf
            interp = tf.lite.Interpreter(model_path=str(MODEL_TFLITE))
        interp.allocate_tensors()
        inp = interp.get_input_details()[0]
        out = interp.get_output_details()[0]
        _tflite_interp   = interp
        _tflite_in_idx   = inp["index"]
        _tflite_out_idx  = out["index"]
        _tflite_in_dtype = inp["dtype"]
        log.info("TFLite loaded: %s  input_dtype=%s", MODEL_TFLITE.name, inp["dtype"])
        return True
    except Exception as exc:
        log.warning("TFLite load failed: %s", exc)
        return False


def _load_keras() -> bool:
    global _keras_model
    if not MODEL_KERAS.exists():
        return False
    try:
        import tensorflow as tf
        _keras_model = tf.keras.models.load_model(str(MODEL_KERAS))
        log.info("Keras model loaded: %s", MODEL_KERAS.name)
        return True
    except Exception as exc:
        log.warning("Keras load failed: %s", exc)
        return False


def init_model() -> None:
    """
    Load the best available model backend.
    Called once from app startup; sets module-level MODEL_BACKEND / MODEL_VERSION.
    """
    global MODEL_BACKEND, MODEL_VERSION
    if _load_tflite():
        MODEL_BACKEND = "tflite-int8"
        MODEL_VERSION = MODEL_TFLITE.stem
    elif _load_keras():
        MODEL_BACKEND = "keras"
        MODEL_VERSION = MODEL_KERAS.stem
    else:
        MODEL_BACKEND = "pixel-similarity"
        MODEL_VERSION = "baseline-v1"
        log.warning("No trained model found — falling back to pixel-similarity heuristic.")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(image: Image.Image) -> InferenceResult:
    """
    Run the loaded model on a PIL RGB image.

    Verdict policy: the raw model output is whichever class has the higher
    probability, but we only trust that as "authentic" if it clears
    CONF_THRESHOLD. Anything below threshold — including cases where
    "authentic" narrowly out-scored "counterfeit" — is reported as
    'counterfeit' (fail closed) rather than surfacing an unqualified
    authentic verdict. `confidence` always reflects the winning class's raw
    probability, independent of how the verdict was decided, so the UI can
    still show e.g. "86.0% confidence, Counterfeit" accurately.

    Returns
    -------
    verdict      : 'authentic' | 'counterfeit'
    confidence   : winning-class probability
    probabilities: ClassProbability (one float per class)
    inference_ms : wall-clock inference time in milliseconds
    """
    t0 = time.perf_counter()

    if MODEL_BACKEND == "tflite-int8":
        img_r = image.resize(IMG_SIZE, Image.LANCZOS)
        arr   = np.asarray(img_r, dtype=np.uint8 if _tflite_in_dtype == np.uint8 else np.float32)
        if _tflite_in_dtype != np.uint8:
            arr = arr / 255.0
        _tflite_interp.set_tensor(_tflite_in_idx, np.expand_dims(arr, 0))
        _tflite_interp.invoke()
        raw_out = _tflite_interp.get_tensor(_tflite_out_idx)[0]
        probs   = (
            raw_out.astype(np.float32) / 255.0
            if _tflite_in_dtype == np.uint8
            else raw_out.astype(np.float32)
        )

    elif MODEL_BACKEND == "keras":
        arr   = np.asarray(image.resize(IMG_SIZE, Image.LANCZOS), dtype=np.float32)
        probs = _keras_model.predict(np.expand_dims(arr, 0), verbose=0)[0]

    else:
        # Pixel-heuristic: mean brightness as a naive authenticity proxy
        arr   = np.asarray(image.resize(IMG_SIZE), dtype=np.float32) / 255.0
        score = float(np.clip(arr.mean() * 1.3, 0.0, 1.0))
        probs = np.array([score, 1.0 - score], dtype=np.float32)

    ms   = (time.perf_counter() - t0) * 1000.0
    idx  = int(np.argmax(probs))
    conf = float(probs[idx])

    raw_label = CLASS_NAMES[idx]
    if raw_label == "authentic" and conf >= CONF_THRESHOLD:
        verdict = "authentic"
    else:
        # Either the model favored "counterfeit" outright, or it favored
        # "authentic" without clearing CONF_THRESHOLD — either way, don't
        # report authentic.
        verdict = "counterfeit"

    cp = ClassProbability(
        authentic   = float(probs[CLASS_NAMES.index("authentic")]),
        counterfeit = float(probs[CLASS_NAMES.index("counterfeit")]),
    )
    return verdict, conf, cp, ms