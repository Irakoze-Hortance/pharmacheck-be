import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from app.core import scanner
# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def create_test_image_bytes(color=(255, 0, 0)):
    img = Image.new("RGB", (100, 100), color)

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG")

    return buffer.getvalue()


# -------------------------------------------------------------------
# decode_image tests
# -------------------------------------------------------------------

def test_decode_image_success():
    raw = create_test_image_bytes()

    image = scanner.decode_image(raw)

    assert isinstance(image, Image.Image)
    assert image.mode == "RGB"


def test_decode_image_invalid_bytes():
    with pytest.raises(Exception):
        scanner.decode_image(b"not-an-image")


# -------------------------------------------------------------------
# preprocess tests
# -------------------------------------------------------------------

def test_preprocess_for_similarity_shape():
    raw = create_test_image_bytes()

    feature = scanner.preprocess_for_similarity(raw)

    assert isinstance(feature, np.ndarray)

    # 64x64 RGB flattened
    assert feature.shape == (64 * 64 * 3,)


def test_preprocess_feature_is_normalized():
    raw = create_test_image_bytes()

    feature = scanner.preprocess_for_similarity(raw)

    norm = np.linalg.norm(feature)

    assert pytest.approx(norm, rel=1e-5) == 1.0


def test_preprocess_preview():
    raw = create_test_image_bytes()

    image = scanner.preprocess_for_preview(raw)

    assert isinstance(image, Image.Image)
    assert image.size == (100, 100)


# -------------------------------------------------------------------
# label resolution
# -------------------------------------------------------------------

def test_resolve_label_verdict_authentic():

    result = scanner._resolve_label_verdict(
        {
            "authentic": 1,
            "counterfeit": 0
        }
    )

    assert result == "authentic"


def test_resolve_label_verdict_counterfeit():

    result = scanner._resolve_label_verdict(
        {
            "authentic": 0,
            "counterfeit": 1
        }
    )

    assert result == "counterfeit"


def test_resolve_label_verdict_unknown():

    result = scanner._resolve_label_verdict(
        {
            "authentic": 0,
            "counterfeit": 0
        }
    )

    assert result is None


# -------------------------------------------------------------------
# similarity search
# -------------------------------------------------------------------

def test_similarity_search_empty_index(monkeypatch):

    monkeypatch.setattr(
        scanner,
        "DATASET_INDEX",
        []
    )

    feature = np.ones(10)

    item, score, matches = scanner._similarity_search(feature)

    assert item is None
    assert score == 0
    assert matches == []


def test_similarity_search_returns_best_match(monkeypatch):

    item1 = scanner.DatasetItem(
        split="train",
        filename="a.jpg",
        labels={
            "authentic": 1,
            "counterfeit": 0
        },
        feature=np.array([1,0,0])
    )

    item2 = scanner.DatasetItem(
        split="train",
        filename="b.jpg",
        labels={
            "authentic":0,
            "counterfeit":1
        },
        feature=np.array([0,1,0])
    )

    monkeypatch.setattr(
        scanner,
        "DATASET_INDEX",
        [
            item1,
            item2
        ]
    )

    item, score, matches = scanner._similarity_search(
        np.array([1,0,0])
    )

    assert item.filename == "a.jpg"
    assert score == 1
    assert len(matches) == 2


# -------------------------------------------------------------------
# run_scan tests
# -------------------------------------------------------------------

def test_run_scan_low_similarity_forces_counterfeit(monkeypatch):

    raw = create_test_image_bytes()

    fake_item = scanner.DatasetItem(
        split="train",
        filename="ref.jpg",
        labels={
            "authentic":1,
            "counterfeit":0
        },
        feature=np.ones(64*64*3)
    )

    monkeypatch.setattr(
        scanner,
        "DATASET_INDEX",
        [fake_item]
    )


    monkeypatch.setattr(
        scanner,
        "preprocess_for_similarity",
        lambda x: np.zeros(64*64*3)
    )


    monkeypatch.setattr(
        scanner.inference,
        "MODEL_BACKEND",
        "none"
    )


    monkeypatch.setattr(
        scanner.db,
        "insert_observation",
        lambda x: None
    )


    result = scanner.run_scan(
        raw,
        "test.jpg"
    )


    assert result.verdict == "counterfeit"


def test_run_scan_high_similarity_uses_dataset_label(monkeypatch):

    raw = create_test_image_bytes()


    fake_item = scanner.DatasetItem(
        split="train",
        filename="auth.jpg",
        labels={
            "authentic":1,
            "counterfeit":0
        },
        feature=np.ones(64*64*3)
    )


    monkeypatch.setattr(
        scanner,
        "DATASET_INDEX",
        [fake_item]
    )


    monkeypatch.setattr(
        scanner,
        "preprocess_for_similarity",
        lambda x: np.ones(64*64*3)
    )


    monkeypatch.setattr(
        scanner.inference,
        "MODEL_BACKEND",
        "none"
    )


    monkeypatch.setattr(
        scanner.db,
        "insert_observation",
        lambda x: None
    )


    result = scanner.run_scan(
        raw,
        "auth.jpg"
    )


    assert result.verdict == "authentic"


# -------------------------------------------------------------------
# pending capture
# -------------------------------------------------------------------

def test_create_pending_capture(tmp_path, monkeypatch):

    monkeypatch.setattr(
        scanner,
        "PENDING_CAPTURE_DIR",
        tmp_path
    )


    monkeypatch.setattr(
        scanner.db,
        "insert_observation",
        lambda x: None
    )


    raw = create_test_image_bytes()


    result = scanner.create_pending_capture(
        raw,
        "camera.jpg"
    )


    assert result.status == "pending"

    files = list(tmp_path.glob("*.jpg"))

    assert len(files) == 1


# -------------------------------------------------------------------
# dataset index
# -------------------------------------------------------------------

def test_build_dataset_index_missing_root(tmp_path, monkeypatch):

    monkeypatch.setattr(
        scanner,
        "DATA_ROOT",
        tmp_path / "missing"
    )

    result = scanner.build_dataset_index()

    assert result == []