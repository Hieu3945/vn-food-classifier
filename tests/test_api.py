"""Tests for api.py with FastAPI's TestClient (no real server, no network)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api
from src.predict import FoodClassifier
from tests.conftest import CLASSES, image_bytes


@pytest.fixture
def client(classifier: FoodClassifier) -> Iterator[TestClient]:
    with TestClient(api.create_app(classifier)) as test_client:
        yield test_client


@pytest.fixture
def client_without_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pt"))
    with TestClient(api.create_app()) as test_client:  # startup finds no checkpoint
        yield test_client


def upload(data: bytes, name: str = "pho.jpg", mime: str = "image/jpeg") -> dict:
    return {"file": (name, data, mime)}


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True, "num_classes": 3}


def test_predict_returns_top_k(client: TestClient) -> None:
    response = client.post("/predict?top_k=2", files=upload(image_bytes()))
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "pho.jpg"
    assert len(body["predictions"]) == 2
    first, second = body["predictions"]
    assert first["label"] in CLASSES
    assert 0 <= second["probability"] <= first["probability"] <= 1


def test_predict_default_top_k_and_png(client: TestClient) -> None:
    response = client.post(
        "/predict", files=upload(image_bytes("PNG", "RGBA"), "a.png", "image/png")
    )
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 3


@pytest.mark.parametrize("top_k", [0, 11])
def test_predict_rejects_bad_top_k(client: TestClient, top_k: int) -> None:
    response = client.post(f"/predict?top_k={top_k}", files=upload(image_bytes()))
    assert response.status_code == 422  # FastAPI validation error


def test_predict_rejects_non_image(client: TestClient) -> None:
    response = client.post("/predict", files=upload(b"hello", "notes.txt", "text/plain"))
    assert response.status_code == 400
    assert "not a valid image" in response.json()["detail"]


def test_predict_rejects_empty_file(client: TestClient) -> None:
    response = client.post("/predict", files=upload(b""))
    assert response.status_code == 400


def test_predict_rejects_too_large(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 100)
    response = client.post("/predict", files=upload(image_bytes(size=(400, 400))))
    assert response.status_code == 413


def test_predict_requires_file(client: TestClient) -> None:
    assert client.post("/predict").status_code == 422


def test_without_model_health_and_503(client_without_model: TestClient) -> None:
    assert client_without_model.get("/health").json()["model_loaded"] is False
    response = client_without_model.post("/predict", files=upload(image_bytes()))
    assert response.status_code == 503


def test_startup_loads_model_from_model_path(
    tiny_checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODEL_PATH", str(tiny_checkpoint))
    with TestClient(api.create_app()) as test_client:
        assert test_client.get("/health").json()["num_classes"] == len(CLASSES)
        assert test_client.post("/predict", files=upload(image_bytes())).status_code == 200
