"""Tests for app.py: the plain functions directly, and the Gradio app is only built
(not launched), to check that every component and event is wired without errors."""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import pytest
from PIL import Image

import app
from src.predict import FoodClassifier
from tests.conftest import image_bytes


def test_classify_returns_all_scores_and_message(classifier: FoodClassifier) -> None:
    scores, message = app.classify(Image.new("RGB", (40, 40), "red"), classifier)
    assert set(scores) == {"Banh mi", "Com tam", "Pho"}
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-5)
    assert next(iter(scores)) in message  # message names the best guess


def test_classify_low_confidence_message(
    classifier: FoodClassifier, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An untrained 3-class model is close to 1/3 per class, below the 50% threshold.
    monkeypatch.setattr(app, "LOW_CONFIDENCE", 1.01)
    _, message = app.classify(Image.new("RGB", (40, 40)), classifier)
    assert message.startswith("Not sure")


def test_classify_without_image_or_model(classifier: FoodClassifier) -> None:
    assert app.classify(None, classifier) == ({}, "Upload a photo first.")
    scores, message = app.classify(Image.new("RGB", (40, 40)), None)
    assert scores == {}
    assert "No trained model" in message


def test_example_images(tmp_path: Path) -> None:
    assert app.example_images(tmp_path / "missing") == []
    (tmp_path / "b.png").write_bytes(image_bytes("PNG"))
    (tmp_path / "a.JPG").write_bytes(image_bytes())
    (tmp_path / "notes.txt").write_text("not a photo")
    names = [Path(p).name for p in app.example_images(tmp_path)]
    assert names == ["a.JPG", "b.png"]


def test_load_default_classifier(tiny_checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_PATH", str(tiny_checkpoint.parent / "missing.pt"))
    assert app.load_default_classifier() is None
    monkeypatch.setenv("MODEL_PATH", str(tiny_checkpoint))
    assert app.load_default_classifier() is not None


@pytest.mark.parametrize("with_model", [True, False])
def test_build_demo(classifier: FoodClassifier, tmp_path: Path, with_model: bool) -> None:
    example = tmp_path / "pho.jpg"
    example.write_bytes(image_bytes())
    demo = app.build_demo(classifier if with_model else None, [str(example)])
    assert isinstance(demo, gr.Blocks)
