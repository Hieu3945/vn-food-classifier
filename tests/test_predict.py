"""Tests for src/predict.py, with a tiny random-weight model (see conftest.py)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from src.predict import (
    DEFAULT_CHECKPOINT,
    FoodClassifier,
    InvalidImageError,
    checkpoint_path,
    display_name,
    load_image,
    main,
    prepare_image,
)
from tests.conftest import CLASSES, image_bytes


def test_checkpoint_path_default_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MODEL_PATH", raising=False)
    assert checkpoint_path() == DEFAULT_CHECKPOINT
    monkeypatch.setenv("MODEL_PATH", "models/best.pt")
    assert checkpoint_path() == Path("models/best.pt")


def test_display_name() -> None:
    assert display_name("banh_mi") == "Banh mi"
    assert display_name("Bun bo Hue") == "Bun bo Hue"


@pytest.mark.parametrize(
    ("fmt", "mode"), [("JPEG", "RGB"), ("PNG", "RGBA"), ("PNG", "L"), ("WEBP", "RGB")]
)
def test_load_image_returns_rgb(fmt: str, mode: str) -> None:
    image = load_image(image_bytes(fmt, mode))
    assert image.mode == "RGB"
    assert image.size == (40, 30)


@pytest.mark.parametrize("data", [b"", b"not an image", image_bytes()[:50]])
def test_load_image_rejects_bad_data(data: bytes) -> None:
    with pytest.raises(InvalidImageError):
        load_image(data)


def test_prepare_image_applies_exif_rotation() -> None:
    # A 40x30 photo saved with the EXIF tag "rotate 90 degrees to display", like phones do.
    buffer = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6  # 0x0112 = Orientation tag, 6 = rotate 90 degrees
    Image.new("RGB", (40, 30)).save(buffer, format="JPEG", exif=exif)
    buffer.seek(0)
    assert prepare_image(Image.open(buffer)).size == (30, 40)


def test_from_checkpoint_restores_classes(classifier: FoodClassifier) -> None:
    assert classifier.classes == CLASSES
    assert not classifier.model.training  # eval mode: dropout off, BatchNorm frozen


def test_probabilities_sum_to_one_sorted(classifier: FoodClassifier) -> None:
    probs = classifier.probabilities(load_image(image_bytes()))
    assert set(probs) == set(CLASSES)
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-5)
    values = list(probs.values())
    assert values == sorted(values, reverse=True)


def test_predict_top_k(classifier: FoodClassifier) -> None:
    image = load_image(image_bytes())
    top2 = classifier.predict(image, top_k=2)
    assert len(top2) == 2
    assert top2[0].probability >= top2[1].probability
    assert top2[0].label in CLASSES
    assert len(classifier.predict(image, top_k=10)) == len(CLASSES)  # capped at classes
    with pytest.raises(ValueError):
        classifier.predict(image, top_k=0)


def test_predict_is_deterministic(classifier: FoodClassifier) -> None:
    image = load_image(image_bytes())
    assert classifier.predict(image) == classifier.predict(image)


def test_main_prints_top_k(
    tiny_checkpoint: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    photo = tmp_path / "photo.png"
    photo.write_bytes(image_bytes("PNG"))
    assert main([str(photo), "--checkpoint", str(tiny_checkpoint), "--top-k", "2"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("1. ")


def test_main_errors(tiny_checkpoint: Path, tmp_path: Path) -> None:
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(image_bytes())
    assert main([str(photo), "--checkpoint", str(tmp_path / "missing.pt")]) == 1
    assert main([str(tmp_path / "missing.jpg"), "--checkpoint", str(tiny_checkpoint)]) == 1
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    assert main([str(bad), "--checkpoint", str(tiny_checkpoint)]) == 1
