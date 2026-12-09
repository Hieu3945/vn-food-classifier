"""Shared test fixtures: a tiny checkpoint and a classifier loaded from it.

The model has random weights (nothing is downloaded) and works on 32x32 images, so loading
it and predicting take well under a second on a laptop CPU.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.predict import FoodClassifier
from src.train import build_model, save_checkpoint

# Tests must not call home: turn off Gradio's usage statistics.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

CLASSES = ["banh_mi", "com_tam", "pho"]
MODEL = "efficientnet_b0"


def image_bytes(fmt: str = "JPEG", mode: str = "RGB", size: tuple[int, int] = (40, 30)) -> bytes:
    """A small one-colour image encoded as ``fmt`` (JPEG, PNG...)."""
    color = (200, 120, 40, 255)[: len(mode)] if mode != "L" else 128
    buffer = io.BytesIO()
    Image.new(mode, size, color=color).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def tiny_checkpoint(tmp_path: Path) -> Path:
    """best.pt of an untrained 3-class model, saved the same way train.py saves it."""
    torch.manual_seed(0)
    model = build_model(MODEL, num_classes=len(CLASSES), pretrained=False)
    path = tmp_path / "run" / "best.pt"
    save_checkpoint(path, model, CLASSES, MODEL, img_size=32, epoch=1, val_acc=0.5)
    return path


@pytest.fixture
def classifier(tiny_checkpoint: Path) -> FoodClassifier:
    return FoodClassifier.from_checkpoint(tiny_checkpoint, device="cpu")
