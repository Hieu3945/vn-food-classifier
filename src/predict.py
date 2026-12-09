"""Classify single photos with a trained checkpoint. Shared by the web demo and the API.

``app.py`` (Gradio) and ``api.py`` (FastAPI) both load the model once with
:meth:`FoodClassifier.from_checkpoint` and then call :meth:`FoodClassifier.predict` for every
photo. Keeping this logic in one place means the demo and the API always give the same answer.

The checkpoint path comes from the ``MODEL_PATH`` environment variable, or defaults to the
fine-tuned run made by ``src/train.py``:

    runs/efficientnet_b0-finetune/best.pt

Usage (prints the top 3 dishes for a photo):
    python -m src.predict path/to/photo.jpg
    python -m src.predict path/to/photo.jpg --checkpoint runs/efficientnet_b0-baseline/best.pt
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from timm.data import create_transform, resolve_data_config
from torch import nn

from src.train import get_device, load_checkpoint

DEFAULT_CHECKPOINT = Path("runs") / "efficientnet_b0-finetune" / "best.pt"


class InvalidImageError(ValueError):
    """The uploaded data is not an image that Pillow can open."""


@dataclass
class Prediction:
    """One possible dish and how sure the model is about it (0 to 1)."""

    label: str
    probability: float


def checkpoint_path() -> Path:
    """Where to load the model from: ``MODEL_PATH`` if set, else the default fine-tuned run."""
    return Path(os.getenv("MODEL_PATH") or DEFAULT_CHECKPOINT)


def display_name(label: str) -> str:
    """Folder name -> text for people: ``"banh_mi"`` -> ``"Banh mi"``."""
    text = label.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def load_image(data: bytes) -> Image.Image:
    """Open image bytes (JPEG, PNG, WebP...) as an RGB Pillow image.

    Raises InvalidImageError if the bytes are not an image.
    """
    try:
        image = Image.open(io.BytesIO(data))
        image.load()  # read the whole file now, so a truncated file fails here
    except (UnidentifiedImageError, OSError) as err:
        raise InvalidImageError("the file is not a valid image") from err
    return prepare_image(image)


def prepare_image(image: Image.Image) -> Image.Image:
    """Rotate phone photos the right way up and convert to 3-channel RGB.

    Phones often save a photo sideways plus an EXIF "rotate me" tag; browsers apply the tag,
    Pillow does not, so without ``exif_transpose`` the model would see a rotated dish.
    PNGs with transparency and greyscale photos are converted to RGB, like the training data.
    """
    return ImageOps.exif_transpose(image).convert("RGB")


class FoodClassifier:
    """A trained model plus everything needed to use it: class names and preprocessing."""

    def __init__(
        self,
        model: nn.Module,
        classes: list[str],
        transform: Any,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model.eval()
        self.classes = classes
        self.transform = transform
        self.device = torch.device(device)

    @classmethod
    def from_checkpoint(
        cls, path: Path | str, device: torch.device | str | None = None
    ) -> FoodClassifier:
        """Load a ``best.pt`` made by ``src/train.py`` (GPU if there is one, else CPU)."""
        device = device or get_device()
        model, checkpoint = load_checkpoint(path, device)
        size = checkpoint["img_size"]
        # Same resize + center crop + normalisation as the validation images in training.
        config = resolve_data_config({"input_size": (3, size, size)}, model=model)
        transform = create_transform(**config, is_training=False)
        return cls(model, checkpoint["classes"], transform, device)

    @torch.no_grad()
    def probabilities(self, image: Image.Image) -> dict[str, float]:
        """Probability of every class for one photo, highest first."""
        batch = self.transform(prepare_image(image)).unsqueeze(0).to(self.device)
        probs = self.model(batch).softmax(dim=1)[0].cpu().tolist()
        pairs = sorted(zip(self.classes, probs, strict=True), key=lambda pair: -pair[1])
        return {label: float(prob) for label, prob in pairs}

    def predict(self, image: Image.Image, top_k: int = 3) -> list[Prediction]:
        """The ``top_k`` most likely dishes for one photo, most likely first."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        probs = self.probabilities(image)
        return [
            Prediction(label=label, probability=round(prob, 4))
            for label, prob in list(probs.items())[:top_k]
        ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict the dish in one photo")
    parser.add_argument("image", type=Path, help="photo to classify")
    parser.add_argument("--checkpoint", type=Path, default=None, help="default: MODEL_PATH env")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args(argv)

    path = args.checkpoint or checkpoint_path()
    if not path.is_file():
        print(f"Error: checkpoint {path} not found. Train first (see README).", file=sys.stderr)
        return 1
    try:
        image = load_image(args.image.read_bytes())
    except (OSError, InvalidImageError) as err:
        print(f"Error: cannot read {args.image}: {err}", file=sys.stderr)
        return 1

    classifier = FoodClassifier.from_checkpoint(path)
    for rank, pred in enumerate(classifier.predict(image, args.top_k), start=1):
        print(f"{rank}. {display_name(pred.label):<20} {pred.probability:6.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
