"""Evaluate a trained checkpoint on the test set and explain its mistakes.

Uses the folder layout made by ``scripts/prepare_data.py`` and a checkpoint made by
``src/train.py``. Writes everything to one output folder
(``<checkpoint folder>/eval-<split>/`` by default):

    metrics.json          accuracy, top-3 accuracy, macro / weighted F1, number of images
    report.txt            precision, recall and F1 for every class (scikit-learn)
    confusion_matrix.png  which dish is mistaken for which (rows normalised = recall)
    confused_pairs.csv    the most frequent "true -> predicted" mistakes
    mistakes.csv          every wrong prediction, most confident first
    mistakes.png          grid of the most confident wrong predictions
    gradcam.png           Grad-CAM heatmaps: which part of the photo drove the prediction

Usage:
    python -m src.evaluate --checkpoint runs/efficientnet_b0-finetune/best.pt --data-dir data
    python -m src.evaluate --checkpoint runs/efficientnet_b0-baseline/best.pt --split val
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from matplotlib.figure import Figure
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from timm.data import create_transform, resolve_data_config
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.train import get_device, load_checkpoint


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on data/<split>")
    parser.add_argument("--checkpoint", type=Path, required=True, help="best.pt from train.py")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="prepared dataset")
    parser.add_argument("--split", default="test", help="sub-folder to evaluate on")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes")
    parser.add_argument(
        "--top-mistakes", type=int, default=16, help="wrong predictions to show in mistakes.png"
    )
    parser.add_argument("--gradcam", type=int, default=8, help="images in gradcam.png (0 = skip)")
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="default: <checkpoint folder>/eval-<split>"
    )
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = args.checkpoint.parent / f"eval-{args.split}"
    return args


# --------------------------------------------------------------------------- data + predictions


def build_eval_transform(model: nn.Module, img_size: int) -> tuple[Any, tuple, tuple]:
    """Return (eval transform, mean, std): the same resize + crop + normalise as in training."""
    config = resolve_data_config({"input_size": (3, img_size, img_size)}, model=model)
    return create_transform(**config, is_training=False), config["mean"], config["std"]


def load_split(data_dir: Path, split: str, transform: Any, classes: list[str]) -> ImageFolder:
    """Load ``data_dir/split`` and check it has exactly the classes the model was trained on.

    ImageFolder numbers classes by sorted folder name, so the same folders give the same labels
    as in training. A missing or extra folder would silently shift every label after it.
    """
    dataset = ImageFolder(data_dir / split, transform=transform)
    if dataset.classes != classes:
        different = sorted(set(dataset.classes) ^ set(classes))
        raise ValueError(
            f"'{split}' classes differ from the checkpoint's classes: {', '.join(different)}"
        )
    return dataset


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Run the model over a dataset. Returns (true labels, softmax probabilities [N, classes])."""
    model.eval()
    labels, probs = [], []
    for images, targets in loader:
        logits = model(images.to(device))
        probs.append(logits.softmax(dim=1).cpu())
        labels.append(targets)
    return torch.cat(labels).numpy(), torch.cat(probs).numpy()


# --------------------------------------------------------------------------------------- metrics


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float | int]:
    """Overall numbers for the README Results table."""
    y_pred = probs.argmax(axis=1)
    top3 = np.argsort(probs, axis=1)[:, -3:]  # 3 highest-scoring classes per image
    in_top3 = [label in row for label, row in zip(y_true, top3, strict=True)]
    return {
        "images": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "top3_accuracy": round(float(np.mean(in_top3)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
    }


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> str:
    """Precision, recall and F1 for every class, as a text table."""
    return classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),  # keep every class, even one with no test images
        target_names=classes,
        digits=3,
        zero_division=0,
    )


def most_confused_pairs(cm: np.ndarray, classes: list[str], top: int = 10) -> list[dict[str, Any]]:
    """The ``top`` most frequent mistakes as rows: true class, predicted class, count, share.

    ``share`` is the fraction of the true class's images that went to that wrong class.
    """
    pairs = []
    for t in range(len(classes)):
        row_total = cm[t].sum()
        for p in range(len(classes)):
            if t != p and cm[t, p] > 0:
                pairs.append(
                    {
                        "true": classes[t],
                        "predicted": classes[p],
                        "count": int(cm[t, p]),
                        "share": round(float(cm[t, p] / row_total), 3),
                    }
                )
    pairs.sort(key=lambda row: (-row["count"], -row["share"]))
    return pairs[:top]


def list_mistakes(
    dataset: ImageFolder, y_true: np.ndarray, probs: np.ndarray
) -> list[dict[str, Any]]:
    """Every wrong prediction, most confident first (the most "surprising" mistakes on top)."""
    y_pred = probs.argmax(axis=1)
    rows = [
        {
            "index": int(i),
            "path": dataset.samples[i][0],
            "true": dataset.classes[y_true[i]],
            "predicted": dataset.classes[y_pred[i]],
            "confidence": round(float(probs[i, y_pred[i]]), 4),
        }
        for i in np.flatnonzero(y_pred != y_true)
    ]
    rows.sort(key=lambda row: -row["confidence"])
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    """Write rows to CSV (header only if there are no rows)."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ------------------------------------------------------------------------------------- figures


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], path: Path) -> None:
    """Save the confusion matrix with each row divided by its total (diagonal = recall)."""
    row_totals = cm.sum(axis=1, keepdims=True)
    normalised = np.divide(cm, row_totals, out=np.zeros(cm.shape), where=row_totals > 0)

    size = max(6.0, 0.4 * len(classes) + 2)
    fig = Figure(figsize=(size, size))
    ax = fig.subplots()
    ConfusionMatrixDisplay(normalised, display_labels=classes).plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        include_values=len(classes) <= 12,  # 30 x 30 numbers would be unreadable
        values_format=".2f",
        colorbar=True,
    )
    ax.set_title("Confusion matrix (rows normalised: diagonal = recall)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def plot_image_grid(
    images: list[np.ndarray], titles: list[str], path: Path, columns: int = 4
) -> None:
    """Save images (H x W x 3, uint8 or 0-1 floats) in a grid, with a title over each one."""
    rows = max(1, -(-len(images) // columns))  # ceiling division
    fig = Figure(figsize=(3 * columns, 3.3 * rows))
    axes = fig.subplots(rows, columns, squeeze=False).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, image, title in zip(axes, images, titles, strict=False):  # spare cells stay empty
        ax.imshow(image)
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)


def mistakes_figure(mistakes: list[dict[str, Any]], path: Path, top: int = 16) -> None:
    """Grid of the ``top`` most confident wrong predictions, using the original photos."""
    images, titles = [], []
    for row in mistakes[:top]:
        with Image.open(row["path"]) as img:
            thumb = img.convert("RGB")
            thumb.thumbnail((256, 256))
            images.append(np.asarray(thumb))
        titles.append(f"true: {row['true']}\npred: {row['predicted']} ({row['confidence']:.0%})")
    plot_image_grid(images, titles, path)


# ------------------------------------------------------------------------------------ Grad-CAM


def gradcam_target_layer(model: nn.Module) -> nn.Module:
    """The last convolutional stage, whose feature maps Grad-CAM turns into a heatmap.

    EfficientNet in timm: ``model.blocks[-1]``. ConvNeXt: ``stages[-1]``. ResNet: ``layer4``.
    """
    if hasattr(model, "blocks"):
        return model.blocks[-1]
    if hasattr(model, "stages"):
        return model.stages[-1]
    if hasattr(model, "layer4"):
        return model.layer4
    raise ValueError(f"No Grad-CAM layer known for {type(model).__name__}; add it here.")


def denormalize(tensor: torch.Tensor, mean: tuple, std: tuple) -> np.ndarray:
    """Undo the input normalisation: (3, H, W) tensor -> (H, W, 3) float image in [0, 1]."""
    image = tensor.cpu() * torch.tensor(std).view(3, 1, 1) + torch.tensor(mean).view(3, 1, 1)
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def pick_gradcam_samples(y_true: np.ndarray, probs: np.ndarray, n: int) -> list[int]:
    """Choose ``n`` images to explain: about half the most confident mistakes, and for the
    rest the most confident correct prediction of different classes (one per class)."""
    y_pred = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    by_confidence = np.argsort(-confidence)

    wrong = [int(i) for i in by_confidence if y_pred[i] != y_true[i]][: n // 2]
    correct, seen_classes = [], set()
    for i in by_confidence:
        if y_pred[i] == y_true[i] and y_true[i] not in seen_classes:
            correct.append(int(i))
            seen_classes.add(y_true[i])
        if len(correct) + len(wrong) >= n:
            break
    return correct + wrong


def gradcam_figure(
    model: nn.Module,
    dataset: ImageFolder,
    indices: list[int],
    probs: np.ndarray,
    mean: tuple,
    std: tuple,
    device: torch.device,
    path: Path,
) -> None:
    """Save pairs of (photo, Grad-CAM overlay) for the chosen images.

    The heatmap is computed for the *predicted* class, so red areas show what the model
    looked at to make its decision, right or wrong.
    """
    batch = torch.stack([dataset[i][0] for i in indices]).to(device)
    with GradCAM(model=model, target_layers=[gradcam_target_layer(model)]) as cam:
        heatmaps = cam(input_tensor=batch, targets=None)  # None = top predicted class

    images, titles = [], []
    for k, i in enumerate(indices):
        photo = denormalize(batch[k], mean, std)
        true_name = dataset.classes[dataset.targets[i]]
        pred = int(probs[i].argmax())
        mark = "OK" if pred == dataset.targets[i] else "WRONG"
        images += [photo, show_cam_on_image(photo.astype(np.float32), heatmaps[k], use_rgb=True)]
        titles += [f"true: {true_name}", f"pred: {dataset.classes[pred]} ({mark})"]
    plot_image_grid(images, titles, path, columns=4)


# ----------------------------------------------------------------------------------------- main


def evaluate_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    """Run the full evaluation described by ``args``. Returns the metrics dict."""
    device = get_device()
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    classes: list[str] = checkpoint["classes"]
    transform, mean, std = build_eval_transform(model, checkpoint["img_size"])
    dataset = load_split(args.data_dir, args.split, transform, classes)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)

    print(f"Evaluating {args.checkpoint} on {len(dataset)} '{args.split}' images ({device})")
    y_true, probs = predict(model, loader, device)
    y_pred = probs.argmax(axis=1)

    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    metrics = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        **compute_metrics(y_true, probs),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report = per_class_report(y_true, y_pred, classes)
    (out / "report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    plot_confusion_matrix(cm, classes, out / "confusion_matrix.png")
    pairs = most_confused_pairs(cm, classes)
    write_csv(out / "confused_pairs.csv", pairs, ["true", "predicted", "count", "share"])

    mistakes = list_mistakes(dataset, y_true, probs)
    write_csv(out / "mistakes.csv", mistakes, ["path", "true", "predicted", "confidence"])
    if mistakes and args.top_mistakes > 0:
        mistakes_figure(mistakes, out / "mistakes.png", args.top_mistakes)

    if args.gradcam > 0:
        indices = pick_gradcam_samples(y_true, probs, args.gradcam)
        gradcam_figure(model, dataset, indices, probs, mean, std, device, out / "gradcam.png")

    print(report)
    print(
        f"Accuracy {metrics['accuracy']:.3f} | top-3 {metrics['top3_accuracy']:.3f} "
        f"| macro F1 {metrics['macro_f1']:.3f} | mistakes: {len(mistakes)}"
    )
    for row in pairs[:5]:
        print(f"  {row['true']} -> {row['predicted']}: {row['count']} ({row['share']:.0%})")
    print(f"Results saved in {out}")
    return metrics


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.checkpoint.is_file():
        print(f"Error: checkpoint {args.checkpoint} not found. Train first.", file=sys.stderr)
        return 1
    if not (args.data_dir / args.split).is_dir():
        print(
            f"Error: {args.data_dir / args.split} not found. "
            "Run scripts/prepare_data.py first (see README).",
            file=sys.stderr,
        )
        return 1
    try:
        evaluate_checkpoint(args)
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
