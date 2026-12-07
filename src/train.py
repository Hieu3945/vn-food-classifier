"""Fine-tune a pretrained timm model (EfficientNet-B0 by default) on the prepared dataset.

Expects the folder layout made by ``scripts/prepare_data.py``:

    data/train/<class>/*.jpg
    data/val/<class>/*.jpg

Two training modes:

* ``--baseline``: freeze the pretrained backbone and train only the last (classifier) layer.
  Fast, and gives a reference number to beat.
* default: fine-tune the whole network with augmentation.

Every run writes to its own output folder (``runs/<model>-<mode>`` by default):

    best.pt        checkpoint with the best validation accuracy (+ class list and settings)
    metrics.csv    one row per epoch: loss, accuracy, learning rate, time
    summary.json   best epoch, best val accuracy and total training time

Usage:
    python -m src.train --data-dir data --baseline --epochs 5 --lr 1e-3
    python -m src.train --data-dir data --epochs 10 --lr 3e-4
    python -m src.train --data-dir data_small --epochs 1 --img-size 128   # quick CPU check
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import timm
import torch
from timm.data import create_transform, resolve_data_config
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import find_classes

METRIC_FIELDS = [
    "epoch",
    "train_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "lr",
    "epoch_time_s",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a timm model on data/train + data/val")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="prepared dataset")
    parser.add_argument("--model", default="efficientnet_b0", help="any timm model name")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4, help="peak learning rate (AdamW)")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--img-size", type=int, default=None, help="input size; default: the model's own (224)"
    )
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument(
        "--baseline", action="store_true", help="freeze the backbone, train the last layer only"
    )
    parser.add_argument(
        "--no-pretrained",
        dest="pretrained",
        action="store_false",
        help="start from random weights (used by tests, not for real training)",
    )
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="default: runs/<model>-<baseline|finetune>"
    )
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.output_dir is None:
        mode = "baseline" if args.baseline else "finetune"
        args.output_dir = Path("runs") / f"{args.model}-{mode}"
    return args


def set_seed(seed: int) -> None:
    """Make shuffling, augmentation and weight init repeatable (on CPU; GPUs add some noise)."""
    random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    """Use the GPU when there is one (Kaggle, Colab), otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(
    model_name: str, num_classes: int, pretrained: bool = True, freeze_backbone: bool = False
) -> nn.Module:
    """Create a timm model with a new classifier layer sized for our classes.

    With ``freeze_backbone=True`` only the classifier layer keeps ``requires_grad=True``.
    """
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
        for param in model.get_classifier().parameters():
            param.requires_grad = True
    return model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (trainable, total) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def build_transforms(model: nn.Module, img_size: int | None = None) -> tuple[Any, Any, int]:
    """Return (train transform, eval transform, image size).

    Train: random resized crop, flip and colour jitter (augmentation). Eval: resize and center
    crop. Both normalise with the mean/std the model was pretrained with (from its config).
    """
    overrides = {"input_size": (3, img_size, img_size)} if img_size else {}
    data_config = resolve_data_config(overrides, model=model)
    train_tf = create_transform(**data_config, is_training=True)
    eval_tf = create_transform(**data_config, is_training=False)
    return train_tf, eval_tf, int(data_config["input_size"][-1])


def build_loaders(
    data_dir: Path,
    train_tf: Any,
    eval_tf: Any,
    batch_size: int = 32,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader, list[str]]:
    """Load ``data_dir/train`` and ``data_dir/val`` as ImageFolder datasets.

    Raises ValueError if the two splits do not have the same classes, because then label 3 in
    train would not mean the same dish as label 3 in val.
    """
    train_ds = ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = ImageFolder(data_dir / "val", transform=eval_tf)
    if train_ds.classes != val_ds.classes:
        missing = sorted(set(train_ds.classes) ^ set(val_ds.classes))
        raise ValueError(f"train and val have different classes: {', '.join(missing)}")

    pin = torch.cuda.is_available()
    train_dl = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin
    )
    val_dl = DataLoader(val_ds, batch_size=batch_size * 2, num_workers=num_workers, pin_memory=pin)
    return train_dl, val_dl, train_ds.classes


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    freeze_backbone: bool = False,
) -> tuple[float, float]:
    """One pass over the training data. Returns (average loss, accuracy)."""
    # With a frozen backbone, eval mode keeps the pretrained BatchNorm statistics unchanged,
    # so the baseline really is "pretrained features + a new last layer".
    model.train(not freeze_backbone)
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        # Mixed precision on GPU: roughly 2x faster with the same accuracy. No-op on CPU.
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            logits = model(images)
            loss = loss_fn(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device
) -> tuple[float, float]:
    """Average loss and accuracy on a dataset, without updating the model."""
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += loss_fn(logits, labels).item() * len(labels)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


def save_checkpoint(
    path: Path,
    model: nn.Module,
    classes: list[str],
    model_name: str,
    img_size: int,
    epoch: int,
    val_acc: float,
) -> None:
    """Save weights together with everything needed to use them later (evaluate, app, API).

    Only plain Python types go in, so the file loads with ``torch.load(weights_only=True)``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "classes": classes,
            "img_size": img_size,
            "epoch": epoch,
            "val_acc": val_acc,
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_checkpoint(
    path: Path | str, device: torch.device | str = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the model from a checkpoint made by :func:`save_checkpoint`.

    Returns the model in eval mode and the checkpoint dict (classes, img_size, ...).
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = timm.create_model(
        checkpoint["model_name"], pretrained=False, num_classes=len(checkpoint["classes"])
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint


def append_metrics(path: Path, row: dict[str, float | int]) -> None:
    """Add one epoch to the metrics CSV, writing the header the first time."""
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def train(args: argparse.Namespace) -> dict[str, Any]:
    """Run the full training loop described by ``args``. Returns the run summary."""
    set_seed(args.seed)
    device = get_device()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.csv"
    metrics_path.unlink(missing_ok=True)  # a re-run of the same folder starts a fresh log

    classes, _ = find_classes(str(args.data_dir / "train"))  # sub-folder names, sorted
    model = build_model(args.model, len(classes), args.pretrained, args.baseline).to(device)
    train_tf, eval_tf, img_size = build_transforms(model, args.img_size)
    train_dl, val_dl, classes = build_loaders(
        args.data_dir, train_tf, eval_tf, args.batch_size, args.num_workers
    )

    trainable, total = count_parameters(model)
    mode = "baseline (frozen backbone)" if args.baseline else "full fine-tune"
    print(f"Device: {device} | model: {args.model} | mode: {mode}")
    print(
        f"Classes: {len(classes)} | train images: {len(train_dl.dataset)} "
        f"| val images: {len(val_dl.dataset)}"
    )
    print(f"Trainable parameters: {trainable:,} of {total:,}")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    # Cosine schedule: start at --lr and smoothly decay towards 0 by the last epoch.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    best_acc, best_epoch = -1.0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(
            model, train_dl, loss_fn, optimizer, device, scaler, args.baseline
        )
        val_loss, val_acc = evaluate(model, val_dl, loss_fn, device)
        scheduler.step()

        epoch_time = time.time() - epoch_start
        append_metrics(
            metrics_path,
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
                "lr": f"{lr:.2e}",
                "epoch_time_s": round(epoch_time, 1),
            },
        )
        is_best = val_acc > best_acc
        if is_best:
            best_acc, best_epoch = val_acc, epoch
            save_checkpoint(
                output_dir / "best.pt", model, classes, args.model, img_size, epoch, val_acc
            )
        print(
            f"epoch {epoch:>2}/{args.epochs}  train loss {train_loss:.3f} acc {train_acc:.3f}  "
            f"val loss {val_loss:.3f} acc {val_acc:.3f}  ({epoch_time:.0f}s)"
            + ("  * saved best" if is_best else "")
        )

    summary = {
        "model": args.model,
        "mode": "baseline" if args.baseline else "finetune",
        "epochs": args.epochs,
        "lr": args.lr,
        "img_size": img_size,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_acc, 4),
        "train_time_min": round((time.time() - start) / 60, 1),
        "trainable_params": trainable,
        "device": str(device),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nBest val accuracy {best_acc:.3f} at epoch {best_epoch}. "
        f"Checkpoint: {output_dir / 'best.pt'}"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not (args.data_dir / "train").is_dir() or not (args.data_dir / "val").is_dir():
        print(
            f"Error: {args.data_dir}/train and {args.data_dir}/val not found. "
            "Run scripts/prepare_data.py first (see README).",
            file=sys.stderr,
        )
        return 1
    try:
        train(args)
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
