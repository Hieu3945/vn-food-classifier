"""Tests for src/train.py on a tiny fake dataset.

They use random weights (``pretrained=False``) and 32x32 images, so nothing is downloaded and
everything runs on a laptop CPU in a few seconds.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn

from src.train import (
    METRIC_FIELDS,
    append_metrics,
    build_loaders,
    build_model,
    build_transforms,
    count_parameters,
    get_device,
    load_checkpoint,
    main,
    parse_args,
    train_one_epoch,
)

CLASSES = ["banh_mi", "com_tam", "pho"]
MODEL = "efficientnet_b0"


def make_images(folder: Path, n: int, color: tuple[int, int, int]) -> None:
    """Create ``n`` small JPEG files of one colour (with a little variation) in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        shade = tuple(min(255, c + i * 5) for c in color)
        Image.new("RGB", (40, 40), color=shade).save(folder / f"img{i}.jpg")


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """data/train and data/val with three classes, one colour per class."""
    colors = [(200, 40, 40), (40, 200, 40), (40, 40, 200)]
    root = tmp_path / "data"
    for name, color in zip(CLASSES, colors, strict=True):
        make_images(root / "train" / name, 6, color)
        make_images(root / "val" / name, 2, color)
    return root


def run_args(data_dir: Path, out: Path, *extra: str) -> list[str]:
    """Command-line arguments for a tiny, fast training run."""
    return [
        "--data-dir", str(data_dir),
        "--model", MODEL,
        "--no-pretrained",
        "--img-size", "32",
        "--batch-size", "4",
        "--num-workers", "0",
        "--output-dir", str(out),
        *extra,
    ]  # fmt: skip


def test_parse_args_defaults_and_output_dir() -> None:
    args = parse_args([])
    assert args.model == "efficientnet_b0"
    assert args.pretrained is True
    assert args.baseline is False
    assert args.output_dir == Path("runs") / "efficientnet_b0-finetune"

    baseline = parse_args(["--baseline", "--model", "convnext_tiny"])
    assert baseline.output_dir == Path("runs") / "convnext_tiny-baseline"


def test_parse_args_rejects_zero_epochs() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--epochs", "0"])


def test_frozen_backbone_trains_only_the_classifier() -> None:
    model = build_model(MODEL, num_classes=3, pretrained=False, freeze_backbone=True)
    trainable, total = count_parameters(model)
    classifier_params = sum(p.numel() for p in model.get_classifier().parameters())

    assert trainable == classifier_params  # 1280 * 3 weights + 3 biases for EfficientNet-B0
    assert trainable < total
    assert model.get_classifier().out_features == 3


def test_full_finetune_trains_everything() -> None:
    model = build_model(MODEL, num_classes=3, pretrained=False)
    trainable, total = count_parameters(model)
    assert trainable == total


def test_build_transforms_uses_requested_size() -> None:
    model = build_model(MODEL, num_classes=3, pretrained=False)
    train_tf, eval_tf, size = build_transforms(model, img_size=32)
    image = Image.new("RGB", (50, 40))

    assert size == 32
    assert train_tf(image).shape == (3, 32, 32)
    assert eval_tf(image).shape == (3, 32, 32)


def test_build_loaders_reads_classes(data_dir: Path) -> None:
    model = build_model(MODEL, num_classes=3, pretrained=False)
    train_tf, eval_tf, _ = build_transforms(model, img_size=32)
    train_dl, val_dl, classes = build_loaders(data_dir, train_tf, eval_tf, 4, 0)

    assert classes == CLASSES
    assert len(train_dl.dataset) == 18
    assert len(val_dl.dataset) == 6


def test_build_loaders_rejects_different_classes(data_dir: Path) -> None:
    make_images(data_dir / "train" / "bun_bo_hue", 3, (90, 90, 90))  # only in train
    with pytest.raises(ValueError, match="bun_bo_hue"):
        build_loaders(data_dir, None, None, 4, 0)


def test_baseline_epoch_keeps_backbone_unchanged(data_dir: Path) -> None:
    torch.manual_seed(0)
    model = build_model(MODEL, num_classes=3, pretrained=False, freeze_backbone=True)
    train_tf, eval_tf, _ = build_transforms(model, img_size=32)
    train_dl, _, _ = build_loaders(data_dir, train_tf, eval_tf, 4, 0)

    stem_before = model.conv_stem.weight.clone()
    bn_mean_before = model.bn1.running_mean.clone()
    head_before = model.get_classifier().weight.clone()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    loss, acc = train_one_epoch(
        model, train_dl, nn.CrossEntropyLoss(), optimizer, get_device(), scaler, True
    )

    assert loss > 0 and 0 <= acc <= 1
    assert torch.equal(model.conv_stem.weight, stem_before)  # frozen weights
    assert torch.equal(model.bn1.running_mean, bn_mean_before)  # BatchNorm stats too
    assert not torch.equal(model.get_classifier().weight, head_before)  # head learned


def test_append_metrics_writes_header_once(tmp_path: Path) -> None:
    path = tmp_path / "metrics.csv"
    row = {field: 1 for field in METRIC_FIELDS}
    append_metrics(path, row)
    append_metrics(path, {**row, "epoch": 2})

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(METRIC_FIELDS)
    assert len(lines) == 3


def test_main_trains_and_saves_checkpoint(data_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    assert main(run_args(data_dir, out, "--epochs", "2")) == 0

    with (out / "metrics.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["epoch"] for r in rows] == ["1", "2"]
    assert all(0 <= float(r["val_acc"]) <= 1 for r in rows)

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "finetune"
    assert summary["best_epoch"] in (1, 2)
    assert summary["img_size"] == 32

    model, checkpoint = load_checkpoint(out / "best.pt")
    assert checkpoint["classes"] == CLASSES
    assert checkpoint["model_name"] == MODEL
    assert not model.training
    with torch.no_grad():
        assert model(torch.randn(1, 3, 32, 32)).shape == (1, 3)


def test_main_baseline_mode(data_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "baseline"
    assert main(run_args(data_dir, out, "--epochs", "1", "--baseline", "--lr", "1e-3")) == 0

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "baseline"
    assert summary["trainable_params"] == 1280 * 3 + 3
    assert (out / "best.pt").exists()


def test_main_without_data_fails_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(run_args(tmp_path / "missing", tmp_path / "out")) == 1
    assert "prepare_data" in capsys.readouterr().err
