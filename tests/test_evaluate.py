"""Tests for src/evaluate.py.

The pure functions are tested on small hand-made arrays. The end-to-end test saves a
random-weight model as a checkpoint and evaluates it on tiny fake images, so nothing is
downloaded and no GPU is needed.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.evaluate import (
    build_eval_transform,
    compute_metrics,
    denormalize,
    gradcam_target_layer,
    list_mistakes,
    load_split,
    main,
    most_confused_pairs,
    parse_args,
    per_class_report,
    pick_gradcam_samples,
    predict,
)
from src.train import build_model, load_checkpoint, save_checkpoint

CLASSES = ["banh_mi", "com_tam", "pho"]
MODEL = "efficientnet_b0"

# 6 images: true labels and the model's probabilities. Predictions: 0, 1, 2, 0, 0, 2.
Y_TRUE = np.array([0, 1, 2, 1, 2, 2])
PROBS = np.array(
    [
        [0.8, 0.1, 0.1],  # correct, confident
        [0.2, 0.7, 0.1],  # correct
        [0.1, 0.2, 0.7],  # correct
        [0.9, 0.05, 0.05],  # wrong: com_tam -> banh_mi, very confident
        [0.5, 0.2, 0.3],  # wrong: pho -> banh_mi, true class is 2nd (inside top-3)
        [0.3, 0.3, 0.4],  # correct, unsure
    ]
)


def make_images(folder: Path, n: int, color: tuple[int, int, int]) -> None:
    """Create ``n`` small JPEG files of one colour (with a little variation) in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        shade = tuple(min(255, c + i * 5) for c in color)
        Image.new("RGB", (40, 40), color=shade).save(folder / f"img{i}.jpg")


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """data/test with three classes, 3 images each."""
    colors = [(200, 40, 40), (40, 200, 40), (40, 40, 200)]
    root = tmp_path / "data"
    for name, color in zip(CLASSES, colors, strict=True):
        make_images(root / "test" / name, 3, color)
    return root


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    """A checkpoint of an untrained model, saved the same way train.py saves best.pt."""
    torch.manual_seed(0)
    model = build_model(MODEL, num_classes=len(CLASSES), pretrained=False)
    path = tmp_path / "run" / "best.pt"
    save_checkpoint(path, model, CLASSES, MODEL, img_size=32, epoch=1, val_acc=0.5)
    return path


def test_parse_args_default_output_dir() -> None:
    args = parse_args(["--checkpoint", "runs/b0/best.pt"])
    assert args.split == "test"
    assert args.output_dir == Path("runs/b0/eval-test")
    assert parse_args(["--checkpoint", "x/best.pt", "--split", "val"]).output_dir == Path(
        "x/eval-val"
    )


def test_compute_metrics() -> None:
    metrics = compute_metrics(Y_TRUE, PROBS)
    assert metrics["images"] == 6
    assert metrics["accuracy"] == round(4 / 6, 4)
    assert metrics["top3_accuracy"] == 1.0  # only 3 classes: the true one is always in top-3
    assert 0 < metrics["macro_f1"] < 1


def test_per_class_report_lists_every_class() -> None:
    report = per_class_report(Y_TRUE, PROBS.argmax(axis=1), CLASSES)
    for name in CLASSES:
        assert name in report
    assert "macro avg" in report


def test_most_confused_pairs_sorted_by_count() -> None:
    cm = np.array(
        [
            [5, 0, 0],
            [3, 6, 1],  # com_tam -> banh_mi 3 times
            [1, 0, 9],
        ]
    )
    pairs = most_confused_pairs(cm, CLASSES, top=2)
    assert pairs[0] == {"true": "com_tam", "predicted": "banh_mi", "count": 3, "share": 0.3}
    assert len(pairs) == 2
    assert all(p["true"] != p["predicted"] for p in pairs)


def test_list_mistakes_most_confident_first(data_dir: Path) -> None:
    dataset = load_split(data_dir, "test", None, CLASSES)
    mistakes = list_mistakes(dataset, Y_TRUE, PROBS)

    assert [m["index"] for m in mistakes] == [3, 4]
    assert mistakes[0]["true"] == "com_tam"
    assert mistakes[0]["predicted"] == "banh_mi"
    assert mistakes[0]["confidence"] == 0.9


def test_pick_gradcam_samples_mixes_right_and_wrong() -> None:
    picked = pick_gradcam_samples(Y_TRUE, PROBS, n=4)
    y_pred = PROBS.argmax(axis=1)

    assert len(picked) == 4
    assert len(set(picked)) == 4
    wrong = [i for i in picked if y_pred[i] != Y_TRUE[i]]
    assert wrong == [3, 4]  # n // 2 mistakes, most confident first
    correct_classes = [Y_TRUE[i] for i in picked if i not in wrong]
    assert len(set(correct_classes)) == len(correct_classes)  # one per class


def test_load_split_rejects_different_classes(data_dir: Path) -> None:
    make_images(data_dir / "test" / "bun_bo_hue", 2, (90, 90, 90))  # not in the checkpoint
    with pytest.raises(ValueError, match="bun_bo_hue"):
        load_split(data_dir, "test", None, CLASSES)


def test_denormalize_undoes_the_transform() -> None:
    model = build_model(MODEL, num_classes=3, pretrained=False)
    transform, mean, std = build_eval_transform(model, img_size=32)
    image = Image.new("RGB", (32, 32), color=(255, 128, 0))

    restored = denormalize(transform(image), mean, std)
    assert restored.shape == (32, 32, 3)
    assert np.allclose(restored[0, 0], [1.0, 128 / 255, 0.0], atol=0.01)


def test_gradcam_target_layer_for_efficientnet() -> None:
    model = build_model(MODEL, num_classes=3, pretrained=False)
    assert gradcam_target_layer(model) is model.blocks[-1]
    with pytest.raises(ValueError):
        gradcam_target_layer(torch.nn.Linear(2, 2))


def test_predict_returns_probabilities(data_dir: Path, checkpoint: Path) -> None:
    model, ckpt = load_checkpoint(checkpoint)
    transform, _, _ = build_eval_transform(model, ckpt["img_size"])
    dataset = load_split(data_dir, "test", transform, CLASSES)
    loader = torch.utils.data.DataLoader(dataset, batch_size=4)

    y_true, probs = predict(model, loader, torch.device("cpu"))
    assert y_true.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert probs.shape == (9, 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_main_writes_all_outputs(data_dir: Path, checkpoint: Path, tmp_path: Path) -> None:
    out = tmp_path / "eval"
    argv = [
        "--checkpoint", str(checkpoint),
        "--data-dir", str(data_dir),
        "--num-workers", "0",
        "--gradcam", "4",
        "--output-dir", str(out),
    ]  # fmt: skip
    assert main(argv) == 0

    for name in ["metrics.json", "report.txt", "confusion_matrix.png", "gradcam.png"]:
        assert (out / name).is_file(), name
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["images"] == 9
    assert 0 <= metrics["accuracy"] <= 1

    with (out / "mistakes.csv").open(encoding="utf-8") as f:
        mistakes = list(csv.DictReader(f))
    assert len(mistakes) == round(9 * (1 - metrics["accuracy"]))
    assert (out / "mistakes.png").is_file() == bool(mistakes)


def test_main_missing_checkpoint_fails_cleanly(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    assert main(["--checkpoint", str(tmp_path / "nope.pt"), "--data-dir", str(data_dir)]) == 1
    assert "not found" in capsys.readouterr().err


def test_main_missing_split_fails_cleanly(
    checkpoint: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    argv = ["--checkpoint", str(checkpoint), "--data-dir", str(tmp_path / "missing")]
    assert main(argv) == 1
    assert "prepare_data" in capsys.readouterr().err
