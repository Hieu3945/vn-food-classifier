"""Tests for scripts/prepare_data.py. They build tiny fake datasets in a temp folder."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import pytest
from PIL import Image

from scripts.prepare_data import (
    SPLITS,
    build_plan,
    check_plan,
    count_table,
    detect_splits,
    find_dataset_root,
    format_table,
    main,
    split_files,
    write_dataset,
)


def make_images(folder: Path, n: int, prefix: str = "img") -> None:
    """Create ``n`` tiny JPEG files in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        Image.new("RGB", (8, 8), color=(i * 10 % 256, 100, 150)).save(folder / f"{prefix}{i}.jpg")


@pytest.fixture
def flat_dataset(tmp_path: Path) -> Path:
    """Layout 2: one folder per class, not split yet."""
    src = tmp_path / "raw"
    make_images(src / "Pho", 20)
    make_images(src / "Banh mi", 10)
    make_images(src / "Com tam", 7)
    return src


@pytest.fixture
def presplit_dataset(tmp_path: Path) -> Path:
    """Layout 1, like the Kaggle zip: a wrapper folder, then Train/Validate/Test."""
    src = tmp_path / "download"
    root = src / "Images"
    for split, n in [("Train", 8), ("Validate", 2), ("Test", 3)]:
        make_images(root / split / "Pho", n, prefix=f"{split}_")
        make_images(root / split / "Banh mi", n, prefix=f"{split}_")
    return src


def test_split_files_respects_ratios_and_keeps_every_file() -> None:
    files = [Path(f"{i}.jpg") for i in range(100)]
    parts = split_files(files, val_ratio=0.15, test_ratio=0.15, rng=random.Random(0))

    assert [len(parts[s]) for s in SPLITS] == [70, 15, 15]
    all_files = parts["train"] + parts["val"] + parts["test"]
    assert sorted(all_files) == sorted(files)  # nothing lost, nothing duplicated


def test_split_files_gives_small_classes_at_least_one_val_and_test() -> None:
    parts = split_files([Path(f"{i}.jpg") for i in range(4)], 0.1, 0.1, random.Random(0))

    assert len(parts["val"]) == 1
    assert len(parts["test"]) == 1
    assert len(parts["train"]) == 2


def test_split_files_with_zero_ratio_leaves_split_empty() -> None:
    parts = split_files([Path(f"{i}.jpg") for i in range(10)], 0.2, 0.0, random.Random(0))

    assert parts["test"] == []
    assert len(parts["val"]) == 2


def test_flat_dataset_is_split_per_class(flat_dataset: Path) -> None:
    plan = build_plan(flat_dataset, val_ratio=0.2, test_ratio=0.2, seed=1)

    for split in SPLITS:
        assert set(plan[split]) == {"Pho", "Banh mi", "Com tam"}
    assert len(plan["train"]["Pho"]) == 12
    assert len(plan["val"]["Pho"]) == 4
    assert len(plan["test"]["Pho"]) == 4


def test_same_seed_gives_same_split(flat_dataset: Path) -> None:
    first = build_plan(flat_dataset, seed=7)
    second = build_plan(flat_dataset, seed=7)
    other = build_plan(flat_dataset, seed=8)

    assert first == second
    assert first != other


def test_find_dataset_root_skips_wrapper_folders(presplit_dataset: Path) -> None:
    assert find_dataset_root(presplit_dataset) == presplit_dataset / "Images"


def test_detect_splits_matches_names_case_insensitively(presplit_dataset: Path) -> None:
    splits = detect_splits(presplit_dataset / "Images")

    assert splits["train"].name == "Train"
    assert splits["val"].name == "Validate"
    assert splits["test"].name == "Test"


def test_detect_splits_returns_empty_for_class_folders(flat_dataset: Path) -> None:
    assert detect_splits(flat_dataset) == {}


def test_presplit_dataset_keeps_the_given_splits(presplit_dataset: Path) -> None:
    plan = build_plan(presplit_dataset)

    assert len(plan["train"]["Pho"]) == 8
    assert len(plan["val"]["Pho"]) == 2
    assert len(plan["test"]["Pho"]) == 3
    assert all(f.name.startswith("Validate_") for f in plan["val"]["Pho"])


def test_missing_val_split_is_carved_out_of_train(tmp_path: Path) -> None:
    src = tmp_path / "raw"
    make_images(src / "train" / "Pho", 20)
    make_images(src / "test" / "Pho", 5)

    plan = build_plan(src, val_ratio=0.25)

    assert len(plan["val"]["Pho"]) == 5
    assert len(plan["train"]["Pho"]) == 15
    assert len(plan["test"]["Pho"]) == 5  # the given test split is not touched


def test_max_per_class_limits_every_split(presplit_dataset: Path) -> None:
    plan = build_plan(presplit_dataset, max_per_class=2)

    for split in SPLITS:
        assert all(len(files) <= 2 for files in plan[split].values())


def test_check_images_skips_broken_files_and_non_images(flat_dataset: Path) -> None:
    (flat_dataset / "Pho" / "broken.jpg").write_bytes(b"not really a jpeg")
    (flat_dataset / "Pho" / "notes.txt").write_text("ignore me")

    plan = build_plan(flat_dataset, check_images=True)

    all_pho = [f.name for split in SPLITS for f in plan[split]["Pho"]]
    assert "broken.jpg" not in all_pho
    assert "notes.txt" not in all_pho
    assert len(all_pho) == 20


def test_build_plan_errors_on_missing_or_empty_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_plan(tmp_path / "nope")
    (tmp_path / "empty" / "Pho").mkdir(parents=True)
    with pytest.raises(ValueError):
        build_plan(tmp_path / "empty")


def test_write_dataset_creates_imagefolder_layout(flat_dataset: Path, tmp_path: Path) -> None:
    plan = build_plan(flat_dataset)
    dst = tmp_path / "data"

    write_dataset(plan, dst)

    for split in SPLITS:
        for name, files in plan[split].items():
            written = sorted(p.name for p in (dst / split / name).iterdir())
            assert written == sorted(f.name for f in files)


def test_write_dataset_refuses_to_overwrite_by_default(flat_dataset: Path, tmp_path: Path) -> None:
    plan = build_plan(flat_dataset)
    dst = tmp_path / "data"
    write_dataset(plan, dst)
    keep_me = dst / "my_notes.txt"
    keep_me.write_text("do not delete")

    with pytest.raises(FileExistsError):
        write_dataset(plan, dst)

    write_dataset(plan, dst, overwrite=True)
    assert keep_me.exists()  # only train/val/test are replaced


def test_count_table_and_warnings(flat_dataset: Path) -> None:
    plan = build_plan(flat_dataset, val_ratio=0.2, test_ratio=0.2)
    rows = count_table(plan)

    assert [r["class"] for r in rows] == ["Banh mi", "Com tam", "Pho"]  # ImageFolder order
    pho = rows[2]
    assert pho["total"] == 20
    assert pho["train"] + pho["val"] + pho["test"] == 20
    assert "TOTAL" in format_table(rows)
    assert check_plan(plan) == []  # 12 vs 5 train images is not "imbalanced" (< 3x)


def test_check_plan_warns_about_imbalance_and_missing_classes() -> None:
    plan = {
        "train": {"a": [Path("x")] * 30, "b": [Path("y")] * 5},
        "val": {"a": [Path("x")]},
        "test": {"a": [Path("x")], "b": [Path("y")]},
    }

    warnings = check_plan(plan)

    assert any("val has no images for: b" in w for w in warnings)
    assert any("imbalanced" in w for w in warnings)


def test_main_writes_data_and_counts_csv(
    flat_dataset: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dst = tmp_path / "data"

    code = main(["--src", str(flat_dataset), "--dst", str(dst), "--seed", "3"])

    assert code == 0
    assert (dst / "train" / "Pho").is_dir()
    with (dst / "class_counts.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {r["class"] for r in rows} == {"Pho", "Banh mi", "Com tam"}
    assert "3 classes written" in capsys.readouterr().out


def test_main_returns_error_code_instead_of_crashing(tmp_path: Path) -> None:
    assert main(["--src", str(tmp_path / "missing")]) == 1


def test_main_rejects_bad_ratios(flat_dataset: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--src", str(flat_dataset), "--val", "0.6", "--test", "0.5"])
