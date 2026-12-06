"""Turn the downloaded dataset into train/val/test folders that PyTorch's ImageFolder can read.

Output layout (one sub-folder per class, the folder name is the label):

    data/
    ├── train/<class>/*.jpg
    ├── val/<class>/*.jpg
    ├── test/<class>/*.jpg
    └── class_counts.csv

Two input layouts are supported:

1. Already split (like 30VNFoods on Kaggle): ``<src>/Train/<class>``, ``<src>/Validate/<class>``,
   ``<src>/Test/<class>``. Folder names are matched case-insensitively ("valid", "val",
   "validation"... all work). A missing val or test split is carved out of train.
2. Not split: ``<src>/<class>/*.jpg``. Every class is split on its own (stratified), so each
   split keeps the same class balance.

Usage:
    python -m scripts.prepare_data --src downloads/vietnamese-foods --dst data
    python -m scripts.prepare_data --src downloads/vietnamese-foods --dst data_small \
        --max-per-class 20      # tiny copy for a quick CPU test run
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Folder names people use for each split, lower-case.
SPLIT_ALIASES = {
    "train": {"train", "training"},
    "val": {"val", "valid", "validate", "validation", "dev"},
    "test": {"test", "testing"},
}

# plan[split][class_name] = list of image files that go into that split
Plan = dict[str, dict[str, list[Path]]]


def list_images(folder: Path) -> list[Path]:
    """Return the image files directly inside ``folder``, sorted so results are repeatable."""
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def list_subfolders(folder: Path) -> list[Path]:
    """Return the visible sub-folders of ``folder``, sorted by name."""
    return sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith("."))


def is_valid_image(path: Path) -> bool:
    """True if Pillow can open the file as an image (catches broken or truncated downloads)."""
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def find_dataset_root(src: Path) -> Path:
    """Skip wrapper folders: the Kaggle zip often unpacks to ``<name>/Images/Train/...``.

    While a folder holds exactly one sub-folder and no images, go one level deeper.
    """
    root = src
    while True:
        subfolders = list_subfolders(root)
        if len(subfolders) == 1 and not list_images(root):
            root = subfolders[0]
        else:
            return root


def detect_splits(root: Path) -> dict[str, Path]:
    """Map "train"/"val"/"test" to the matching sub-folders of ``root``.

    Returns an empty dict when there is no train folder, meaning the sub-folders are classes.
    """
    found: dict[str, Path] = {}
    for folder in list_subfolders(root):
        for split, aliases in SPLIT_ALIASES.items():
            if folder.name.lower() in aliases and split not in found:
                found[split] = folder
    return found if "train" in found else {}


def split_files(
    files: list[Path], val_ratio: float, test_ratio: float, rng: random.Random
) -> dict[str, list[Path]]:
    """Shuffle one class's files and cut them into train/val/test.

    Rounding never leaves val or test empty when the class has at least 3 images and the
    ratio is above zero, so every class appears in every split.
    """
    files = list(files)
    rng.shuffle(files)
    n = len(files)
    n_val = round(n * val_ratio)
    n_test = round(n * test_ratio)
    if n >= 3:
        n_val = max(n_val, 1) if val_ratio > 0 else 0
        n_test = max(n_test, 1) if test_ratio > 0 else 0
    n_val = min(n_val, n)
    n_test = min(n_test, n - n_val)
    return {
        "test": sorted(files[:n_test]),
        "val": sorted(files[n_test : n_test + n_val]),
        "train": sorted(files[n_test + n_val :]),
    }


def build_plan(
    src: Path,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    max_per_class: int | None = None,
    check_images: bool = False,
) -> Plan:
    """Decide which file goes into which split, without copying anything yet."""
    if not src.is_dir():
        raise FileNotFoundError(f"Source folder not found: {src}")

    root = find_dataset_root(src)
    rng = random.Random(seed)
    plan: Plan = {split: {} for split in SPLITS}

    def images_of(class_dir: Path) -> list[Path]:
        files = list_images(class_dir)
        if check_images:
            broken = [f for f in files if not is_valid_image(f)]
            for f in broken:
                print(f"Skipping unreadable image: {f}", file=sys.stderr)
            files = [f for f in files if f not in broken]
        if max_per_class is not None:
            # Sample at random (not the first N) so the small copy is still representative.
            files = sorted(rng.sample(files, min(max_per_class, len(files))))
        return files

    split_dirs = detect_splits(root)
    if split_dirs:
        # Layout 1: already split. Keep the given splits, carve missing ones out of train.
        for split, split_dir in split_dirs.items():
            for class_dir in list_subfolders(split_dir):
                plan[split][class_dir.name] = images_of(class_dir)
        carve_val = 0.0 if "val" in split_dirs else val_ratio
        carve_test = 0.0 if "test" in split_dirs else test_ratio
        if carve_val or carve_test:
            for class_name, files in list(plan["train"].items()):
                parts = split_files(files, carve_val, carve_test, rng)
                plan["train"][class_name] = parts["train"]
                if carve_val:
                    plan["val"][class_name] = parts["val"]
                if carve_test:
                    plan["test"][class_name] = parts["test"]
    else:
        # Layout 2: one folder per class, split each class on its own.
        for class_dir in list_subfolders(root):
            parts = split_files(images_of(class_dir), val_ratio, test_ratio, rng)
            for split in SPLITS:
                plan[split][class_dir.name] = parts[split]

    # Drop empty entries (e.g. a class folder with no images).
    for split in SPLITS:
        plan[split] = {c: files for c, files in plan[split].items() if files}

    if not plan["train"]:
        raise ValueError(f"No images found under {root}")
    return plan


def class_names(plan: Plan) -> list[str]:
    """All class names in the plan, sorted (the same order ImageFolder uses for labels)."""
    return sorted({c for split in SPLITS for c in plan[split]})


def count_table(plan: Plan) -> list[dict[str, int | str]]:
    """One row per class with the number of images in each split and the total."""
    rows: list[dict[str, int | str]] = []
    for name in class_names(plan):
        counts = {split: len(plan[split].get(name, [])) for split in SPLITS}
        rows.append({"class": name, **counts, "total": sum(counts.values())})
    return rows


def check_plan(plan: Plan) -> list[str]:
    """Return human-readable warnings: classes missing from a split, strong imbalance."""
    warnings = []
    names = class_names(plan)
    for split in SPLITS:
        missing = [c for c in names if c not in plan[split]]
        if missing:
            warnings.append(f"{split} has no images for: {', '.join(missing)}")
    train_counts = [len(files) for files in plan["train"].values()]
    if train_counts and min(train_counts) * 3 < max(train_counts):
        warnings.append(
            f"Classes are imbalanced in train (smallest {min(train_counts)}, "
            f"largest {max(train_counts)} images): look at per-class recall, not only accuracy"
        )
    return warnings


def write_dataset(plan: Plan, dst: Path, overwrite: bool = False) -> None:
    """Copy the planned files into ``dst/<split>/<class>/``.

    Refuses to touch existing split folders unless ``overwrite`` is True, and then deletes
    only ``dst/train``, ``dst/val`` and ``dst/test``, nothing else in ``dst``.
    """
    existing = [dst / split for split in SPLITS if (dst / split).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"{existing[0]} already exists. Use --overwrite to replace the prepared data."
        )
    for folder in existing:
        shutil.rmtree(folder)

    for split in SPLITS:
        for name, files in plan[split].items():
            out_dir = dst / split / name
            out_dir.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, out_dir / f.name)


def save_counts_csv(rows: list[dict[str, int | str]], path: Path) -> None:
    """Save the class count table, handy for the README and for checking imbalance later."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", *SPLITS, "total"])
        writer.writeheader()
        writer.writerows(rows)


def format_table(rows: list[dict[str, int | str]]) -> str:
    """Pretty text table of the class counts, with a TOTAL line at the bottom."""
    width = max([len("class"), len("TOTAL"), *(len(str(r["class"])) for r in rows)])
    header = f"{'class':<{width}}  {'train':>6}  {'val':>6}  {'test':>6}  {'total':>6}"
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r['class']:<{width}}  {r['train']:>6}  {r['val']:>6}  {r['test']:>6}  "
            f"{r['total']:>6}"
        )
    totals = {key: sum(int(r[key]) for r in rows) for key in (*SPLITS, "total")}
    lines.append("-" * len(header))
    lines.append(
        f"{'TOTAL':<{width}}  {totals['train']:>6}  {totals['val']:>6}  {totals['test']:>6}  "
        f"{totals['total']:>6}"
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--src", type=Path, required=True, help="unzipped dataset folder")
    parser.add_argument("--dst", type=Path, default=Path("data"), help="output folder")
    parser.add_argument("--val", type=float, default=0.15, help="val share if not given")
    parser.add_argument("--test", type=float, default=0.15, help="test share if not given")
    parser.add_argument("--seed", type=int, default=42, help="random seed for the split")
    parser.add_argument(
        "--max-per-class", type=int, default=None, help="keep at most N images per class/split"
    )
    parser.add_argument(
        "--check-images", action="store_true", help="open every image and skip broken ones"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace existing train/val/test folders"
    )
    args = parser.parse_args(argv)
    if args.val < 0 or args.test < 0 or args.val + args.test >= 1:
        parser.error("--val and --test must be >= 0 and add up to less than 1")
    if args.max_per_class is not None and args.max_per_class < 1:
        parser.error("--max-per-class must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        plan = build_plan(
            args.src,
            val_ratio=args.val,
            test_ratio=args.test,
            seed=args.seed,
            max_per_class=args.max_per_class,
            check_images=args.check_images,
        )
        write_dataset(plan, args.dst, overwrite=args.overwrite)
    except (FileNotFoundError, FileExistsError, ValueError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    rows = count_table(plan)
    save_counts_csv(rows, args.dst / "class_counts.csv")
    print(format_table(rows))
    print(f"\n{len(rows)} classes written to {args.dst} (counts in class_counts.csv)")
    for warning in check_plan(plan):
        print(f"Warning: {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
