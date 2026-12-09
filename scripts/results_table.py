"""Print the README "Results" table from your real training and evaluation runs.

Reads, for every folder in ``runs/``:

    summary.json            written by src/train.py   (mode, epochs, val accuracy, train time)
    eval-test/metrics.json  written by src/evaluate.py (test accuracy, top-3, macro F1)

and prints one Markdown row per run that has both files, ready to paste into README.md.

Usage:
    python -m scripts.results_table
    python -m scripts.results_table --runs-dir runs --split test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

HEADER = (
    "| Experiment | Trainable params | Epochs | Val acc | Test acc | Top-3 acc | Macro F1 "
    "| Train time |\n"
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
)


def describe(summary: dict[str, Any]) -> str:
    """Human name of a run, e.g. "efficientnet_b0, baseline (frozen backbone)"."""
    if summary.get("mode") == "baseline":
        mode = "baseline (frozen backbone)"
    else:
        mode = "full fine-tune + augmentation"
    return f"`{summary.get('model', '?')}`, {mode}"


def format_row(summary: dict[str, Any], metrics: dict[str, Any]) -> str:
    """One Markdown table row from a run's summary.json and metrics.json."""
    cells = [
        describe(summary),
        f"{summary.get('trainable_params', 0):,}",
        str(summary.get("epochs", "?")),
        f"{summary.get('best_val_acc', 0):.1%}",
        f"{metrics['accuracy']:.1%}",
        f"{metrics['top3_accuracy']:.1%}",
        f"{metrics['macro_f1']:.3f}",
        f"{summary.get('train_time_min', 0):.0f} min",
    ]
    return "| " + " | ".join(cells) + " |"


def collect_rows(runs_dir: Path, split: str = "test") -> list[str]:
    """Rows for every run folder that has been trained *and* evaluated, sorted by name."""
    rows = []
    for run in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        summary_file = run / "summary.json"
        metrics_file = run / f"eval-{split}" / "metrics.json"
        if summary_file.is_file() and metrics_file.is_file():
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            rows.append(format_row(summary, metrics))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the README Results table")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--split", default="test", help="which eval-<split> folder to read")
    args = parser.parse_args(argv)

    if not args.runs_dir.is_dir():
        print(f"No {args.runs_dir}/ folder: train and evaluate first (see README).")
        return 1
    rows = collect_rows(args.runs_dir, args.split)
    if not rows:
        print(f"No run in {args.runs_dir}/ has both summary.json and eval-{args.split}/.")
        return 1
    print(HEADER)
    print("\n".join(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
