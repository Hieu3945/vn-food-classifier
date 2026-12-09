"""Tests for scripts/results_table.py, with hand-written run folders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import results_table


def write_run(runs: Path, name: str, summary: dict, metrics: dict | None) -> None:
    run = runs / name
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps(summary))
    if metrics is not None:
        (run / "eval-test").mkdir()
        (run / "eval-test" / "metrics.json").write_text(json.dumps(metrics))


SUMMARY = {
    "model": "efficientnet_b0",
    "mode": "finetune",
    "epochs": 10,
    "best_val_acc": 0.9123,
    "train_time_min": 41.6,
    "trainable_params": 4045338,
}
METRICS = {"accuracy": 0.9051, "top3_accuracy": 0.9812, "macro_f1": 0.9034}


def test_format_row() -> None:
    row = results_table.format_row(SUMMARY, METRICS)
    assert row == (
        "| `efficientnet_b0`, full fine-tune + augmentation | 4,045,338 | 10 | 91.2% "
        "| 90.5% | 98.1% | 0.903 | 42 min |"
    )
    baseline = results_table.format_row({**SUMMARY, "mode": "baseline"}, METRICS)
    assert "baseline (frozen backbone)" in baseline


def test_collect_rows_skips_unevaluated_runs(tmp_path: Path) -> None:
    write_run(tmp_path, "efficientnet_b0-finetune", SUMMARY, METRICS)
    write_run(tmp_path, "efficientnet_b0-baseline", {**SUMMARY, "mode": "baseline"}, METRICS)
    write_run(tmp_path, "convnext_tiny-finetune", SUMMARY, None)  # trained, not evaluated
    rows = results_table.collect_rows(tmp_path)
    assert len(rows) == 2
    assert "baseline" in rows[0]  # sorted by folder name


def test_results_table_main(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert results_table.main(["--runs-dir", str(tmp_path / "missing")]) == 1
    assert results_table.main(["--runs-dir", str(tmp_path)]) == 1  # no evaluated run
    capsys.readouterr()  # forget the error messages above
    write_run(tmp_path, "efficientnet_b0-finetune", SUMMARY, METRICS)
    assert results_table.main(["--runs-dir", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].startswith("| Experiment")
    assert len(lines) == 3
