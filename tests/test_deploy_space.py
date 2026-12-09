"""Tests for scripts/deploy_space.py, with a fake Hugging Face API (no network)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from huggingface_hub import CommitOperationAdd, CommitOperationDelete

from scripts import deploy_space


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A minimal copy of the repo layout, with files that must NOT be uploaded too."""
    for name in ["README.md", "app.py", "requirements.txt", ".env", "api.py"]:
        (tmp_path / name).write_text("x")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "predict.py").write_text("x")
    (tmp_path / "src" / "train.py").write_text("x")
    (tmp_path / "examples").mkdir()
    (tmp_path / "examples" / "pho.jpg").write_bytes(b"jpg")
    (tmp_path / "examples" / "notes.txt").write_text("x")
    (tmp_path / "data" / "train").mkdir(parents=True)
    return tmp_path


class FakeHfApi:
    """Records calls instead of talking to huggingface.co."""

    def __init__(self, space_files: list[str] | None = None) -> None:
        self.space_files = space_files or []
        self.created: list[str] = []
        self.commits: list[dict[str, Any]] = []

    def create_repo(self, repo_id: str, **kwargs: Any) -> None:
        self.created.append(repo_id)

    def list_repo_files(self, repo_id: str, **kwargs: Any) -> list[str]:
        return self.space_files

    def create_commit(self, repo_id: str, operations: list, **kwargs: Any) -> None:
        self.commits.append({"repo_id": repo_id, "operations": operations, **kwargs})


def test_files_to_deploy_uses_allow_list(project: Path) -> None:
    assert deploy_space.files_to_deploy(project) == [
        "README.md",
        "app.py",
        "examples/pho.jpg",
        "requirements.txt",
        "src/predict.py",
        "src/train.py",
    ]


def test_files_to_deploy_requires_top_level_files(project: Path) -> None:
    (project / "app.py").unlink()
    with pytest.raises(FileNotFoundError, match="app.py"):
        deploy_space.files_to_deploy(project)


def test_stale_files_only_in_code_and_examples() -> None:
    space = ["README.md", "src/old.py", "src/predict.py", "examples/old.jpg", "notes.md"]
    local = ["README.md", "src/predict.py"]
    assert deploy_space.stale_files(space, local) == ["examples/old.jpg", "src/old.py"]


def test_deploy_uploads_code_and_checkpoint(project: Path) -> None:
    checkpoint = project / "best.pt"
    checkpoint.write_bytes(b"weights")
    api = FakeHfApi(space_files=["src/old.py", ".gitattributes"])

    url = deploy_space.deploy("hieu/food", api, checkpoint, root=project, message="Deploy v1")

    assert url == "https://huggingface.co/spaces/hieu/food"
    assert api.created == ["hieu/food"]
    (commit,) = api.commits
    added = [op.path_in_repo for op in commit["operations"] if isinstance(op, CommitOperationAdd)]
    deleted = [
        op.path_in_repo for op in commit["operations"] if isinstance(op, CommitOperationDelete)
    ]
    assert "runs/efficientnet_b0-finetune/best.pt" in added
    assert "app.py" in added and ".env" not in added and "api.py" not in added
    assert deleted == ["src/old.py"]
    assert commit["commit_message"] == "Deploy v1"


def test_main_needs_checkpoint(tmp_path: Path) -> None:
    assert deploy_space.main(["--dry-run", "--checkpoint", str(tmp_path / "missing.pt")]) == 1


def test_main_dry_run_lists_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"weights")
    assert deploy_space.main(["--dry-run", "--checkpoint", str(checkpoint)]) == 0
    out = capsys.readouterr().out
    assert "app.py" in out and "runs/efficientnet_b0-finetune/best.pt" in out
