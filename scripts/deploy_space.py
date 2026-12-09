"""Deploy the Gradio demo to a Hugging Face Space (free hosting for Gradio apps).

Only the files the demo needs are uploaded (an allow-list): `README.md`, `app.py`,
`requirements.txt`, the code in `src/`, the photos in `examples/` (if any) and the trained
checkpoint. The dataset, the other runs, the notebooks and the tests stay on your computer.

The checkpoint is uploaded to the Space as `runs/efficientnet_b0-finetune/best.pt`, the path
app.py loads by default, so the Space needs no extra settings. Model weights are never
committed to GitHub (they are git-ignored); the Space stores them with Git LFS.

The Space settings (Gradio SDK, Python version, title...) come from the YAML header at the
top of README.md, which is uploaded with the code.

Before the first deploy:
1. Create a Hugging Face account and a token with "Write" access
   (https://huggingface.co/settings/tokens).
2. Log in with `hf auth login`, or set the HF_TOKEN environment variable.

Usage:
    python -m scripts.deploy_space --dry-run                              # list files only
    python -m scripts.deploy_space --space <hf-username>/vn-food-classifier
    python -m scripts.deploy_space --space <user>/vn-food-classifier --checkpoint runs/x/best.pt
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, get_token

from src.predict import DEFAULT_CHECKPOINT

ROOT = Path(__file__).resolve().parent.parent

TOP_LEVEL_FILES = ["README.md", "app.py", "requirements.txt"]
CODE_FOLDER = "src"
EXAMPLES_FOLDER = "examples"
EXAMPLE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
SPACE_CHECKPOINT = DEFAULT_CHECKPOINT.as_posix()  # where app.py looks on the Space


def files_to_deploy(root: Path = ROOT) -> list[str]:
    """Paths (relative, with "/") of the code and example files to upload, sorted.

    Raises FileNotFoundError if one of the required top-level files is missing.
    """
    missing = [name for name in TOP_LEVEL_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing file(s) needed by the Space: {', '.join(missing)}")
    files = list(TOP_LEVEL_FILES)
    files += [p.relative_to(root).as_posix() for p in (root / CODE_FOLDER).glob("*.py")]
    examples = root / EXAMPLES_FOLDER
    if examples.is_dir():
        files += [
            p.relative_to(root).as_posix()
            for p in examples.iterdir()
            if p.suffix.lower() in EXAMPLE_SUFFIXES
        ]
    return sorted(files)


def stale_files(space_files: list[str], local_files: list[str]) -> list[str]:
    """Code and example files that are on the Space but no longer in the repo.

    Only files inside `src/` and `examples/` are removed, so files added by hand stay.
    """
    folders = (f"{CODE_FOLDER}/", f"{EXAMPLES_FOLDER}/")
    return sorted(p for p in space_files if p.startswith(folders) and p not in local_files)


def deploy(
    space: str,
    api: HfApi,
    checkpoint: Path,
    root: Path = ROOT,
    message: str = "Deploy app",
) -> str:
    """Create the Space if needed, upload code + checkpoint in one commit, return its URL."""
    files = files_to_deploy(root)
    api.create_repo(space, repo_type="space", space_sdk="gradio", exist_ok=True)

    operations: list[CommitOperationAdd | CommitOperationDelete] = [
        CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(root / path)) for path in files
    ]
    operations.append(
        CommitOperationAdd(path_in_repo=SPACE_CHECKPOINT, path_or_fileobj=str(checkpoint))
    )
    space_files = api.list_repo_files(space, repo_type="space")
    for path in stale_files(space_files, files):
        operations.append(CommitOperationDelete(path_in_repo=path))

    api.create_commit(space, operations, commit_message=message, repo_type="space")
    return f"https://huggingface.co/spaces/{space}"


def main(argv: list[str] | None = None) -> int:
    """Command line entry point: python -m scripts.deploy_space --space <user>/<name>."""
    parser = argparse.ArgumentParser(description="Deploy the demo to a Hugging Face Space.")
    parser.add_argument(
        "--space",
        default=os.getenv("HF_SPACE"),
        help="Space id like <hf-username>/vn-food-classifier (default: HF_SPACE env)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help=f"trained model to upload (default: {SPACE_CHECKPOINT})",
    )
    parser.add_argument("--message", default="Deploy app", help="commit message on the Space")
    parser.add_argument(
        "--dry-run", action="store_true", help="only list the files that would be uploaded"
    )
    args = parser.parse_args(argv)

    if not args.checkpoint.is_file():
        print(f"Checkpoint {args.checkpoint} not found. Train first, or pass --checkpoint.")
        return 1
    if args.dry_run:
        print("Files that would be uploaded:")
        for path in files_to_deploy():
            print(f"  {path}")
        print(f"  {SPACE_CHECKPOINT}  (from {args.checkpoint})")
        return 0

    if not args.space or args.space.count("/") != 1:
        parser.error("give the Space id as --space <hf-username>/<space-name> (or HF_SPACE)")
    if not get_token():
        print("Not logged in to Hugging Face: run `hf auth login`, or set HF_TOKEN.")
        return 1

    url = deploy(args.space, HfApi(), args.checkpoint, message=args.message)
    print(f"Uploaded. The Space is building now (a few minutes the first time): {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
