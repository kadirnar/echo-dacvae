"""Download a model or dataset snapshot from Hugging Face Hub."""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import get_token, snapshot_download

DEFAULT_REPO_ID = "Vyvo/echo-ft"
DEFAULT_IGNORE_PATTERNS = ["*.md", ".gitattributes"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download a Hugging Face repository snapshot.",
        epilog=(
            "Authentication uses HF_TOKEN when set, otherwise the token cached by `hf auth login`."
        ),
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help=f"Repository ID to download (default: {DEFAULT_REPO_ID}).",
    )
    parser.add_argument(
        "--repo-type",
        choices=("model", "dataset", "space"),
        default="model",
        help="Hugging Face repository type (default: model).",
    )
    parser.add_argument(
        "--revision",
        help="Branch, tag, or commit to download (default: repository default).",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Destination directory (default: checkpoints).",
    )
    parser.add_argument(
        "--ignore-pattern",
        action="append",
        dest="ignore_patterns",
        metavar="GLOB",
        help=(
            "Glob to exclude. Repeat for multiple patterns. "
            "Defaults to '*.md' and '.gitattributes'."
        ),
    )
    parser.add_argument(
        "--include-pattern",
        action="append",
        dest="allow_patterns",
        metavar="GLOB",
        help="Glob to include. Repeat for multiple patterns.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Maximum parallel download workers (default: 8).",
    )
    return parser


def download_snapshot(
    *,
    repo_id: str,
    repo_type: str,
    local_dir: Path,
    revision: str | None = None,
    ignore_patterns: Sequence[str] | None = None,
    allow_patterns: Sequence[str] | None = None,
    max_workers: int = 8,
) -> Path:
    """Download a snapshot using HF_TOKEN or the cached Hugging Face login."""
    token = os.environ.get("HF_TOKEN") or get_token()
    snapshot_path = snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=revision,
        local_dir=str(local_dir),
        ignore_patterns=list(ignore_patterns or DEFAULT_IGNORE_PATTERNS),
        allow_patterns=list(allow_patterns) if allow_patterns else None,
        max_workers=max_workers,
        token=token,
    )
    return Path(snapshot_path)


def main() -> None:
    args = build_parser().parse_args()
    snapshot_path = download_snapshot(
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        revision=args.revision,
        local_dir=args.local_dir,
        ignore_patterns=args.ignore_patterns,
        allow_patterns=args.allow_patterns,
        max_workers=args.max_workers,
    )
    print(f"Snapshot downloaded to: {snapshot_path}")


if __name__ == "__main__":
    main()
