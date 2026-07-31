"""Download a model or dataset snapshot from Hugging Face Hub."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from vyvotts.checkpoint import MAIN_MODEL_HF_ID, MAIN_MODEL_REVISION
from vyvotts.hub import (
    DEFAULT_IGNORE_PATTERNS,
    MAIN_MODEL_INFERENCE_FILES,
    download_snapshot,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the ``vyvo-download`` command-line parser."""
    parser = argparse.ArgumentParser(
        description="Download a Hugging Face repository snapshot.",
        epilog=(
            "Authentication uses HF_TOKEN when set, otherwise the token cached by `hf auth login`."
        ),
    )
    parser.add_argument(
        "--repo-id",
        default=MAIN_MODEL_HF_ID,
        help=f"Repository ID to download (default: {MAIN_MODEL_HF_ID}).",
    )
    parser.add_argument(
        "--repo-type",
        choices=("model", "dataset", "space"),
        default="model",
        help="Hugging Face repository type (default: model).",
    )
    parser.add_argument(
        "--revision",
        help=(
            "Branch, tag, or commit to download. The default main model is pinned to "
            f"{MAIN_MODEL_REVISION}."
        ),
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
            f"Defaults to {', '.join(DEFAULT_IGNORE_PATTERNS)}."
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
    parser.add_argument(
        "--full-snapshot",
        action="store_true",
        help=(
            "Download every repository artifact. By default the main model "
            "downloads only its config, base weights, and EMA overlay."
        ),
    )
    return parser


def run(args: argparse.Namespace) -> Path:
    """Execute a parsed download request."""
    allow_patterns = args.allow_patterns
    if (
        allow_patterns is None
        and args.repo_id == MAIN_MODEL_HF_ID
        and args.repo_type == "model"
        and not getattr(args, "full_snapshot", False)
    ):
        allow_patterns = MAIN_MODEL_INFERENCE_FILES
    return download_snapshot(
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        revision=args.revision,
        local_dir=args.local_dir,
        ignore_patterns=args.ignore_patterns,
        allow_patterns=allow_patterns,
        max_workers=args.max_workers,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Run the downloader command."""
    snapshot_path = run(build_parser().parse_args(argv))
    print(f"Snapshot downloaded to: {snapshot_path}")


if __name__ == "__main__":
    main()
