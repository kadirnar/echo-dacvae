"""Hugging Face Hub download helpers."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import get_token, snapshot_download

from vyvotts.checkpoint import (
    MAIN_MODEL_BASE_FILENAME,
    MAIN_MODEL_EMA_FILENAME,
    MAIN_MODEL_HF_ID,
    MAIN_MODEL_REVISION,
)

DEFAULT_IGNORE_PATTERNS = ("*.md", ".gitattributes")
MAIN_MODEL_INFERENCE_FILES = (
    "echodit_finetuned/final/flow_model/config.yaml",
    MAIN_MODEL_BASE_FILENAME,
    MAIN_MODEL_EMA_FILENAME,
)


def resolve_revision(repo_id: str, revision: str | None) -> str | None:
    """Pin the published main model while leaving other repositories configurable."""
    if revision is None and repo_id == MAIN_MODEL_HF_ID:
        return MAIN_MODEL_REVISION
    return revision


def download_snapshot(
    *,
    repo_id: str,
    repo_type: str,
    local_dir: str | os.PathLike[str],
    revision: str | None = None,
    ignore_patterns: Sequence[str] | None = None,
    allow_patterns: Sequence[str] | None = None,
    max_workers: int = 8,
) -> Path:
    """Download a repository snapshot using ``HF_TOKEN`` or the cached login."""
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")

    token = os.environ.get("HF_TOKEN") or get_token()
    snapshot_path = snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=resolve_revision(repo_id, revision),
        local_dir=os.fspath(local_dir),
        ignore_patterns=list(
            DEFAULT_IGNORE_PATTERNS if ignore_patterns is None else ignore_patterns
        ),
        allow_patterns=list(allow_patterns) if allow_patterns is not None else None,
        max_workers=max_workers,
        token=token,
    )
    return Path(snapshot_path)


__all__ = [
    "DEFAULT_IGNORE_PATTERNS",
    "MAIN_MODEL_INFERENCE_FILES",
    "download_snapshot",
    "resolve_revision",
]
