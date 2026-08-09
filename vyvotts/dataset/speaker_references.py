"""Safe same-speaker reference selection for voice-cloning datasets."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vyvotts.languages import normalize_language


def build_speaker_index(dataset, speaker_id_column: str) -> dict[Any, list[int]]:
    """Index dataset rows by speaker without selecting target utterances as references."""
    column_names = set(getattr(dataset, "column_names", ()))
    if column_names and speaker_id_column not in column_names:
        raise ValueError(f"Speaker ID column not found: {speaker_id_column!r}")

    speaker_ids = dataset[speaker_id_column]
    index: dict[Any, list[int]] = defaultdict(list)
    for row_index, speaker_id in enumerate(speaker_ids):
        if speaker_id is not None:
            index[speaker_id].append(row_index)
    if not index:
        raise ValueError(f"Speaker ID column {speaker_id_column!r} contains no usable values.")
    return dict(index)


def select_reference_indices(
    speaker_index: Mapping[Any, Sequence[int]],
    *,
    speaker_id: Any,
    target_index: int,
    maximum_utterances: int,
    seed: int,
) -> list[int]:
    """Choose deterministic same-speaker peers, always excluding the target row."""
    if maximum_utterances <= 0:
        raise ValueError("maximum_utterances must be positive")
    candidates = [index for index in speaker_index.get(speaker_id, ()) if index != target_index]
    random.Random(seed + target_index).shuffle(candidates)
    return candidates[:maximum_utterances]


def collect_reference_audio(
    dataset,
    indices: Sequence[int],
    *,
    audio_column: str,
) -> list[tuple[np.ndarray, int]]:
    """Load valid audio payloads for selected reference rows."""
    references = []
    for index in indices:
        audio = dataset[index].get(audio_column)
        if not isinstance(audio, Mapping) or "array" not in audio:
            continue
        samples = np.asarray(audio["array"])
        sample_rate = int(audio.get("sampling_rate", 0))
        if samples.size and sample_rate > 0:
            references.append((samples, sample_rate))
    return references


def collect_reference_audio_with_language(
    dataset,
    indices: Sequence[int],
    *,
    audio_column: str,
    language_column: str | None,
    fallback_language: str,
) -> tuple[list[tuple[np.ndarray, int]], str]:
    """Load a single-language reference set and return its independent source code."""
    selected_language = None
    references = []
    for index in indices:
        row = dataset[index]
        row_language = normalize_language(
            row.get(language_column, fallback_language) if language_column else fallback_language
        )
        if selected_language is None:
            selected_language = row_language
        if row_language != selected_language:
            continue
        audio = row.get(audio_column)
        if not isinstance(audio, Mapping) or "array" not in audio:
            continue
        samples = np.asarray(audio["array"])
        sample_rate = int(audio.get("sampling_rate", 0))
        if samples.size and sample_rate > 0:
            references.append((samples, sample_rate))
    return references, selected_language or normalize_language(fallback_language)


__all__ = [
    "build_speaker_index",
    "collect_reference_audio",
    "collect_reference_audio_with_language",
    "select_reference_indices",
]
