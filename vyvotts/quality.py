"""Objective audio and transcript quality checks for generated speech."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
import torchaudio

from vyvotts.benchmarking import file_metadata

_NON_WORD = re.compile(r"[^A-Z0-9']+")


def normalize_transcript(text: str) -> list[str]:
    """Normalize English text into words for a transparent WER calculation."""
    return [word for word in _NON_WORD.sub(" ", text.upper()).split() if word]


def word_error_count(reference: list[str], hypothesis: list[str]) -> int:
    """Return Levenshtein distance over word tokens."""
    previous = list(range(len(hypothesis) + 1))
    for reference_index, reference_word in enumerate(reference, start=1):
        current = [reference_index]
        for hypothesis_index, hypothesis_word in enumerate(hypothesis, start=1):
            substitution_cost = 0 if reference_word == hypothesis_word else 1
            current.append(
                min(
                    current[-1] + 1,
                    previous[hypothesis_index] + 1,
                    previous[hypothesis_index - 1] + substitution_cost,
                )
            )
        previous = current
    return previous[-1]


def word_error_rate(reference_text: str, hypothesis_text: str) -> tuple[int, float]:
    """Return word-error count and rate for two strings."""
    reference = normalize_transcript(reference_text)
    if not reference:
        raise ValueError("reference text must contain at least one word.")
    errors = word_error_count(reference, normalize_transcript(hypothesis_text))
    return errors, errors / len(reference)


def audio_metrics(waveform: torch.Tensor, sample_rate: int) -> dict[str, Any]:
    """Return basic signal checks that distinguish valid audio from silence/clipping."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim != 2 or waveform.shape[-1] == 0:
        raise ValueError("waveform must have shape [samples] or [channels, samples].")

    mono = waveform.float().mean(dim=0)
    absolute = mono.abs()
    return {
        "samples": int(mono.numel()),
        "sample_rate": int(sample_rate),
        "duration_s": mono.numel() / sample_rate,
        "finite": bool(torch.isfinite(mono).all()),
        "peak": float(absolute.max()),
        "rms": float(mono.square().mean().sqrt()),
        "clipping_ratio": float((absolute >= 0.999).float().mean()),
        "near_silence_ratio": float((absolute < 1e-3).float().mean()),
    }


def _greedy_wav2vec_transcript(
    waveform: torch.Tensor,
    sample_rate: int,
    *,
    device: str,
) -> tuple[str, str]:
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = bundle.get_model().to(device).eval()
    mono = waveform.float().mean(dim=0, keepdim=True)
    if sample_rate != bundle.sample_rate:
        mono = torchaudio.functional.resample(mono, sample_rate, bundle.sample_rate)
    with torch.inference_mode():
        emissions, _ = model(mono.to(device))

    labels = bundle.get_labels()
    token_ids = emissions[0].argmax(dim=-1).tolist()
    decoded: list[str] = []
    previous = None
    for token_id in token_ids:
        if token_id != previous and token_id != 0:
            decoded.append(labels[token_id])
        previous = token_id
    return "".join(decoded).replace("|", " ").strip(), "WAV2VEC2_ASR_BASE_960H"


def evaluate_audio_file(
    audio_path: str | Path,
    expected_text: str,
    *,
    device: str | None = None,
    maximum_wer: float = 0.35,
) -> dict[str, Any]:
    """Transcribe a generated WAV and return a pass/fail quality report."""
    if not 0 <= maximum_wer <= 1:
        raise ValueError("maximum_wer must be between 0 and 1.")
    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(audio_path)
    waveform, sample_rate = torchaudio.load(str(path))
    metrics = audio_metrics(waveform, sample_rate)
    transcript, asr_model = _greedy_wav2vec_transcript(
        waveform,
        sample_rate,
        device=selected_device,
    )
    errors, wer = word_error_rate(expected_text, transcript)
    minimum_duration = max(1.0, len(normalize_transcript(expected_text)) * 0.15)
    checks = {
        "finite": metrics["finite"],
        "duration": metrics["duration_s"] >= minimum_duration,
        "not_silent": metrics["rms"] >= 1e-3 and metrics["near_silence_ratio"] < 0.98,
        "not_clipped": metrics["clipping_ratio"] <= 0.01,
        "intelligible": wer <= maximum_wer,
    }
    return {
        "audio_path": str(path),
        "audio_artifact": file_metadata(path, label=str(path)),
        "expected_text": expected_text,
        "transcript": transcript,
        "asr_model": asr_model,
        "word_errors": errors,
        "word_error_rate": wer,
        "maximum_word_error_rate": maximum_wer,
        "audio": metrics,
        "checks": checks,
        "passed": all(checks.values()),
    }


__all__ = [
    "audio_metrics",
    "evaluate_audio_file",
    "normalize_transcript",
    "word_error_count",
    "word_error_rate",
]
