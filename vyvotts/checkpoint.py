"""Checkpoint discovery and compatibility helpers for EchoDiT inference."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from vyvotts.voice import SPEAKER_CONDITIONING_VERSION, SPEAKER_PATCH_LAYOUT_VERSION

MAIN_MODEL_HF_ID = "Vyvo/echo-ft"
MAIN_MODEL_REVISION = "5eebf2d761495948c04194bf465c817a749ad45d"
MAIN_MODEL_BASE_FILENAME = "echodit_finetuned/final/flow_model/pytorch_model.bin"
MAIN_MODEL_EMA_FILENAME = "echodit_finetuned/final/flow_model/pytorch_model_ema.bin"
# Backward-compatible name for callers that explicitly need the full base state.
MAIN_MODEL_FILENAME = MAIN_MODEL_BASE_FILENAME
DEFAULT_DACVAE_HF_ID = "facebook/dacvae-watermarked"
SPEAKER_STATE_KEYS = {
    "null_speaker_embed",
    "speaker_conditioning_version",
    "speaker_patch_layout_version",
    "speaker_patch_size_metadata",
}


class LegacySpeakerCheckpointError(RuntimeError):
    """Raised when speaker weights predate the versioned patch layout."""


def infer_speaker_conditioning_from_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    fallback: bool,
) -> bool:
    """Infer and validate versioned speaker capability from checkpoint tensors."""
    if "null_speaker_embed" in state_dict:
        conditioning_version = state_dict.get("speaker_conditioning_version")
        patch_layout_version = state_dict.get("speaker_patch_layout_version")
        patch_size = state_dict.get("speaker_patch_size_metadata")
        if conditioning_version is None or patch_layout_version is None or patch_size is None:
            raise LegacySpeakerCheckpointError(
                "This speaker-conditioned checkpoint predates versioned speaker patching. "
                "Its reference layout is ambiguous; migrate or retrain it before cloning."
            )
        if int(conditioning_version.item()) != SPEAKER_CONDITIONING_VERSION:
            raise LegacySpeakerCheckpointError(
                f"Unsupported speaker conditioning version: {int(conditioning_version.item())}."
            )
        if int(patch_layout_version.item()) != SPEAKER_PATCH_LAYOUT_VERSION:
            raise LegacySpeakerCheckpointError(
                f"Unsupported speaker patch layout version: {int(patch_layout_version.item())}."
            )
        if int(patch_size.item()) <= 0:
            raise LegacySpeakerCheckpointError("Speaker patch size metadata must be positive.")
        return True

    orphaned_metadata = SPEAKER_STATE_KEYS.intersection(state_dict)
    if orphaned_metadata:
        raise LegacySpeakerCheckpointError(
            "Speaker version metadata is present without null_speaker_embed; "
            "the checkpoint is internally inconsistent."
        )
    if any(key.startswith("dit.speaker_encoder.") for key in state_dict):
        return False
    return fallback


def resolve_flow_checkpoint(
    source: str | os.PathLike[str],
    *,
    prefer_ema: bool = True,
) -> Path:
    """Resolve a local checkpoint, downloaded snapshot, or Hugging Face model ID.

    The published EMA artifact is a partial overlay and is preferred for
    inference. Its full base checkpoint is downloaded alongside it.
    """
    source_string = os.fspath(source)
    source_path = Path(source_string).expanduser()

    if source_path.is_file():
        return source_path

    if source_path.is_dir():
        preferred_names = (
            (MAIN_MODEL_EMA_FILENAME, "pytorch_model_ema.bin", "ema_model.bin")
            if prefer_ema
            else ()
        )
        candidates = tuple(source_path / name for name in preferred_names) + (
            source_path / MAIN_MODEL_BASE_FILENAME,
            source_path / "pytorch_model.bin",
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"No EchoDiT checkpoint found under {source_path}. Expected "
            f"{MAIN_MODEL_EMA_FILENAME!r}, {MAIN_MODEL_BASE_FILENAME!r}, "
            "'pytorch_model_ema.bin', 'ema_model.bin', or 'pytorch_model.bin'."
        )

    looks_like_local_path = (
        source_path.is_absolute()
        or source_string.startswith((".", "~"))
        or bool(source_path.suffix)
    )
    if looks_like_local_path:
        raise FileNotFoundError(f"Checkpoint not found: {source_path}")

    if source_string.count("/") != 1:
        raise ValueError(
            "A remote EchoDiT source must be a Hugging Face model ID in 'owner/name' format."
        )

    from huggingface_hub import hf_hub_download

    revision = MAIN_MODEL_REVISION if source_string == MAIN_MODEL_HF_ID else None
    filename = (
        MAIN_MODEL_EMA_FILENAME
        if source_string == MAIN_MODEL_HF_ID and prefer_ema
        else MAIN_MODEL_BASE_FILENAME
    )
    if filename == MAIN_MODEL_EMA_FILENAME:
        hf_hub_download(
            repo_id=source_string,
            filename=MAIN_MODEL_BASE_FILENAME,
            revision=revision,
        )
    return Path(hf_hub_download(repo_id=source_string, filename=filename, revision=revision))


def _unwrap_state_dict(artifact: Any) -> Mapping[str, torch.Tensor]:
    if not isinstance(artifact, Mapping):
        raise ValueError("Expected an EchoDiT checkpoint containing a state-dict mapping.")

    for wrapper_key in ("model_state_dict", "state_dict", "shadow"):
        wrapped = artifact.get(wrapper_key)
        if isinstance(wrapped, Mapping):
            artifact = wrapped
            break

    if not artifact or not all(isinstance(key, str) for key in artifact):
        raise ValueError("EchoDiT checkpoint state dict is empty or has invalid keys.")
    return artifact


def _is_ema_checkpoint(path: Path) -> bool:
    return path.name in {"ema_model.bin", "pytorch_model_ema.bin"} or "_ema" in path.stem


def _base_checkpoint_path(path: Path) -> Path:
    if path.name in {"ema_model.bin", "pytorch_model_ema.bin"}:
        return path.with_name("pytorch_model.bin")
    return Path(str(path).replace("_ema", ""))


def load_pretrained_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | os.PathLike[str],
    *,
    strict: bool = True,
    initialize_speaker_conditioning: bool = False,
) -> Any:
    """Load training weights with the same speaker-version checks as inference."""
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    artifact = torch.load(path, map_location="cpu", weights_only=True)
    state_dict = _unwrap_state_dict(artifact)
    normalized_state = OrderedDict(
        (
            key.removeprefix("module."),
            value,
        )
        for key, value in state_dict.items()
    )

    model_keys = set(model.state_dict())
    model_uses_speaker = "null_speaker_embed" in model_keys
    if model_uses_speaker:
        checkpoint_uses_speaker = infer_speaker_conditioning_from_state_dict(
            normalized_state,
            False,
        )
        if initialize_speaker_conditioning:
            if checkpoint_uses_speaker:
                raise ValueError(
                    "The pretrained checkpoint is already speaker-conditioned; "
                    "disable initialize_speaker_conditioning."
                )
            strict = False
        elif not checkpoint_uses_speaker:
            raise RuntimeError(
                "The model enables speaker conditioning, but the pretrained checkpoint "
                "does not contain versioned speaker state. Set "
                "initialize_speaker_conditioning: true to add a new trainable speaker path."
            )
    else:
        normalized_state = OrderedDict(
            (key, value) for key, value in normalized_state.items() if key not in SPEAKER_STATE_KEYS
        )

    result = model.load_state_dict(normalized_state, strict=strict)
    if initialize_speaker_conditioning:
        missing = set(result.missing_keys)
        if missing != SPEAKER_STATE_KEYS or result.unexpected_keys:
            raise RuntimeError(
                "The pretrained checkpoint is incompatible with speaker initialization. "
                f"Missing: {sorted(missing)}; "
                f"unexpected: {sorted(result.unexpected_keys)}"
            )
    return result


@dataclass
class FlowCheckpoint:
    """Loaded checkpoint tensors and architecture facts needed before model creation."""

    path: Path
    state_dict: Mapping[str, torch.Tensor]
    base_state_dict: Mapping[str, torch.Tensor] | None = None
    is_ema: bool = False

    @classmethod
    def load(
        cls,
        source: str | os.PathLike[str],
        *,
        prefer_ema: bool = True,
    ) -> "FlowCheckpoint":
        path = resolve_flow_checkpoint(source, prefer_ema=prefer_ema)
        is_ema = _is_ema_checkpoint(path)
        state_dict = _unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=True))

        base_state_dict = None
        if is_ema:
            base_path = _base_checkpoint_path(path)
            if not base_path.is_file():
                raise FileNotFoundError(
                    f"A partial EMA checkpoint requires its full base checkpoint at {base_path}."
                )
            base_state_dict = _unwrap_state_dict(
                torch.load(base_path, map_location="cpu", weights_only=True)
            )

        return cls(
            path=path,
            state_dict=state_dict,
            base_state_dict=base_state_dict,
            is_ema=is_ema,
        )

    @property
    def architecture_state_dict(self) -> Mapping[str, torch.Tensor]:
        return self.base_state_dict or self.state_dict

    def infer_text_vocab_size(self, fallback: int) -> int:
        embedding = self.architecture_state_dict.get("dit.text_encoder.text_embedding.weight")
        if isinstance(embedding, torch.Tensor) and embedding.ndim == 2:
            return int(embedding.shape[0])
        return fallback

    def infer_speaker_conditioning(self, fallback: bool) -> bool:
        return infer_speaker_conditioning_from_state_dict(
            self.architecture_state_dict,
            fallback,
        )

    def infer_speaker_patch_size(self, fallback: int) -> int:
        """Return the validated speaker patch size stored with clone-capable weights."""
        value = self.architecture_state_dict.get("speaker_patch_size_metadata")
        if value is None:
            return fallback
        patch_size = int(value.item())
        if patch_size <= 0:
            raise LegacySpeakerCheckpointError("Speaker patch size metadata must be positive.")
        return patch_size

    def load_into(self, model: torch.nn.Module) -> None:
        """Strictly load a base checkpoint, then overlay partial EMA weights if used."""
        model_keys = set(model.state_dict())

        def compatible_state_dict(
            state_dict: Mapping[str, torch.Tensor],
        ) -> Mapping[str, torch.Tensor]:
            ignored = SPEAKER_STATE_KEYS - model_keys
            if not ignored:
                return state_dict
            return {key: value for key, value in state_dict.items() if key not in ignored}

        if self.base_state_dict is not None:
            model.load_state_dict(compatible_state_dict(self.base_state_dict), strict=True)
            incompatible = model.load_state_dict(
                compatible_state_dict(self.state_dict),
                strict=False,
            )
            if incompatible.unexpected_keys:
                raise RuntimeError(
                    f"EMA checkpoint contains unexpected keys: {incompatible.unexpected_keys}"
                )
            return
        model.load_state_dict(compatible_state_dict(self.state_dict), strict=True)


__all__ = [
    "DEFAULT_DACVAE_HF_ID",
    "FlowCheckpoint",
    "LegacySpeakerCheckpointError",
    "MAIN_MODEL_BASE_FILENAME",
    "MAIN_MODEL_EMA_FILENAME",
    "MAIN_MODEL_FILENAME",
    "MAIN_MODEL_HF_ID",
    "MAIN_MODEL_REVISION",
    "SPEAKER_STATE_KEYS",
    "infer_speaker_conditioning_from_state_dict",
    "load_pretrained_checkpoint",
    "resolve_flow_checkpoint",
]
