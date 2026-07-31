"""Shared helpers for EchoDiT training and fine-tuning."""

from __future__ import annotations

import torch
import torch.nn as nn


def resolve_speaker_training_options(
    config: dict,
    *,
    pretrained_checkpoint: str | None = None,
) -> tuple[bool, bool, int]:
    """Validate and return speaker-conditioning choices shared by both trainers."""
    use_speaker_conditioning = bool(config.get("use_speaker_conditioning", False))
    initialize_speaker_conditioning = bool(config.get("initialize_speaker_conditioning", False))
    speaker_patch_size = int(config.get("speaker_patch_size", 4))
    freeze_speaker_encoder = bool(config.get("freeze_speaker_encoder", False))

    if speaker_patch_size <= 0:
        raise ValueError("speaker_patch_size must be positive.")
    if initialize_speaker_conditioning and not use_speaker_conditioning:
        raise ValueError("initialize_speaker_conditioning requires use_speaker_conditioning: true")
    if initialize_speaker_conditioning and not pretrained_checkpoint:
        raise ValueError(
            "initialize_speaker_conditioning requires a text-only pretrained_checkpoint."
        )
    if initialize_speaker_conditioning and freeze_speaker_encoder:
        raise ValueError(
            "A newly initialized speaker encoder must remain trainable; "
            "set freeze_speaker_encoder: false."
        )
    if use_speaker_conditioning and not pretrained_checkpoint and freeze_speaker_encoder:
        raise ValueError(
            "A from-scratch speaker encoder must remain trainable; "
            "set freeze_speaker_encoder: false."
        )
    return use_speaker_conditioning, initialize_speaker_conditioning, speaker_patch_size


def _dit_block_index(parameter_name: str) -> int | None:
    marker = "dit.blocks."
    if marker not in parameter_name:
        return None
    try:
        return int(parameter_name.split(marker, 1)[1].split(".", 1)[0])
    except (IndexError, ValueError):
        return None


def freeze_layers(model: nn.Module, config: dict) -> dict[str, float | int]:
    """Apply encoder and leading-DiT-block freezing from a training config."""
    freeze_text = bool(config.get("freeze_text_encoder", False))
    freeze_speaker = bool(config.get("freeze_speaker_encoder", False))
    freeze_first_n = int(config.get("freeze_first_n_layers", 0))
    if freeze_first_n < 0:
        raise ValueError("freeze_first_n_layers must be non-negative")

    frozen_params = 0
    trainable_params = 0
    for name, parameter in model.named_parameters():
        block_index = _dit_block_index(name)
        should_freeze = (
            (freeze_text and "text_encoder" in name)
            or (freeze_speaker and "speaker_encoder" in name)
            or (block_index is not None and block_index < freeze_first_n)
        )
        parameter.requires_grad = not should_freeze
        if should_freeze:
            frozen_params += parameter.numel()
        else:
            trainable_params += parameter.numel()

    total_params = frozen_params + trainable_params
    return {
        "frozen_params": frozen_params,
        "trainable_params": trainable_params,
        "frozen_ratio": frozen_params / total_params if total_params else 0.0,
    }


def validate_tts_dataset(
    dataset,
    *,
    latent_size: int,
    use_speaker_conditioning: bool,
) -> None:
    """Fail before training when prepared latent rows have an unsafe schema."""
    if len(dataset) == 0:
        raise ValueError("The TTS training dataset is empty.")

    column_names = set(getattr(dataset, "column_names", ()) or dataset[0].keys())
    required = {"latents", "conditioning_ids"}
    missing = required - column_names
    if missing:
        raise ValueError(f"TTS dataset is missing required columns: {sorted(missing)}")
    if use_speaker_conditioning and "speaker_latents" not in column_names:
        raise ValueError(
            "Speaker conditioning is enabled, but the dataset has no speaker_latents column. "
            "Prepare references with the dataset API's speaker_id_column option "
            "or disable speaker conditioning."
        )

    for index in range(len(dataset)):
        row = dataset[index]
        target = torch.as_tensor(row["latents"])
        if (
            target.ndim != 2
            or target.shape[0] != latent_size
            or target.shape[1] == 0
            or not torch.isfinite(target).all()
        ):
            raise ValueError(
                f"Row {index} has invalid latents; expected finite [{latent_size}, T>0]."
            )
        if len(row["conditioning_ids"]) == 0:
            raise ValueError(f"Row {index} has empty conditioning_ids.")

        if use_speaker_conditioning:
            reference = row.get("speaker_latents")
            if reference is None:
                raise ValueError(f"Row {index} has no speaker_latents reference.")
            reference = torch.as_tensor(reference)
            if (
                reference.ndim != 2
                or reference.shape[0] != latent_size
                or reference.shape[1] == 0
                or not torch.isfinite(reference).all()
            ):
                raise ValueError(
                    f"Row {index} has invalid speaker_latents; "
                    f"expected finite [{latent_size}, T>0]."
                )


__all__ = [
    "freeze_layers",
    "resolve_speaker_training_options",
    "validate_tts_dataset",
]
