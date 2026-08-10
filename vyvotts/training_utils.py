"""Shared helpers for EchoDiT training and fine-tuning."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from vyvotts.languages import (
    DEFAULT_LANGUAGE,
    language_from_id,
    language_id,
    normalize_language,
    normalize_languages,
)


@dataclass(frozen=True)
class DurationTrainingOptions:
    """Validated EchoDiT v2 duration architecture and objective settings."""

    enabled: bool
    initialize: bool
    hidden_size: int
    num_layers: int
    uses_speaker: bool
    loss_weight: float
    huber_delta: float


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


def resolve_language_training_options(
    config: dict,
    *,
    pretrained_checkpoint: str | None = None,
) -> tuple[bool, bool, tuple[str, ...]]:
    """Validate learned language-conditioning settings from a training config."""
    use_language_conditioning = bool(config.get("use_language_conditioning", False))
    initialize_language_conditioning = bool(config.get("initialize_language_conditioning", False))
    supported_languages = normalize_languages(config.get("supported_languages"))
    freeze_language_embedding = bool(config.get("freeze_language_embedding", False))

    if initialize_language_conditioning and not use_language_conditioning:
        raise ValueError(
            "initialize_language_conditioning requires use_language_conditioning: true"
        )
    if not use_language_conditioning and supported_languages != ("en",):
        raise ValueError(
            "supported_languages beyond English require use_language_conditioning: true"
        )
    if initialize_language_conditioning and not pretrained_checkpoint:
        raise ValueError(
            "initialize_language_conditioning requires a monolingual pretrained_checkpoint."
        )
    if initialize_language_conditioning and freeze_language_embedding:
        raise ValueError(
            "A newly initialized language embedding must remain trainable; "
            "set freeze_language_embedding: false."
        )
    if use_language_conditioning and not pretrained_checkpoint and freeze_language_embedding:
        raise ValueError(
            "A from-scratch language embedding must remain trainable; "
            "set freeze_language_embedding: false."
        )
    return (
        use_language_conditioning,
        initialize_language_conditioning,
        supported_languages,
    )


def resolve_reference_language_training_options(
    config: dict,
    *,
    use_speaker_conditioning: bool,
    use_language_conditioning: bool,
    pretrained_checkpoint: str | None = None,
) -> tuple[tuple[str, ...] | None, bool]:
    """Validate explicit source-reference coverage for cross-lingual fine-tuning."""
    configured_languages = config.get("supported_reference_languages")
    initialize_capability = bool(config.get("initialize_cross_lingual_capability", False))
    if configured_languages is None:
        if initialize_capability:
            raise ValueError(
                "initialize_cross_lingual_capability requires supported_reference_languages."
            )
        return None, False

    if not use_speaker_conditioning or not use_language_conditioning:
        raise ValueError(
            "supported_reference_languages requires both speaker and language conditioning."
        )
    supported_languages = normalize_languages(configured_languages)
    if initialize_capability and not pretrained_checkpoint:
        raise ValueError("initialize_cross_lingual_capability requires a pretrained_checkpoint.")
    return supported_languages, initialize_capability


def resolve_duration_training_options(
    config: dict,
    *,
    use_speaker_conditioning: bool,
    pretrained_checkpoint: str | None = None,
) -> DurationTrainingOptions:
    """Fail closed when a duration head could be saved without being trained."""
    enabled = bool(config.get("use_duration_predictor", False))
    initialize = bool(config.get("initialize_duration_predictor", False))
    hidden_size = int(config.get("duration_predictor_hidden_size", 256))
    num_layers = int(config.get("duration_predictor_num_layers", 2))
    uses_speaker = bool(config.get("duration_predictor_use_speaker", False))
    loss_weight = float(config.get("duration_loss_weight", 0.0))
    huber_delta = float(config.get("duration_huber_delta", 1.0))

    if hidden_size <= 0 or num_layers <= 0:
        raise ValueError("Duration predictor hidden size and layer count must be positive.")
    if huber_delta <= 0:
        raise ValueError("duration_huber_delta must be positive.")
    if initialize and not enabled:
        raise ValueError("initialize_duration_predictor requires use_duration_predictor: true")
    if initialize and not pretrained_checkpoint:
        raise ValueError("initialize_duration_predictor requires a pretrained_checkpoint.")
    if uses_speaker and not (enabled and use_speaker_conditioning):
        raise ValueError(
            "duration_predictor_use_speaker requires both duration and speaker conditioning."
        )
    if enabled and loss_weight <= 0:
        raise ValueError("A learned duration checkpoint requires a positive duration_loss_weight.")
    if not enabled and loss_weight != 0:
        raise ValueError("duration_loss_weight must be zero when use_duration_predictor is false.")

    return DurationTrainingOptions(
        enabled=enabled,
        initialize=initialize,
        hidden_size=hidden_size,
        num_layers=num_layers,
        uses_speaker=uses_speaker,
        loss_weight=loss_weight,
        huber_delta=huber_delta,
    )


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
    freeze_language = bool(config.get("freeze_language_embedding", False))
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
            or (freeze_language and "language_embedding" in name)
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
    use_language_conditioning: bool = False,
    supported_languages: tuple[str, ...] | list[str] | None = None,
    supported_reference_languages: tuple[str, ...] | list[str] | None = None,
    require_language_coverage: bool = False,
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
    if use_language_conditioning and not {"language", "language_id"}.intersection(column_names):
        raise ValueError(
            "Language conditioning is enabled, but the dataset has no language or "
            "language_id column."
        )

    supported = set(normalize_languages(supported_languages))
    supported_references = (
        set(normalize_languages(supported_reference_languages))
        if supported_reference_languages is not None
        else None
    )
    if supported_references is not None and not (
        use_speaker_conditioning and use_language_conditioning
    ):
        raise ValueError(
            "supported_reference_languages requires both speaker and language conditioning."
        )
    seen_languages: set[str] = set()
    seen_reference_languages: set[str] = set()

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

        if "language" in row:
            row_language = normalize_language(row["language"])
            if "language_id" in row and int(row["language_id"]) != language_id(row_language):
                raise ValueError(f"Row {index} has conflicting language metadata.")
        elif "language_id" in row:
            row_language = language_from_id(int(row["language_id"])).code
        else:
            row_language = DEFAULT_LANGUAGE

        if use_language_conditioning:
            if row_language not in supported:
                raise ValueError(
                    f"Row {index} uses unsupported language {row_language!r}; "
                    f"expected one of {sorted(supported)}."
                )
            seen_languages.add(row_language)
        elif row_language != DEFAULT_LANGUAGE:
            raise ValueError(
                f"Row {index} uses language {row_language!r}, but language conditioning is disabled."
            )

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

            # Source-language metadata is intentionally validated separately
            # from target language so cross-lingual rows cannot conflate them.
            if "speaker_language" in row:
                reference_language = normalize_language(row["speaker_language"])
            elif "speaker_language_id" in row:
                reference_language = language_from_id(int(row["speaker_language_id"])).code
            else:
                reference_language = row_language
            if "speaker_language" in row and "speaker_language_id" in row:
                if int(row["speaker_language_id"]) != language_id(reference_language):
                    raise ValueError(f"Row {index} has conflicting speaker language metadata.")
            if supported_references is None and reference_language != row_language:
                raise ValueError(
                    f"Row {index} is cross-lingual ({reference_language!r} reference, "
                    f"{row_language!r} target) but supported_reference_languages is not declared."
                )
            if supported_references is not None:
                if reference_language not in supported_references:
                    raise ValueError(
                        f"Row {index} uses unsupported reference language "
                        f"{reference_language!r}; expected one of "
                        f"{sorted(supported_references)}."
                    )
                seen_reference_languages.add(reference_language)

    if require_language_coverage and use_language_conditioning and seen_languages != supported:
        raise ValueError(
            "Dataset target-language coverage does not match supported_languages: "
            f"observed={sorted(seen_languages)}, declared={sorted(supported)}."
        )
    if (
        require_language_coverage
        and supported_references is not None
        and seen_reference_languages != supported_references
    ):
        raise ValueError(
            "Dataset reference-language coverage does not match "
            "supported_reference_languages: "
            f"observed={sorted(seen_reference_languages)}, "
            f"declared={sorted(supported_references)}."
        )


__all__ = [
    "DurationTrainingOptions",
    "freeze_layers",
    "resolve_language_training_options",
    "resolve_duration_training_options",
    "resolve_reference_language_training_options",
    "resolve_speaker_training_options",
    "validate_tts_dataset",
]
