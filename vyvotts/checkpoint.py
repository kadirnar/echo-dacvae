"""Checkpoint discovery and compatibility helpers for EchoDiT inference."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from vyvotts.languages import (
    LANGUAGE_CONDITIONING_VERSION,
    LANGUAGE_COUNT,
    LANGUAGE_REGISTRY_VERSION,
    language_from_id,
)
from vyvotts.models.duration import DURATION_PREDICTOR_VERSION, ECHODIT_ARCHITECTURE_VERSION
from vyvotts.voice import (
    CROSS_LINGUAL_CAPABILITY_VERSION,
    SPEAKER_CONDITIONING_VERSION,
    SPEAKER_PATCH_LAYOUT_VERSION,
)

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
LANGUAGE_EMBEDDING_KEY = "dit.text_encoder.language_embedding.weight"
LANGUAGE_STATE_KEYS = {
    LANGUAGE_EMBEDDING_KEY,
    "language_conditioning_version",
    "language_registry_version",
    "language_count_metadata",
    "supported_language_ids_metadata",
}
CROSS_LINGUAL_STATE_KEYS = {
    "cross_lingual_capability_version",
    "reference_language_registry_version",
    "supported_reference_language_ids_metadata",
}
DURATION_METADATA_KEYS = {
    "echodit_architecture_version",
    "duration_predictor_version",
    "duration_predictor_hidden_size_metadata",
    "duration_predictor_num_layers_metadata",
    "duration_predictor_uses_speaker_metadata",
}
DURATION_PARAMETER_PREFIX = "duration_predictor."


class LegacySpeakerCheckpointError(RuntimeError):
    """Raised when speaker weights predate the versioned patch layout."""


class LegacyLanguageCheckpointError(RuntimeError):
    """Raised when language-conditioned weights lack stable registry metadata."""


class LegacyCrossLingualCheckpointError(RuntimeError):
    """Raised when reference-language capability metadata is incomplete or invalid."""


class LegacyDurationCheckpointError(RuntimeError):
    """Raised when duration weights lack a complete, supported architecture contract."""


@dataclass(frozen=True)
class LanguageCheckpointInfo:
    """Validated multilingual capability stored in one checkpoint."""

    enabled: bool
    supported_languages: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReferenceLanguageCheckpointInfo:
    """Validated reference-audio language coverage stored in one checkpoint."""

    enabled: bool
    supported_languages: tuple[str, ...] = ()


@dataclass(frozen=True)
class DurationCheckpointInfo:
    """Validated learned-duration capability stored in one checkpoint."""

    enabled: bool
    hidden_size: int = 0
    num_layers: int = 0
    uses_speaker: bool = False


def _scalar_metadata(
    state_dict: Mapping[str, torch.Tensor],
    key: str,
    error_type: type[RuntimeError],
) -> int:
    value = state_dict[key]
    if not isinstance(value, torch.Tensor) or value.numel() != 1:
        raise error_type(f"Checkpoint metadata {key!r} must be a scalar tensor.")
    return int(value.item())


def _duration_state_keys(state_dict: Mapping[str, torch.Tensor]) -> set[str]:
    return DURATION_METADATA_KEYS | {
        key for key in state_dict if key.startswith(DURATION_PARAMETER_PREFIX)
    }


def inspect_duration_capability(
    state_dict: Mapping[str, torch.Tensor],
) -> DurationCheckpointInfo:
    """Validate EchoDiT v2 duration tensors without inferring capability from config."""
    parameter_keys = {key for key in state_dict if key.startswith(DURATION_PARAMETER_PREFIX)}
    present_metadata = DURATION_METADATA_KEYS.intersection(state_dict)
    if not parameter_keys:
        if present_metadata:
            raise LegacyDurationCheckpointError(
                "Duration metadata is present without duration predictor weights."
            )
        return DurationCheckpointInfo(enabled=False)

    missing_metadata = DURATION_METADATA_KEYS - set(state_dict)
    if missing_metadata:
        raise LegacyDurationCheckpointError(
            "Learned-duration weights require complete EchoDiT v2 metadata. "
            f"Missing: {sorted(missing_metadata)}."
        )

    architecture_version = _scalar_metadata(
        state_dict,
        "echodit_architecture_version",
        LegacyDurationCheckpointError,
    )
    predictor_version = _scalar_metadata(
        state_dict,
        "duration_predictor_version",
        LegacyDurationCheckpointError,
    )
    hidden_size = _scalar_metadata(
        state_dict,
        "duration_predictor_hidden_size_metadata",
        LegacyDurationCheckpointError,
    )
    num_layers = _scalar_metadata(
        state_dict,
        "duration_predictor_num_layers_metadata",
        LegacyDurationCheckpointError,
    )
    uses_speaker_value = _scalar_metadata(
        state_dict,
        "duration_predictor_uses_speaker_metadata",
        LegacyDurationCheckpointError,
    )
    if architecture_version != ECHODIT_ARCHITECTURE_VERSION:
        raise LegacyDurationCheckpointError(
            f"Unsupported EchoDiT architecture version: {architecture_version}."
        )
    if predictor_version != DURATION_PREDICTOR_VERSION:
        raise LegacyDurationCheckpointError(
            f"Unsupported duration predictor version: {predictor_version}."
        )
    if hidden_size <= 0 or num_layers <= 0:
        raise LegacyDurationCheckpointError(
            "Duration predictor hidden size and layer count must be positive."
        )
    if uses_speaker_value not in (0, 1):
        raise LegacyDurationCheckpointError(
            "duration_predictor_uses_speaker_metadata must be zero or one."
        )

    text_projection = state_dict.get("duration_predictor.text_projection.weight")
    output_projection = state_dict.get("duration_predictor.output_projection.weight")
    text_embedding = state_dict.get("dit.text_encoder.text_embedding.weight")
    if not isinstance(text_projection, torch.Tensor) or text_projection.ndim != 2:
        raise LegacyDurationCheckpointError("Duration text projection must be rank 2.")
    if not isinstance(output_projection, torch.Tensor) or output_projection.ndim != 2:
        raise LegacyDurationCheckpointError("Duration output projection must be rank 2.")
    if not isinstance(text_embedding, torch.Tensor) or text_embedding.ndim != 2:
        raise LegacyDurationCheckpointError(
            "Duration checkpoints must include the EchoDiT text embedding."
        )
    if tuple(text_projection.shape) != (hidden_size, text_embedding.shape[1]):
        raise LegacyDurationCheckpointError(
            "Duration text projection does not match its stored hidden/text dimensions."
        )
    if tuple(output_projection.shape) != (1, hidden_size):
        raise LegacyDurationCheckpointError(
            "Duration output projection does not match the stored hidden size."
        )

    block_indices: set[int] = set()
    for key in parameter_keys:
        if not key.startswith("duration_predictor.blocks."):
            continue
        try:
            block_indices.add(int(key.split(".", 3)[2]))
        except (IndexError, ValueError) as exc:
            raise LegacyDurationCheckpointError(
                f"Invalid duration predictor block key: {key!r}."
            ) from exc
    if block_indices != set(range(num_layers)):
        raise LegacyDurationCheckpointError(
            "Duration predictor block tensors do not match the stored layer count."
        )

    speaker_projection = state_dict.get("duration_predictor.speaker_projection.weight")
    uses_speaker = bool(uses_speaker_value)
    if uses_speaker:
        infer_speaker_conditioning_from_state_dict(state_dict, False)
        speaker_encoder_projection = state_dict.get("dit.speaker_encoder.in_proj.weight")
        if not isinstance(speaker_projection, torch.Tensor) or speaker_projection.ndim != 2:
            raise LegacyDurationCheckpointError(
                "Speaker-conditioned duration metadata requires its speaker projection."
            )
        if (
            not isinstance(speaker_encoder_projection, torch.Tensor)
            or speaker_encoder_projection.ndim != 2
            or tuple(speaker_projection.shape) != (hidden_size, speaker_encoder_projection.shape[0])
        ):
            raise LegacyDurationCheckpointError(
                "Duration speaker projection does not match the speaker encoder width."
            )
    elif speaker_projection is not None:
        raise LegacyDurationCheckpointError(
            "Text-only duration metadata cannot include a speaker projection."
        )

    return DurationCheckpointInfo(
        enabled=True,
        hidden_size=hidden_size,
        num_layers=num_layers,
        uses_speaker=uses_speaker,
    )


def _language_id_metadata(
    state_dict: Mapping[str, torch.Tensor],
    key: str,
    error_type: type[RuntimeError],
) -> tuple[int, ...]:
    value = state_dict[key]
    integer_dtypes = {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    }
    if not isinstance(value, torch.Tensor) or value.ndim != 1 or value.dtype not in integer_dtypes:
        raise error_type(f"Checkpoint metadata {key!r} must be a rank-1 integer tensor.")
    ids = tuple(int(item) for item in value.tolist())
    if not ids or len(set(ids)) != len(ids):
        raise error_type(f"Checkpoint metadata {key!r} must be non-empty and unique.")
    return ids


def inspect_language_conditioning(
    state_dict: Mapping[str, torch.Tensor],
) -> LanguageCheckpointInfo:
    """Validate versioned language metadata and return supported codes."""
    embedding = state_dict.get(LANGUAGE_EMBEDDING_KEY)
    metadata_keys = LANGUAGE_STATE_KEYS - {LANGUAGE_EMBEDDING_KEY}
    present_metadata = metadata_keys.intersection(state_dict)
    if embedding is None:
        if present_metadata:
            raise LegacyLanguageCheckpointError(
                "Language metadata is present without a language embedding; "
                "the checkpoint is internally inconsistent."
            )
        return LanguageCheckpointInfo(enabled=False)

    missing = metadata_keys - set(state_dict)
    if missing:
        raise LegacyLanguageCheckpointError(
            "This multilingual checkpoint predates versioned language metadata. "
            f"Missing: {sorted(missing)}."
        )
    if not isinstance(embedding, torch.Tensor) or embedding.ndim != 2:
        raise LegacyLanguageCheckpointError("Language embedding must be a rank-2 tensor.")

    conditioning_version = _scalar_metadata(
        state_dict,
        "language_conditioning_version",
        LegacyLanguageCheckpointError,
    )
    registry_version = _scalar_metadata(
        state_dict,
        "language_registry_version",
        LegacyLanguageCheckpointError,
    )
    language_count = _scalar_metadata(
        state_dict,
        "language_count_metadata",
        LegacyLanguageCheckpointError,
    )
    if conditioning_version != LANGUAGE_CONDITIONING_VERSION:
        raise LegacyLanguageCheckpointError(
            f"Unsupported language conditioning version: {conditioning_version}."
        )
    if registry_version != LANGUAGE_REGISTRY_VERSION:
        raise LegacyLanguageCheckpointError(
            f"Unsupported language registry version: {registry_version}."
        )
    if language_count != LANGUAGE_COUNT or embedding.shape[0] != LANGUAGE_COUNT + 1:
        raise LegacyLanguageCheckpointError(
            "Checkpoint language count does not match this library's stable registry."
        )

    text_embedding = state_dict.get("dit.text_encoder.text_embedding.weight")
    if not isinstance(text_embedding, torch.Tensor) or text_embedding.ndim != 2:
        raise LegacyLanguageCheckpointError(
            "Language-conditioned checkpoints must include a rank-2 text embedding."
        )
    if embedding.shape[1] != text_embedding.shape[1]:
        raise LegacyLanguageCheckpointError(
            "Language and text embedding widths do not match in this checkpoint."
        )

    supported_ids = _language_id_metadata(
        state_dict,
        "supported_language_ids_metadata",
        LegacyLanguageCheckpointError,
    )
    try:
        supported_languages = tuple(language_from_id(value).code for value in supported_ids)
    except ValueError as exc:
        raise LegacyLanguageCheckpointError(str(exc)) from exc
    return LanguageCheckpointInfo(
        enabled=True,
        supported_languages=supported_languages,
    )


def inspect_reference_language_capability(
    state_dict: Mapping[str, torch.Tensor],
) -> ReferenceLanguageCheckpointInfo:
    """Validate explicit source-reference language coverage without inferring it."""
    present = CROSS_LINGUAL_STATE_KEYS.intersection(state_dict)
    if not present:
        return ReferenceLanguageCheckpointInfo(enabled=False)
    missing = CROSS_LINGUAL_STATE_KEYS - set(state_dict)
    if missing:
        raise LegacyCrossLingualCheckpointError(
            f"Cross-lingual metadata is incomplete. Missing: {sorted(missing)}."
        )
    if "null_speaker_embed" not in state_dict:
        raise LegacyCrossLingualCheckpointError(
            "Reference-language metadata requires versioned speaker conditioning."
        )
    if LANGUAGE_EMBEDDING_KEY not in state_dict:
        raise LegacyCrossLingualCheckpointError(
            "Reference-language metadata requires versioned target-language conditioning."
        )
    infer_speaker_conditioning_from_state_dict(state_dict, False)
    inspect_language_conditioning(state_dict)

    capability_version = _scalar_metadata(
        state_dict,
        "cross_lingual_capability_version",
        LegacyCrossLingualCheckpointError,
    )
    registry_version = _scalar_metadata(
        state_dict,
        "reference_language_registry_version",
        LegacyCrossLingualCheckpointError,
    )
    if capability_version != CROSS_LINGUAL_CAPABILITY_VERSION:
        raise LegacyCrossLingualCheckpointError(
            f"Unsupported cross-lingual capability version: {capability_version}."
        )
    if registry_version != LANGUAGE_REGISTRY_VERSION:
        raise LegacyCrossLingualCheckpointError(
            f"Unsupported reference-language registry version: {registry_version}."
        )
    supported_ids = _language_id_metadata(
        state_dict,
        "supported_reference_language_ids_metadata",
        LegacyCrossLingualCheckpointError,
    )
    try:
        supported_languages = tuple(language_from_id(value).code for value in supported_ids)
    except ValueError as exc:
        raise LegacyCrossLingualCheckpointError(str(exc)) from exc
    return ReferenceLanguageCheckpointInfo(
        enabled=True,
        supported_languages=supported_languages,
    )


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
        null_speaker = state_dict["null_speaker_embed"]
        if not isinstance(null_speaker, torch.Tensor) or null_speaker.ndim != 3:
            raise LegacySpeakerCheckpointError("null_speaker_embed must be a rank-3 tensor.")
        if null_speaker.shape[0] != 1:
            raise LegacySpeakerCheckpointError(
                "null_speaker_embed must contain one reusable reference."
            )
        conditioning_version_value = _scalar_metadata(
            state_dict,
            "speaker_conditioning_version",
            LegacySpeakerCheckpointError,
        )
        patch_layout_version_value = _scalar_metadata(
            state_dict,
            "speaker_patch_layout_version",
            LegacySpeakerCheckpointError,
        )
        patch_size_value = _scalar_metadata(
            state_dict,
            "speaker_patch_size_metadata",
            LegacySpeakerCheckpointError,
        )
        if conditioning_version_value != SPEAKER_CONDITIONING_VERSION:
            raise LegacySpeakerCheckpointError(
                f"Unsupported speaker conditioning version: {conditioning_version_value}."
            )
        if patch_layout_version_value != SPEAKER_PATCH_LAYOUT_VERSION:
            raise LegacySpeakerCheckpointError(
                f"Unsupported speaker patch layout version: {patch_layout_version_value}."
            )
        if patch_size_value <= 0:
            raise LegacySpeakerCheckpointError("Speaker patch size metadata must be positive.")
        if null_speaker.shape[-1] != patch_size_value:
            raise LegacySpeakerCheckpointError(
                "Speaker patch size metadata does not match null_speaker_embed."
            )
        speaker_projection = state_dict.get("dit.speaker_encoder.in_proj.weight")
        if not isinstance(speaker_projection, torch.Tensor) or speaker_projection.ndim != 2:
            raise LegacySpeakerCheckpointError(
                "Speaker-conditioned checkpoints must include the speaker encoder projection."
            )
        expected_projection_width = null_speaker.shape[1] * patch_size_value
        if speaker_projection.shape[1] != expected_projection_width:
            raise LegacySpeakerCheckpointError(
                "Speaker encoder projection width does not match the stored latent/patch layout."
            )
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
    initialize_language_conditioning: bool = False,
    initialize_cross_lingual_capability: bool = False,
    initialize_duration_predictor: bool = False,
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
    checkpoint_reference_languages = inspect_reference_language_capability(normalized_state)
    checkpoint_duration = inspect_duration_capability(normalized_state)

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

    model_uses_language = LANGUAGE_EMBEDDING_KEY in model_keys
    model_language = inspect_language_conditioning(model.state_dict())
    checkpoint_language = inspect_language_conditioning(normalized_state)
    if model_uses_language:
        if initialize_language_conditioning:
            if checkpoint_language.enabled:
                raise ValueError(
                    "The pretrained checkpoint is already language-conditioned; "
                    "disable initialize_language_conditioning."
                )
            strict = False
        elif not checkpoint_language.enabled:
            raise RuntimeError(
                "The model enables language conditioning, but the pretrained checkpoint "
                "does not contain versioned language state. Set "
                "initialize_language_conditioning: true to add a new trainable language path."
            )
        elif model_language.supported_languages != checkpoint_language.supported_languages:
            raise RuntimeError(
                "The model and pretrained checkpoint declare different supported languages: "
                f"{model_language.supported_languages!r} != "
                f"{checkpoint_language.supported_languages!r}."
            )
    else:
        normalized_state = OrderedDict(
            (key, value)
            for key, value in normalized_state.items()
            if key not in LANGUAGE_STATE_KEYS
        )

    model_reference_languages = inspect_reference_language_capability(model.state_dict())
    if model_reference_languages.enabled:
        if initialize_cross_lingual_capability:
            if checkpoint_reference_languages.enabled:
                raise ValueError(
                    "The pretrained checkpoint already declares reference-language coverage; "
                    "disable initialize_cross_lingual_capability."
                )
            strict = False
        elif not checkpoint_reference_languages.enabled:
            raise RuntimeError(
                "The model declares cross-lingual reference coverage, but the pretrained "
                "checkpoint does not. Set initialize_cross_lingual_capability: true while "
                "fine-tuning on validated cross-lingual rows."
            )
        elif (
            model_reference_languages.supported_languages
            != checkpoint_reference_languages.supported_languages
        ):
            raise RuntimeError(
                "The model and pretrained checkpoint declare different reference languages: "
                f"{model_reference_languages.supported_languages!r} != "
                f"{checkpoint_reference_languages.supported_languages!r}."
            )
    elif checkpoint_reference_languages.enabled and model_uses_speaker and model_uses_language:
        raise RuntimeError(
            "Cross-lingual checkpoint metadata cannot be disabled while preserving speaker and "
            "language conditioning."
        )
    else:
        normalized_state = OrderedDict(
            (key, value)
            for key, value in normalized_state.items()
            if key not in CROSS_LINGUAL_STATE_KEYS
        )

    model_duration = inspect_duration_capability(model.state_dict())
    if model_duration.enabled:
        if initialize_duration_predictor:
            if checkpoint_duration.enabled:
                raise ValueError(
                    "The pretrained checkpoint already has a duration predictor; "
                    "disable initialize_duration_predictor."
                )
            strict = False
        elif not checkpoint_duration.enabled:
            raise RuntimeError(
                "The model enables learned duration, but the pretrained checkpoint does not. "
                "Set initialize_duration_predictor: true to train a new EchoDiT v2 head."
            )
        elif model_duration != checkpoint_duration:
            raise RuntimeError(
                "The model and pretrained checkpoint declare different duration architectures: "
                f"{model_duration!r} != {checkpoint_duration!r}."
            )
    elif checkpoint_duration.enabled:
        raise RuntimeError(
            "A checkpoint with learned duration cannot be loaded into a legacy EchoDiT model."
        )

    result = model.load_state_dict(normalized_state, strict=strict)
    if (
        initialize_speaker_conditioning
        or initialize_language_conditioning
        or initialize_cross_lingual_capability
        or initialize_duration_predictor
    ):
        missing = set(result.missing_keys)
        expected_missing = set()
        if initialize_speaker_conditioning:
            expected_missing.update(SPEAKER_STATE_KEYS)
        if initialize_language_conditioning:
            expected_missing.update(LANGUAGE_STATE_KEYS)
        if initialize_cross_lingual_capability:
            expected_missing.update(CROSS_LINGUAL_STATE_KEYS)
        if initialize_duration_predictor:
            expected_missing.update(_duration_state_keys(model.state_dict()))
        if missing != expected_missing or result.unexpected_keys:
            raise RuntimeError(
                "The pretrained checkpoint is incompatible with conditioning initialization. "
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

    def language_capability(self) -> LanguageCheckpointInfo:
        """Return validated language support stored with the architecture weights."""
        return inspect_language_conditioning(self.architecture_state_dict)

    def reference_language_capability(self) -> ReferenceLanguageCheckpointInfo:
        """Return validated reference-audio language coverage from architecture weights."""
        return inspect_reference_language_capability(self.architecture_state_dict)

    def duration_capability(self) -> DurationCheckpointInfo:
        """Return the strictly versioned learned-duration architecture facts."""
        return inspect_duration_capability(self.architecture_state_dict)

    def infer_language_conditioning(self, fallback: bool = False) -> bool:
        capability = self.language_capability()
        return capability.enabled if capability.enabled else fallback

    def infer_supported_languages(self) -> tuple[str, ...]:
        return self.language_capability().supported_languages

    def load_into(self, model: torch.nn.Module) -> None:
        """Strictly load a base checkpoint, then overlay partial EMA weights if used."""
        model_keys = set(model.state_dict())

        def compatible_state_dict(
            state_dict: Mapping[str, torch.Tensor],
        ) -> Mapping[str, torch.Tensor]:
            ignored = (
                SPEAKER_STATE_KEYS
                | LANGUAGE_STATE_KEYS
                | CROSS_LINGUAL_STATE_KEYS
                | _duration_state_keys(state_dict)
            ) - model_keys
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
    "DURATION_METADATA_KEYS",
    "DurationCheckpointInfo",
    "FlowCheckpoint",
    "CROSS_LINGUAL_STATE_KEYS",
    "LANGUAGE_EMBEDDING_KEY",
    "LANGUAGE_STATE_KEYS",
    "LegacySpeakerCheckpointError",
    "LegacyLanguageCheckpointError",
    "LegacyCrossLingualCheckpointError",
    "LegacyDurationCheckpointError",
    "LanguageCheckpointInfo",
    "ReferenceLanguageCheckpointInfo",
    "MAIN_MODEL_BASE_FILENAME",
    "MAIN_MODEL_EMA_FILENAME",
    "MAIN_MODEL_FILENAME",
    "MAIN_MODEL_HF_ID",
    "MAIN_MODEL_REVISION",
    "SPEAKER_STATE_KEYS",
    "infer_speaker_conditioning_from_state_dict",
    "inspect_language_conditioning",
    "inspect_duration_capability",
    "inspect_reference_language_capability",
    "load_pretrained_checkpoint",
    "resolve_flow_checkpoint",
]
