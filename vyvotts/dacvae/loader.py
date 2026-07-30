"""Backend selection and loading helpers for DACVAE models."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from importlib import import_module, util
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any, Literal

DACVAEBackend = Literal["auto", "bundled", "fast"]
DACVAE_BACKENDS = ("auto", "bundled", "fast")
DEFAULT_DACVAE_BACKEND: DACVAEBackend = "bundled"

_FAST_DACVAE_INSTALL_HINT = 'Install the optional backend with `pip install -e ".[fast-dacvae]"`.'
_FAST_DACVAE_MODEL_KWARGS = {
    "codebook_dim",
    "codebook_size",
    "decoder_dim",
    "decoder_rates",
    "encoder_dim",
    "encoder_rates",
    "latent_dim",
    "n_codebooks",
    "quantizer_dropout",
    "sample_rate",
}


def is_fast_dacvae_available() -> bool:
    """Return whether the external ``dacvae`` package can be imported."""
    try:
        distribution("fast-dacvae")
    except PackageNotFoundError:
        return False
    return util.find_spec("dacvae") is not None


def resolve_dacvae_backend(
    backend: str = DEFAULT_DACVAE_BACKEND,
) -> Literal["bundled", "fast"]:
    """Resolve a user-facing backend name to a concrete implementation."""
    normalized_backend = backend.strip().lower().replace("_", "-")
    if normalized_backend not in DACVAE_BACKENDS:
        choices = ", ".join(DACVAE_BACKENDS)
        raise ValueError(f"Unknown DACVAE backend {backend!r}. Expected one of: {choices}.")

    if normalized_backend == "auto":
        return "fast" if is_fast_dacvae_available() else "bundled"
    return normalized_backend


def get_dacvae_class(backend: str = DEFAULT_DACVAE_BACKEND) -> type[Any]:
    """Return the DACVAE class provided by the selected backend."""
    resolved_backend = resolve_dacvae_backend(backend)
    module_name = "dacvae" if resolved_backend == "fast" else "vyvotts.dacvae.model"

    if resolved_backend == "fast" and not is_fast_dacvae_available():
        raise ImportError(
            f"The fast-dacvae distribution is not installed. {_FAST_DACVAE_INSTALL_HINT}"
        )

    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        if resolved_backend == "fast":
            missing_package = exc.name or "an optional dependency"
            raise ImportError(
                "The fast-dacvae backend could not be imported because "
                f"{missing_package!r} is missing. {_FAST_DACVAE_INSTALL_HINT}"
            ) from exc
        raise

    if resolved_backend == "fast" and not hasattr(module, "optimize_dacvae"):
        raise ImportError(
            "The imported 'dacvae' module is not provided by fast-dacvae. "
            "The official dacvae package uses the same import name; uninstall "
            "the conflicting distribution before selecting backend='fast'."
        )

    dacvae_class = getattr(module, "DACVAE", None)
    if dacvae_class is None:
        raise ImportError(f"The {resolved_backend!r} backend does not export a DACVAE class.")
    return dacvae_class


def _resolve_fast_checkpoint(model_name_or_path: str | os.PathLike[str]) -> Path:
    source = os.fspath(model_name_or_path)
    checkpoint_path = Path(source).expanduser()

    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "weights.pth"
    if checkpoint_path.is_file():
        return checkpoint_path

    looks_like_local_path = (
        checkpoint_path.is_absolute()
        or source.startswith((".", "~"))
        or bool(checkpoint_path.suffix)
    )
    if looks_like_local_path:
        raise FileNotFoundError(f"DACVAE checkpoint not found: {checkpoint_path}")

    if source.count("/") != 1:
        raise ValueError(
            "A remote DACVAE source must be a Hugging Face repository ID in 'owner/name' format."
        )

    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=source, filename="weights.pth"))


def _get_dacvae_latent_size(model: Any) -> int:
    """Read the latent width shared by the bundled and fast implementations."""
    try:
        return int(model.quantizer.out_proj.in_channels)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError("The loaded DACVAE does not expose its latent width.") from exc


def _load_fast_dacvae(
    dacvae_class: type[Any],
    model_name_or_path: str | os.PathLike[str],
) -> Any:
    """Load fast-dacvae without relying on its unsafe default architecture."""
    import torch

    checkpoint_path = _resolve_fast_checkpoint(model_name_or_path)
    artifact = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(artifact, Mapping) or not isinstance(artifact.get("state_dict"), Mapping):
        raise ValueError("Expected a DACVAE checkpoint containing a 'state_dict' mapping.")

    metadata = artifact.get("metadata")
    model_kwargs = metadata.get("kwargs") if isinstance(metadata, Mapping) else None
    if not isinstance(model_kwargs, Mapping):
        raise ValueError(
            "DACVAE checkpoint metadata.kwargs is missing. Refusing to guess "
            "an architecture for the fast backend."
        )

    supplied_keys = set(model_kwargs)
    missing_keys = _FAST_DACVAE_MODEL_KWARGS - supplied_keys
    unknown_keys = supplied_keys - _FAST_DACVAE_MODEL_KWARGS
    if missing_keys or unknown_keys:
        raise ValueError(
            "Unsupported DACVAE checkpoint metadata: "
            f"missing={sorted(missing_keys)}, unknown={sorted(unknown_keys)}."
        )

    normalized_kwargs = dict(model_kwargs)
    normalized_kwargs["encoder_rates"] = list(normalized_kwargs["encoder_rates"])
    normalized_kwargs["decoder_rates"] = list(normalized_kwargs["decoder_rates"])

    model = dacvae_class(**normalized_kwargs)
    model.load_state_dict(artifact["state_dict"], strict=True)
    model.metadata = dict(metadata)

    expected_hop_length = math.prod(normalized_kwargs["encoder_rates"])
    if model.hop_length != expected_hop_length:
        raise RuntimeError(
            "Loaded DACVAE has an unexpected hop length: "
            f"{model.hop_length} != {expected_hop_length}."
        )

    latent_width = _get_dacvae_latent_size(model)
    if latent_width != normalized_kwargs["codebook_dim"]:
        raise RuntimeError(
            "Loaded DACVAE has an unexpected latent width: "
            f"{latent_width} != {normalized_kwargs['codebook_dim']}."
        )

    return model


def load_dacvae(
    model_name_or_path: str | os.PathLike[str],
    *,
    backend: str = DEFAULT_DACVAE_BACKEND,
    device: Any | None = None,
    freeze: bool = False,
    verbose: bool = True,
    expected_latent_size: int | None = None,
) -> Any:
    """Load and prepare a DACVAE model.

    Both the bundled implementation and the optional ``fast-dacvae`` package
    expose the ``load``, ``encode`` and ``decode`` methods used by Vyvo Turbo.
    """
    resolved_backend = resolve_dacvae_backend(backend)
    if verbose:
        print(f"Loading DACVAE: {os.fspath(model_name_or_path)} (backend={resolved_backend})")

    dacvae_class = get_dacvae_class(resolved_backend)
    if resolved_backend == "fast":
        model = _load_fast_dacvae(dacvae_class, model_name_or_path)
    else:
        model = dacvae_class.load(os.fspath(model_name_or_path))

    if expected_latent_size is not None:
        actual_latent_size = _get_dacvae_latent_size(model)
        if actual_latent_size != expected_latent_size:
            raise ValueError(
                "DACVAE latent width does not match the EchoDiT configuration: "
                f"{actual_latent_size} != {expected_latent_size}."
            )

    if device is not None:
        model = model.to(device)
    model.eval()

    if freeze:
        model.requires_grad_(False)

    model.vyvotts_backend = resolved_backend
    return model


__all__ = [
    "DACVAE_BACKENDS",
    "DEFAULT_DACVAE_BACKEND",
    "DACVAEBackend",
    "get_dacvae_class",
    "is_fast_dacvae_available",
    "load_dacvae",
    "resolve_dacvae_backend",
]
