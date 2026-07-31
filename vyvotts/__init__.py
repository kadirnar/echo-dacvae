"""Vyvo TTS public API with lazy imports for lightweight package startup."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from ._version import __version__

__author__ = "VyvoTTS Team"

_LAZY_EXPORTS = {
    "AdaLN": ("vyvotts.modules", "AdaLN"),
    "AdaLNZero": ("vyvotts.modules", "AdaLNZero"),
    "DACVAE": ("vyvotts.dacvae", "DACVAE"),
    "DACVAE_BACKENDS": ("vyvotts.dacvae", "DACVAE_BACKENDS"),
    "EchoDiT": ("vyvotts.models", "EchoDiT"),
    "FlowMatchingDataCollator": ("vyvotts.dataset.data_collator", "FlowMatchingDataCollator"),
    "FlowMatchingEchoDiT": ("vyvotts.models", "FlowMatchingEchoDiT"),
    "FlowMatchingLoss": ("vyvotts.losses", "FlowMatchingLoss"),
    "FlowMatchingTTSInference": ("vyvotts.inference", "FlowMatchingTTSInference"),
    "GenerationConfig": ("vyvotts.configuration", "GenerationConfig"),
    "ODESolver": ("vyvotts.solvers", "ODESolver"),
    "RealtimeTTSInference": ("vyvotts.inference_realtime", "RealtimeTTSInference"),
    "RotaryPositionalEncoding": ("vyvotts.modules", "RotaryPositionalEncoding"),
    "SimpleTTSCollator": ("vyvotts.dataset.data_collator", "SimpleTTSCollator"),
    "SimpleTextCollator": ("vyvotts.dataset.data_collator", "SimpleTextCollator"),
    "TimestepEmbedding": ("vyvotts.modules", "TimestepEmbedding"),
    "VoiceCloningUnsupportedError": (
        "vyvotts.inference",
        "VoiceCloningUnsupportedError",
    ),
    "create_data_collator": ("vyvotts.dataset.data_collator", "create_data_collator"),
    "create_flow_matching_echodit": ("vyvotts.models", "create_flow_matching_echodit"),
    "load_dacvae": ("vyvotts.dacvae", "load_dacvae"),
}

__all__ = [
    "__author__",
    "__version__",
    *_LAZY_EXPORTS,
]


def __getattr__(name: str) -> Any:
    """Import optional/heavy public objects only when first requested."""
    try:
        module_name, attribute_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
