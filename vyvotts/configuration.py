"""Typed, packaged inference configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import resources
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on Python 3.10
    import tomli as tomllib

SOLVERS = ("euler", "midpoint", "heun", "rk4")
SOLVER_NFE_PER_STEP = {
    "euler": 1,
    "midpoint": 2,
    "heun": 2,
    "rk4": 4,
}
CFG_MODES = ("joint", "independent", "alternating")
CACHE_MODES = ("none", "cache_dit")
CACHE_DIT_MIN_STEPS = 8


def validate_cache_dit_options(
    *,
    num_steps: int,
    solver: str,
    cfg_scale: float,
    cfg_mode: str,
    cfg_min_t: float,
    cfg_max_t: float,
) -> None:
    """Validate the fixed-shape solver path required by Cache-DiT."""
    if num_steps < CACHE_DIT_MIN_STEPS:
        raise ValueError(f"Cache-DiT turbo mode requires at least {CACHE_DIT_MIN_STEPS} steps.")
    if solver != "euler":
        raise ValueError("Cache-DiT turbo mode currently requires the Euler solver.")
    if cfg_scale != 1.0:
        if cfg_mode == "alternating":
            raise ValueError("Cache-DiT turbo mode does not support alternating CFG.")
        if cfg_min_t != 0.0 or cfg_max_t != 1.0:
            raise ValueError(
                "Cache-DiT requires a fixed CFG batch; use cfg_min_t=0 and cfg_max_t=1."
            )


@dataclass(frozen=True)
class DurationConfig:
    """Rules used when an output duration is not supplied explicitly."""

    seconds_per_character: float
    minimum_seconds: float
    maximum_seconds: float

    def estimate(self, text: str, explicit_duration: float | None = None) -> float:
        """Return a bounded duration suitable for the requested text."""
        if explicit_duration is not None:
            if explicit_duration < self.minimum_seconds:
                raise ValueError(
                    f"duration must be at least the configured minimum of "
                    f"{self.minimum_seconds:g} seconds."
                )
            if explicit_duration > self.maximum_seconds:
                raise ValueError(
                    f"duration cannot exceed the configured maximum of "
                    f"{self.maximum_seconds:g} seconds."
                )
            return explicit_duration

        estimate = max(len(text.strip()) * self.seconds_per_character, self.minimum_seconds)
        return min(estimate, self.maximum_seconds)


@dataclass(frozen=True)
class GenerationConfig:
    """All numerical choices that define one ODE generation profile."""

    name: str
    num_steps: int
    solver: str
    cfg_scale: float
    cfg_mode: str
    cfg_scale_text: float
    cfg_scale_speaker: float
    cfg_min_t: float
    cfg_max_t: float
    initial_noise_scale: float
    temporal_rescale_k: float
    temporal_rescale_sigma: float
    target_latent_std: float
    cache_mode: str = "none"

    def __post_init__(self) -> None:
        if self.num_steps <= 0:
            raise ValueError("num_steps must be positive.")
        if self.solver not in SOLVERS:
            raise ValueError(f"Unknown solver {self.solver!r}; expected one of {SOLVERS}.")
        if self.cfg_mode not in CFG_MODES:
            raise ValueError(f"Unknown CFG mode {self.cfg_mode!r}; expected one of {CFG_MODES}.")
        if self.cache_mode not in CACHE_MODES:
            raise ValueError(
                f"Unknown cache mode {self.cache_mode!r}; expected one of {CACHE_MODES}."
            )
        if not 0 <= self.cfg_min_t <= self.cfg_max_t <= 1:
            raise ValueError("CFG bounds must satisfy 0 <= cfg_min_t <= cfg_max_t <= 1.")
        if self.initial_noise_scale <= 0:
            raise ValueError("initial_noise_scale must be positive.")
        if self.target_latent_std <= 0:
            raise ValueError("target_latent_std must be positive.")
        if self.cache_mode == "cache_dit":
            validate_cache_dit_options(
                num_steps=self.num_steps,
                solver=self.solver,
                cfg_scale=self.cfg_scale,
                cfg_mode=self.cfg_mode,
                cfg_min_t=self.cfg_min_t,
                cfg_max_t=self.cfg_max_t,
            )

    def with_overrides(self, **overrides: Any) -> "GenerationConfig":
        """Return a validated copy with non-None overrides applied."""
        selected = {key: value for key, value in overrides.items() if value is not None}
        return replace(self, **selected)


@dataclass(frozen=True)
class InferenceSettings:
    """Packaged model, codec, duration, and generation settings."""

    model: dict[str, Any]
    codec: dict[str, Any]
    optimization: dict[str, Any]
    duration: DurationConfig
    profiles: dict[str, GenerationConfig]

    def profile(self, name: str) -> GenerationConfig:
        """Return a named generation profile with a useful error for typos."""
        try:
            return self.profiles[name]
        except KeyError as exc:
            choices = ", ".join(sorted(self.profiles))
            raise ValueError(
                f"Unknown inference profile {name!r}. Expected one of: {choices}."
            ) from exc


@lru_cache(maxsize=1)
def load_inference_settings() -> InferenceSettings:
    """Load the packaged TOML configuration once per process."""
    resource = resources.files("vyvotts.configs").joinpath("inference.toml")
    with resource.open("rb") as handle:
        raw = tomllib.load(handle)

    profiles = {
        name: GenerationConfig(name=name, **values) for name, values in raw["profiles"].items()
    }
    return InferenceSettings(
        model=dict(raw["model"]),
        codec=dict(raw["codec"]),
        optimization=dict(raw["optimization"]),
        duration=DurationConfig(**raw["duration"]),
        profiles=profiles,
    )


__all__ = [
    "CACHE_DIT_MIN_STEPS",
    "CACHE_MODES",
    "CFG_MODES",
    "SOLVERS",
    "SOLVER_NFE_PER_STEP",
    "DurationConfig",
    "GenerationConfig",
    "InferenceSettings",
    "load_inference_settings",
    "validate_cache_dit_options",
]
