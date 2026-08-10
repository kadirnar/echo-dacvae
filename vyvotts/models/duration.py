"""Versioned duration prediction for EchoDiT v2 checkpoints."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

ECHODIT_ARCHITECTURE_VERSION = 2
DURATION_PREDICTOR_VERSION = 1


def _masked_mean(state: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Pool a sequence without allowing padded positions to influence its mean."""
    if mask is None:
        return state.mean(dim=1)
    expected_shape = state.shape[:2]
    if tuple(mask.shape) != expected_shape:
        raise ValueError(
            f"Conditioning mask must have shape {expected_shape}; got {tuple(mask.shape)}."
        )
    mask = mask.to(device=state.device, dtype=torch.bool)
    if not bool(mask.any(dim=1).all()):
        raise ValueError("Every duration-prediction row must contain a valid conditioning token.")
    weights = mask.unsqueeze(-1).to(dtype=state.dtype)
    return (state * weights).sum(dim=1) / weights.sum(dim=1)


class DurationResidualBlock(nn.Module):
    """Small pre-normalized residual MLP used by the duration head."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.in_projection = nn.Linear(hidden_size, hidden_size * 2)
        self.out_projection = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        residual = self.norm(state)
        residual = self.out_projection(F.silu(self.in_projection(residual)))
        return state + residual


class EchoDurationPredictor(nn.Module):
    """Predict ``log1p`` DACVAE frames as a sum of non-negative token contributions."""

    def __init__(
        self,
        *,
        text_size: int,
        hidden_size: int,
        num_layers: int,
        speaker_size: int | None = None,
    ):
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("duration predictor hidden_size must be positive")
        if num_layers <= 0:
            raise ValueError("duration predictor num_layers must be positive")

        self.uses_speaker = speaker_size is not None
        self.text_projection = nn.Linear(text_size, hidden_size)
        self.speaker_projection = (
            nn.Linear(speaker_size, hidden_size, bias=False) if speaker_size is not None else None
        )
        self.blocks = nn.ModuleList(DurationResidualBlock(hidden_size) for _ in range(num_layers))
        self.output_norm = nn.LayerNorm(hidden_size)
        self.output_projection = nn.Linear(hidden_size, 1)
        nn.init.constant_(self.output_projection.bias, 9.0)

    def forward(
        self,
        text_state: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        speaker_state: torch.Tensor | None = None,
        speaker_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one log-frame prediction per batch row."""
        if text_mask is None:
            text_weights = torch.ones(
                text_state.shape[:2],
                dtype=text_state.dtype,
                device=text_state.device,
            )
        else:
            expected_shape = text_state.shape[:2]
            if tuple(text_mask.shape) != expected_shape:
                raise ValueError(
                    f"Conditioning mask must have shape {expected_shape}; "
                    f"got {tuple(text_mask.shape)}."
                )
            text_mask = text_mask.to(device=text_state.device, dtype=torch.bool)
            if not bool(text_mask.any(dim=1).all()):
                raise ValueError(
                    "Every duration-prediction row must contain a valid conditioning token."
                )
            text_weights = text_mask.to(dtype=text_state.dtype)

        state = self.text_projection(text_state)
        if self.speaker_projection is not None:
            if speaker_state is None:
                raise ValueError("This duration predictor requires speaker conditioning state.")
            speaker_condition = self.speaker_projection(
                _masked_mean(speaker_state, speaker_mask)
            ).unsqueeze(1)
            state = state + speaker_condition
        elif speaker_state is not None:
            raise ValueError("This duration predictor was not trained with speaker conditioning.")

        for block in self.blocks:
            state = block(state)
        token_frames = F.softplus(self.output_projection(self.output_norm(state))).squeeze(-1)
        total_frames = (token_frames * text_weights).sum(dim=1)
        return torch.log1p(total_frames)


__all__ = [
    "DURATION_PREDICTOR_VERSION",
    "ECHODIT_ARCHITECTURE_VERSION",
    "EchoDurationPredictor",
]
