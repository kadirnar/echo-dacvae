"""
VyvoTTS Caching Module - SCM (Step Computation Mask) for ODE solvers.

Uses cache_dit.steps_mask() to generate static compute/cache schedules,
and TaylorSeer-style velocity extrapolation for cache steps. The compiled
model is called normally on compute steps and skipped entirely on cache steps.

This preserves CUDA graphs (reduce-overhead compile mode) since no hooks,
graph breaks, or CachedBlocks wrappers are involved.

Usage:
    from vyvotts.caching import create_scm_context

    scm_ctx = create_scm_context(mask_policy="ultra", num_steps=50)
    latents = ODESolver.sample(model, ..., scm_ctx=scm_ctx)

    print(f"Cached: {scm_ctx.cached_steps}/{scm_ctx.total_steps} ({scm_ctx.cache_ratio:.0%})")
"""

from dataclasses import dataclass
from typing import Optional, List

import torch


class VelocityPredictor:
    """TaylorSeer-inspired velocity extrapolation for cached ODE steps.

    Order 0: v_approx = v_last (reuse)
    Order 1: v_approx = v_last + (v_last - v_prev) (linear extrapolation)
    """

    def __init__(self, order: int = 1):
        self.order = order
        self.v_prev: Optional[torch.Tensor] = None
        self.v_last: Optional[torch.Tensor] = None

    def reset(self):
        self.v_prev = None
        self.v_last = None

    def update(self, velocity: torch.Tensor):
        """Called after each compute step."""
        self.v_prev = self.v_last
        self.v_last = velocity  # no clone — tensor is from model output, not modified in-place

    def predict(self) -> torch.Tensor:
        """Predict velocity for a cache step."""
        if self.order == 0 or self.v_prev is None:
            return self.v_last  # fallback to order 0
        # Linear extrapolation: v_next = 2*v_last - v_prev
        return 2 * self.v_last - self.v_prev


@dataclass
class SCMContext:
    """Tracks SCM state across ODE steps."""

    mask: List[int]  # 1=compute, 0=cache (from cache_dit.steps_mask)
    predictor: VelocityPredictor

    # Statistics
    total_steps: int = 0
    cached_steps: int = 0

    def reset(self):
        self.predictor.reset()
        self.total_steps = 0
        self.cached_steps = 0

    def is_compute_step(self, step_idx: int) -> bool:
        if step_idx >= len(self.mask):
            return True  # safety: always compute if beyond mask
        return self.mask[step_idx] == 1

    @property
    def cache_ratio(self) -> float:
        if self.total_steps == 0:
            return 0.0
        return self.cached_steps / self.total_steps


def create_scm_context(
    mask_policy: str = "ultra",
    num_steps: int = 50,
    predictor_order: int = 1,
) -> SCMContext:
    """Create an SCM context using cache_dit.steps_mask().

    Args:
        mask_policy: Caching policy ("fast" or "ultra")
        num_steps: Total ODE steps
        predictor_order: TaylorSeer order (0=reuse, 1=linear extrapolation)

    Returns:
        SCMContext configured with the mask and predictor
    """
    from cache_dit import steps_mask

    mask = steps_mask(mask_policy=mask_policy, total_steps=num_steps)
    predictor = VelocityPredictor(order=predictor_order)
    return SCMContext(mask=mask, predictor=predictor)


__all__ = [
    "SCMContext",
    "VelocityPredictor",
    "create_scm_context",
]
