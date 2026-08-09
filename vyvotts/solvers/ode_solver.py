from collections.abc import Callable
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn
from tqdm import tqdm

if TYPE_CHECKING:
    from vyvotts.caching import SCMContext


def temporal_score_rescaling(v: torch.Tensor, k: float = 1.0, sigma: float = 3.0) -> torch.Tensor:
    if k == 1.0:
        return v
    std = v.std(dim=-1, keepdim=True)
    rescale_factor = k * (std + sigma / k) / (std + sigma + 1e-8)
    return v * rescale_factor


class ODESolver:
    @classmethod
    @torch.no_grad()
    def sample(
        cls,
        model: nn.Module,
        conditioning_ids: torch.Tensor,
        num_steps: int = 30,
        latent_shape: tuple = (1, 128, 640),
        solver: str = "euler",
        cfg_scale: float = 2.0,
        cfg_mode: str = "joint",
        cfg_scale_text: float | None = None,
        cfg_scale_speaker: float | None = None,
        cfg_min_t: float = 0.0,
        cfg_max_t: float = 1.0,
        initial_noise_scale: float = 1.0,
        temporal_rescale_k: float = 1.0,
        temporal_rescale_sigma: float = 3.0,
        conditioning_mask: torch.Tensor | None = None,
        speaker_latent: torch.Tensor | None = None,
        speaker_mask: torch.Tensor | None = None,
        show_progress: bool = False,
        device: torch.device | None = None,
        target_latent_std: float | None = None,
        scm_ctx: Optional["SCMContext"] = None,
        step_callback: Callable[[int, torch.Tensor], None] | None = None,
        fuse_cfg_branches: bool = False,
        language_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if device is None:
            device = next(model.parameters()).device

        batch_size = latent_shape[0]

        # Start from noise
        x = torch.randn(latent_shape, device=device) * initial_noise_scale

        # Move to device
        conditioning_ids = conditioning_ids.to(device)
        if language_ids is not None:
            if language_ids.ndim != 1 or language_ids.shape[0] != batch_size:
                raise ValueError("language_ids must have shape [batch].")
            language_ids = language_ids.to(device=device, dtype=torch.long)
        if conditioning_mask is not None:
            conditioning_mask = conditioning_mask.to(device)
        if speaker_latent is not None:
            if speaker_latent.ndim != 3:
                raise ValueError("speaker_latent must have shape [batch, latent_channels, frames].")
            if speaker_latent.shape[0] != batch_size:
                raise ValueError(
                    "speaker_latent batch size must match the generated latent batch size."
                )
            if speaker_latent.shape[-1] == 0:
                raise ValueError("speaker_latent must contain at least one frame.")
            if not torch.isfinite(speaker_latent).all():
                raise ValueError("speaker_latent contains non-finite values.")
            speaker_latent = speaker_latent.to(device)
        if speaker_mask is not None:
            if speaker_latent is None:
                raise ValueError("speaker_mask requires speaker_latent.")
            if speaker_mask.ndim != 2 or speaker_mask.shape[0] != batch_size:
                raise ValueError("speaker_mask must have shape [batch, frames or patches].")
            speaker_mask = speaker_mask.to(device=device, dtype=torch.bool)

        prepared_conditioning = None
        prepared_cfg_conditioning = None
        if fuse_cfg_branches:
            prepare_cfg = getattr(model, "prepare_fused_cfg_conditioning", None)
            if cfg_scale != 1.0 and callable(prepare_cfg):
                prepare_cfg_kwargs = {
                    "cfg_mode": cfg_mode,
                    "speaker_mask": speaker_mask,
                }
                if language_ids is not None:
                    prepare_cfg_kwargs["language_ids"] = language_ids
                prepared_cfg_conditioning = prepare_cfg(
                    conditioning_ids,
                    conditioning_mask,
                    speaker_latent,
                    **prepare_cfg_kwargs,
                )
                prepared_conditioning = prepared_cfg_conditioning.conditional
            if prepared_conditioning is None:
                prepare_conditioning = getattr(model, "prepare_inference_conditioning", None)
                if callable(prepare_conditioning):
                    prepare_kwargs = {}
                    if language_ids is not None:
                        prepare_kwargs["language_ids"] = language_ids
                    prepared_conditioning = prepare_conditioning(
                        conditioning_ids,
                        conditioning_mask,
                        speaker_latent,
                        speaker_mask,
                        **prepare_kwargs,
                    )

        def model_velocity(
            x_in: torch.Tensor,
            t_in: torch.Tensor,
            *,
            step_idx: int,
            apply_cfg: bool,
        ) -> torch.Tensor:
            if prepared_conditioning is not None:
                if apply_cfg and prepared_cfg_conditioning is not None:
                    return model.forward_with_prepared_cfg(
                        x_in,
                        t_in,
                        prepared_cfg_conditioning,
                        cfg_scale=cfg_scale,
                        cfg_scale_text=cfg_scale_text,
                        cfg_scale_speaker=cfg_scale_speaker,
                        step_idx=step_idx,
                    )
                return model.forward_prepared(x_in, t_in, prepared_conditioning)
            if apply_cfg:
                cfg_kwargs = {}
                if fuse_cfg_branches:
                    cfg_kwargs["fuse_cfg_branches"] = True
                if language_ids is not None:
                    cfg_kwargs["language_ids"] = language_ids
                return model.forward_with_cfg(
                    x_in,
                    conditioning_ids,
                    t_in,
                    cfg_scale=cfg_scale,
                    attention_mask=conditioning_mask,
                    speaker_latent=speaker_latent,
                    cfg_mode=cfg_mode,
                    cfg_scale_text=cfg_scale_text,
                    cfg_scale_speaker=cfg_scale_speaker,
                    step_idx=step_idx,
                    speaker_mask=speaker_mask,
                    **cfg_kwargs,
                )
            if speaker_latent is None:
                # Preserve compatibility with simple callable models that
                # implement only the original four-argument protocol.
                if language_ids is not None:
                    return model(
                        latents=x_in,
                        conditioning_ids=conditioning_ids,
                        timesteps=t_in,
                        attention_mask=conditioning_mask,
                        language_ids=language_ids,
                    )
                return model(x_in, conditioning_ids, t_in, conditioning_mask)
            if speaker_mask is None:
                if language_ids is not None:
                    return model(
                        latents=x_in,
                        conditioning_ids=conditioning_ids,
                        timesteps=t_in,
                        attention_mask=conditioning_mask,
                        speaker_latent=speaker_latent,
                        use_cfg_dropout=False,
                        language_ids=language_ids,
                    )
                return model(
                    x_in,
                    conditioning_ids,
                    t_in,
                    conditioning_mask,
                    speaker_latent,
                    False,
                )
            model_kwargs = {
                "latents": x_in,
                "conditioning_ids": conditioning_ids,
                "timesteps": t_in,
                "attention_mask": conditioning_mask,
                "speaker_latent": speaker_latent,
                "use_cfg_dropout": False,
                "speaker_mask": speaker_mask,
            }
            if language_ids is not None:
                model_kwargs["language_ids"] = language_ids
            return model(**model_kwargs)

        dt = 1.0 / num_steps

        # Pre-compute timesteps on GPU
        timesteps = torch.linspace(0, 1 - dt, num_steps, device=device)
        half_timesteps = timesteps + dt / 2 if solver in ("midpoint", "rk4") else None
        next_timesteps = timesteps + dt if solver in ("heun", "rk4") else None

        iterator = range(num_steps)
        if show_progress:
            iterator = tqdm(iterator, desc="Generating")

        # Reset SCM context if provided
        if scm_ctx is not None:
            scm_ctx.reset()

        if solver == "euler":
            # Optimized Euler: pre-computed timesteps with SCM-based step skipping
            for i in iterator:
                # Keep the CFG decision on the host. Calling ``.item()`` on the
                # CUDA timestep here serialized every solver step with the CPU.
                t = i * dt
                t_tensor = timesteps[i].unsqueeze(0).expand(batch_size)

                apply_cfg = cfg_min_t <= t <= cfg_max_t and cfg_scale != 1.0

                if scm_ctx is not None and not scm_ctx.is_compute_step(i):
                    # Cache step: predict velocity, skip model forward entirely
                    v = scm_ctx.predictor.predict()
                    scm_ctx.cached_steps += 1
                else:
                    # Compute step: run model normally
                    v = model_velocity(
                        x,
                        t_tensor,
                        step_idx=i,
                        apply_cfg=apply_cfg,
                    )
                    # Update predictor with computed velocity
                    if scm_ctx is not None:
                        scm_ctx.predictor.update(v)

                if temporal_rescale_k != 1.0:
                    v = temporal_score_rescaling(
                        v, k=temporal_rescale_k, sigma=temporal_rescale_sigma
                    )

                if scm_ctx is not None:
                    scm_ctx.total_steps += 1

                x = x + dt * v
                if step_callback is not None:
                    step_callback(i, x)

        elif solver == "midpoint":
            assert half_timesteps is not None
            for i in iterator:
                t = i * dt
                t_tensor = timesteps[i].expand(batch_size)
                t_half_tensor = half_timesteps[i].expand(batch_size)

                apply_cfg = cfg_min_t <= t <= cfg_max_t and cfg_scale != 1.0
                v1 = model_velocity(
                    x,
                    t_tensor,
                    step_idx=i,
                    apply_cfg=apply_cfg,
                )
                if temporal_rescale_k != 1.0:
                    v1 = temporal_score_rescaling(
                        v1, k=temporal_rescale_k, sigma=temporal_rescale_sigma
                    )

                t_half = t + dt / 2
                apply_cfg_half = cfg_min_t <= t_half <= cfg_max_t and cfg_scale != 1.0
                v2 = model_velocity(
                    x + dt / 2 * v1,
                    t_half_tensor,
                    step_idx=i,
                    apply_cfg=apply_cfg_half,
                )
                if temporal_rescale_k != 1.0:
                    v2 = temporal_score_rescaling(
                        v2, k=temporal_rescale_k, sigma=temporal_rescale_sigma
                    )

                x = x + dt * v2
                if step_callback is not None:
                    step_callback(i, x)

        elif solver == "heun":
            assert next_timesteps is not None
            # Note: Caching not implemented for Heun solver (predictor-corrector)
            for i in iterator:
                t = i * dt
                t_tensor = timesteps[i].expand(batch_size)
                t_next_tensor = next_timesteps[i].expand(batch_size)

                apply_cfg = cfg_min_t <= t <= cfg_max_t and cfg_scale != 1.0

                # Predictor
                v1 = model_velocity(
                    x,
                    t_tensor,
                    step_idx=i,
                    apply_cfg=apply_cfg,
                )

                if temporal_rescale_k != 1.0:
                    v1 = temporal_score_rescaling(
                        v1, k=temporal_rescale_k, sigma=temporal_rescale_sigma
                    )

                x_pred = x + dt * v1

                # Corrector
                t_next = t + dt
                apply_cfg_next = cfg_min_t <= t_next <= cfg_max_t and cfg_scale != 1.0

                v2 = model_velocity(
                    x_pred,
                    t_next_tensor,
                    step_idx=i + 1,
                    apply_cfg=apply_cfg_next,
                )

                if temporal_rescale_k != 1.0:
                    v2 = temporal_score_rescaling(
                        v2, k=temporal_rescale_k, sigma=temporal_rescale_sigma
                    )

                x = x + dt * (v1 + v2) / 2
                if step_callback is not None:
                    step_callback(i, x)

        elif solver == "rk4":
            assert half_timesteps is not None and next_timesteps is not None
            for i in iterator:
                t = i * dt
                t_tensor = timesteps[i].expand(batch_size)
                t_half_tensor = half_timesteps[i].expand(batch_size)
                t_next_tensor = next_timesteps[i].expand(batch_size)

                def get_velocity(x_in, t_in, time_value):
                    apply_cfg = cfg_min_t <= time_value <= cfg_max_t and cfg_scale != 1.0
                    v = model_velocity(
                        x_in,
                        t_in,
                        step_idx=i,
                        apply_cfg=apply_cfg,
                    )
                    if temporal_rescale_k != 1.0:
                        v = temporal_score_rescaling(
                            v, k=temporal_rescale_k, sigma=temporal_rescale_sigma
                        )
                    return v

                k1 = get_velocity(x, t_tensor, t)
                k2 = get_velocity(x + dt / 2 * k1, t_half_tensor, t + dt / 2)
                k3 = get_velocity(x + dt / 2 * k2, t_half_tensor, t + dt / 2)
                k4 = get_velocity(x + dt * k3, t_next_tensor, t + dt)

                x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                if step_callback is not None:
                    step_callback(i, x)

        else:
            raise ValueError(f"Unknown solver: {solver}")

        # Rescale latents
        if target_latent_std is not None and target_latent_std > 0:
            current_std = x.std()
            # Preserve the zero-variance behavior without converting a CUDA
            # boolean to a Python bool (which would force a device sync).
            scale = torch.where(
                current_std > 1e-6,
                target_latent_std / current_std.clamp_min(1e-6),
                torch.ones_like(current_std),
            )
            x = x * scale

        return x
