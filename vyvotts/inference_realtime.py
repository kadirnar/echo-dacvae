"""Low-step inference built on the shared Vyvo TTS runtime."""

from __future__ import annotations

import time
from contextlib import nullcontext

import torch

from vyvotts.caching import CacheDiTSession, CacheDiTStats, create_scm_context
from vyvotts.checkpoint import DEFAULT_DACVAE_HF_ID, MAIN_MODEL_HF_ID
from vyvotts.configuration import GenerationConfig, validate_cache_dit_options
from vyvotts.inference import AudioReference, FlowMatchingTTSInference
from vyvotts.solvers.ode_solver import ODESolver


class RealtimeTTSInference(FlowMatchingTTSInference):
    """Shared TTS runtime with low-step profiles and synchronized latency data."""

    def __init__(
        self,
        flow_model_path: str = MAIN_MODEL_HF_ID,
        dacvae_model: str = DEFAULT_DACVAE_HF_ID,
        dacvae_backend: str = "bundled",
        device: str = "cuda",
        compile_model: bool = False,
        compile_mode: str = "reduce-overhead",
        latent_size: int = 128,
        model_size: int = 1024,
        num_layers: int = 24,
        num_heads: int = 16,
        intermediate_size: int = 4096,
        text_vocab_size: int | None = None,
        text_num_layers: int = 6,
        speaker_patch_size: int | None = None,
        speaker_model_size: int = 512,
        speaker_num_layers: int = 4,
        speaker_num_heads: int = 8,
        speaker_intermediate_size: int = 2048,
        use_speaker_conditioning: bool | None = None,
        cache_mode: str | None = None,
        prefer_ema: bool = True,
        max_reference_seconds: float = 30.0,
    ):
        if compile_model and cache_mode == "cache_dit":
            raise ValueError("compile_model and Cache-DiT turbo mode cannot be enabled together.")
        super().__init__(
            flow_model_path=flow_model_path,
            dacvae_model=dacvae_model,
            dacvae_backend=dacvae_backend,
            device=device,
            latent_size=latent_size,
            model_size=model_size,
            num_layers=num_layers,
            num_heads=num_heads,
            intermediate_size=intermediate_size,
            text_vocab_size=text_vocab_size,
            text_num_layers=text_num_layers,
            speaker_patch_size=speaker_patch_size,
            speaker_model_size=speaker_model_size,
            speaker_num_layers=speaker_num_layers,
            speaker_num_heads=speaker_num_heads,
            speaker_intermediate_size=speaker_intermediate_size,
            use_speaker_conditioning=use_speaker_conditioning,
            prefer_ema=prefer_ema,
            max_reference_seconds=max_reference_seconds,
        )
        self.compile_model = compile_model
        self.cache_mode = cache_mode

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        if compile_model:
            self._enable_compilation(compile_mode)

    def _enable_compilation(self, compile_mode: str) -> None:
        """Enable the optional experimental TorchInductor path."""
        print(f"\nCompiling models with torch.compile (mode={compile_mode})...")
        original_model = self.flow_model
        original_decode = self._decode
        try:
            self.flow_model = torch.compile(self.flow_model, mode=compile_mode)
            self._decode = torch.compile(self._decode, mode=compile_mode)
            config = self.generation_profile("fast")
            self.synthesize_fast(
                "Compilation warmup.",
                config=config,
                duration=1.5,
                return_timing=False,
            )
        except Exception as exc:
            self.flow_model = original_model
            self._decode = original_decode
            self.compile_model = False
            raise RuntimeError(
                "torch.compile could not compile this model/codec combination. "
                "Run without compile_model; eager FP32/TF32 is the supported path."
            ) from exc

    @torch.no_grad()
    def synthesize_fast(
        self,
        text: str,
        *,
        config: GenerationConfig | None = None,
        num_steps: int | None = None,
        solver: str | None = None,
        cfg_scale: float | None = None,
        cfg_mode: str | None = None,
        cfg_scale_text: float | None = None,
        cfg_scale_speaker: float | None = None,
        cfg_min_t: float | None = None,
        cfg_max_t: float | None = None,
        initial_noise_scale: float | None = None,
        target_latent_std: float | None = None,
        temporal_rescale_k: float | None = None,
        temporal_rescale_sigma: float | None = None,
        duration: float | None = None,
        return_timing: bool = False,
        cache_mode: str | None = None,
        predictor_order: int = 1,
        reference_audio: AudioReference | None = None,
        reference_sample_rate: int | None = None,
        speaker_latent: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Synthesize with a meaningful low-step profile and optional timings."""
        profile_config = config or self.generation_profile("fast")
        effective_cache_mode = (
            cache_mode
            if cache_mode is not None
            else self.cache_mode
            if self.cache_mode is not None
            else profile_config.cache_mode
        )
        config_cache_mode = (
            effective_cache_mode if effective_cache_mode in ("none", "cache_dit") else "none"
        )
        selected = profile_config.with_overrides(
            num_steps=num_steps,
            solver=solver,
            cfg_scale=cfg_scale,
            cfg_mode=cfg_mode,
            cfg_scale_text=cfg_scale_text,
            cfg_scale_speaker=cfg_scale_speaker,
            cfg_min_t=cfg_min_t,
            cfg_max_t=cfg_max_t,
            initial_noise_scale=initial_noise_scale,
            target_latent_std=target_latent_std,
            temporal_rescale_k=temporal_rescale_k,
            temporal_rescale_sigma=temporal_rescale_sigma,
            cache_mode=config_cache_mode,
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        request_started_at = time.perf_counter()
        timings: dict[str, float] = {}

        conditioning_started_at = time.perf_counter()
        conditioning_ids = self._prepare_conditioning(text)
        resolved_speaker = self._resolve_speaker_latent(
            reference_audio=reference_audio,
            reference_sample_rate=reference_sample_rate,
            speaker_latent=speaker_latent,
        )
        timings["conditioning"] = time.perf_counter() - conditioning_started_at

        estimated_duration = self.estimate_duration(text, duration)
        num_frames = int(estimated_duration * self.frame_rate)
        latent_shape = (1, self.latent_size, num_frames)

        effective_cfg = self._effective_cfg(
            cfg_scale=selected.cfg_scale,
            cfg_mode=selected.cfg_mode,
            cfg_scale_text=selected.cfg_scale_text,
            cfg_scale_speaker=selected.cfg_scale_speaker,
            speaker_latent=resolved_speaker,
        )
        effective_cfg_scale, effective_cfg_mode, text_scale, speaker_scale = effective_cfg

        scm_ctx = None
        cache_dit_context = nullcontext(None)
        if effective_cache_mode in ("fast", "ultra"):
            if selected.solver != "euler":
                raise ValueError("Solver-level caching requires the Euler solver.")
            scm_ctx = create_scm_context(
                mask_policy=effective_cache_mode,
                num_steps=selected.num_steps,
                predictor_order=predictor_order,
            )
        elif effective_cache_mode == "cache_dit":
            validate_cache_dit_options(
                num_steps=selected.num_steps,
                solver=selected.solver,
                cfg_scale=effective_cfg_scale,
                cfg_mode=effective_cfg_mode,
                cfg_min_t=selected.cfg_min_t,
                cfg_max_t=selected.cfg_max_t,
            )
            if self.compile_model:
                raise RuntimeError(
                    "Cache-DiT turbo mode cannot be combined with compile_model yet."
                )
            cache_dit_context = CacheDiTSession(
                self.flow_model,
                num_steps=selected.num_steps,
            )
        elif effective_cache_mode != "none":
            raise ValueError("cache_mode must be 'none', 'cache_dit', 'fast', or 'ultra'.")

        ode_started_at = time.perf_counter()
        first_step_finished_at = None
        first_step_recorded = False
        ode_start_event = None
        first_step_event = None
        if return_timing and self.device.type == "cuda":
            ode_start_event = torch.cuda.Event(enable_timing=True)
            first_step_event = torch.cuda.Event(enable_timing=True)
            ode_start_event.record()

        def record_first_step(step_idx: int, latents: torch.Tensor) -> None:
            del latents
            nonlocal first_step_finished_at, first_step_recorded
            if step_idx != 0 or first_step_recorded:
                return
            if self.device.type == "cuda":
                assert first_step_event is not None
                first_step_event.record()
            else:
                first_step_finished_at = time.perf_counter()
            first_step_recorded = True

        with cache_dit_context as cache_dit_session:
            generated_latents = ODESolver.sample(
                model=self.flow_model,
                conditioning_ids=conditioning_ids,
                num_steps=selected.num_steps,
                latent_shape=latent_shape,
                solver=selected.solver,
                cfg_scale=effective_cfg_scale,
                cfg_mode=effective_cfg_mode,
                cfg_scale_text=text_scale,
                cfg_scale_speaker=speaker_scale,
                cfg_min_t=selected.cfg_min_t,
                cfg_max_t=selected.cfg_max_t,
                initial_noise_scale=selected.initial_noise_scale,
                temporal_rescale_k=selected.temporal_rescale_k,
                temporal_rescale_sigma=selected.temporal_rescale_sigma,
                target_latent_std=selected.target_latent_std,
                conditioning_mask=None,
                speaker_latent=resolved_speaker,
                fuse_cfg_branches=effective_cache_mode == "cache_dit",
                show_progress=False,
                device=self.device,
                scm_ctx=scm_ctx,
                step_callback=record_first_step if return_timing else None,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        timings["ode_sampling"] = time.perf_counter() - ode_started_at

        if scm_ctx is not None:
            timings["cached_steps"] = float(scm_ctx.cached_steps)
            timings["total_steps"] = float(scm_ctx.total_steps)
            timings["cache_ratio"] = scm_ctx.cache_ratio
            self.last_cache_stats = CacheDiTStats(
                cached_steps=scm_ctx.cached_steps,
                executed_steps=scm_ctx.total_steps,
            )
        elif isinstance(cache_dit_session, CacheDiTSession):
            self.last_cache_stats = cache_dit_session.stats
            timings["cached_steps"] = float(cache_dit_session.stats.cached_steps)
            timings["total_steps"] = float(cache_dit_session.stats.executed_steps)
            timings["cache_ratio"] = cache_dit_session.stats.cache_ratio
            timings["baseline_block_calls"] = float(cache_dit_session.stats.baseline_block_calls)
            timings["estimated_block_calls"] = float(cache_dit_session.stats.estimated_block_calls)
            timings["block_work_reduction"] = cache_dit_session.stats.block_work_reduction
        else:
            self.last_cache_stats = CacheDiTStats()

        # This global-flow model emits no streamable token or audio before
        # integration finishes. TTFT is an internal first-step milestone.
        if ode_start_event is not None and first_step_event is not None and first_step_recorded:
            timings["ttft"] = (
                ode_started_at
                - request_started_at
                + ode_start_event.elapsed_time(first_step_event) / 1000.0
            )
        elif first_step_finished_at is not None:
            timings["ttft"] = first_step_finished_at - request_started_at

        decode_started_at = time.perf_counter()
        audio = self._decode(generated_latents)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        timings["decoding"] = time.perf_counter() - decode_started_at

        transfer_started_at = time.perf_counter()
        audio = audio.squeeze().cpu()
        timings["output_transfer"] = time.perf_counter() - transfer_started_at
        timings["ttfa"] = time.perf_counter() - request_started_at
        timings["total"] = timings["ttfa"]
        timings["audio_duration"] = audio.numel() / self.sample_rate

        if return_timing:
            return audio, timings
        return audio
