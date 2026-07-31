"""Low-step inference built on the shared Vyvo TTS runtime."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from vyvotts.caching import create_scm_context
from vyvotts.checkpoint import DEFAULT_DACVAE_HF_ID, MAIN_MODEL_HF_ID
from vyvotts.configuration import GenerationConfig, load_inference_settings
from vyvotts.dacvae import DACVAE_BACKENDS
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
        cache_mode: str = "none",
        prefer_ema: bool = True,
        max_reference_seconds: float = 30.0,
    ):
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
        selected = config or self.generation_profile("fast")
        selected = selected.with_overrides(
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

        effective_cache_mode = cache_mode or self.cache_mode
        scm_ctx = None
        if effective_cache_mode != "none" and selected.solver == "euler":
            scm_ctx = create_scm_context(
                mask_policy=effective_cache_mode,
                num_steps=selected.num_steps,
                predictor_order=predictor_order,
            )

        effective_cfg = self._effective_cfg(
            cfg_scale=selected.cfg_scale,
            cfg_mode=selected.cfg_mode,
            cfg_scale_text=selected.cfg_scale_text,
            cfg_scale_speaker=selected.cfg_scale_speaker,
            speaker_latent=resolved_speaker,
        )
        effective_cfg_scale, effective_cfg_mode, text_scale, speaker_scale = effective_cfg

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


def build_parser() -> argparse.ArgumentParser:
    """Build the meaningful low-step inference CLI."""
    settings = load_inference_settings()
    parser = argparse.ArgumentParser(description="Run low-step Vyvo Turbo inference")
    parser.add_argument(
        "--checkpoint",
        default=MAIN_MODEL_HF_ID,
        help=(
            "Local EchoDiT checkpoint/snapshot or Hugging Face model ID "
            f"(default: {MAIN_MODEL_HF_ID})"
        ),
    )
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, default=Path("realtime-output.wav"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--profile",
        choices=tuple(settings.profiles),
        default="fast",
        help="Meaningful generation profile (default: fast)",
    )
    parser.add_argument("--num-steps", type=int, help="Override the profile step count")
    parser.add_argument(
        "--solver",
        choices=("euler", "heun", "rk4"),
        help="Override the profile solver",
    )
    parser.add_argument("--duration", type=float)
    parser.add_argument("--compile", action="store_true", dest="compile_model")
    parser.add_argument(
        "--cache-mode",
        choices=("none", "fast", "ultra"),
        default="none",
    )
    parser.add_argument("--dacvae-model", default=DEFAULT_DACVAE_HF_ID)
    parser.add_argument("--dacvae-backend", choices=DACVAE_BACKENDS, default="bundled")
    parser.add_argument("--reference-audio", type=Path)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--base-weights", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = (
        load_inference_settings()
        .profile(args.profile)
        .with_overrides(
            num_steps=args.num_steps,
            solver=args.solver,
        )
    )
    tts = RealtimeTTSInference(
        flow_model_path=args.checkpoint,
        dacvae_model=args.dacvae_model,
        dacvae_backend=args.dacvae_backend,
        device=args.device,
        compile_model=args.compile_model,
        cache_mode=args.cache_mode,
        prefer_ema=not args.base_weights,
    )
    torch.manual_seed(args.seed)
    if tts.device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    audio, timings = tts.synthesize_fast(
        args.text,
        config=config,
        duration=args.duration,
        reference_audio=args.reference_audio,
        return_timing=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tts.save_audio(audio, str(args.output))
    print(f"Saved {len(audio) / tts.sample_rate:.2f}s audio to {args.output}")
    print(f"Generation time: {timings['total']:.3f}s")
    print(f"TTFT (first latent step, not streamable audio): {timings['ttft']:.3f}s")
    print(f"TTFA (complete waveform): {timings['ttfa']:.3f}s")


if __name__ == "__main__":
    main()
