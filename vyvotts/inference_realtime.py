import argparse
import os
import time
from pathlib import Path

import tiktoken
import torch
import torchaudio

from vyvotts.caching import create_scm_context
from vyvotts.dacvae import DACVAE_BACKENDS, load_dacvae
from vyvotts.models.flow_matching import create_flow_matching_echodit
from vyvotts.solvers.ode_solver import ODESolver
from vyvotts.tokenization import TOTAL_VOCAB_SIZE, encode_tts_text


class RealtimeTTSInference:
    """
    Real-time optimized inference pipeline for EchoDiT Flow Matching TTS.
    Includes torch.compile support and warmup mechanism.
    """

    def __init__(
        self,
        flow_model_path: str,
        dacvae_model: str = "facebook/dacvae-watermarked",
        dacvae_backend: str = "bundled",
        device: str = "cuda",
        compile_model: bool = True,
        compile_mode: str = "reduce-overhead",
        latent_size: int = 128,
        model_size: int = 1024,
        num_layers: int = 24,
        num_heads: int = 16,
        intermediate_size: int = 4096,
        text_vocab_size: int = TOTAL_VOCAB_SIZE,
        text_num_layers: int = 6,
        speaker_patch_size: int = 4,
        speaker_model_size: int = 512,
        speaker_num_layers: int = 4,
        speaker_num_heads: int = 8,
        speaker_intermediate_size: int = 2048,
        use_speaker_conditioning: bool = True,
        cache_mode: str = "none",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.compile_model = compile_model
        self.cache_mode = cache_mode
        self.latent_size = latent_size

        print("Loading standalone tokenizer: tiktoken cl100k_base")
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

        print("\nCreating EchoDiT model for real-time inference...")
        self.flow_model = create_flow_matching_echodit(
            latent_size=latent_size,
            model_size=model_size,
            num_layers=num_layers,
            num_heads=num_heads,
            intermediate_size=intermediate_size,
            text_vocab_size=text_vocab_size,
            text_model_size=768,
            text_num_layers=text_num_layers,
            text_num_heads=12,
            text_intermediate_size=3072,
            speaker_patch_size=speaker_patch_size,
            speaker_model_size=speaker_model_size,
            speaker_num_layers=speaker_num_layers,
            speaker_num_heads=speaker_num_heads,
            speaker_intermediate_size=speaker_intermediate_size,
            cfg_dropout=0.1,
            use_speaker_conditioning=use_speaker_conditioning,
        )

        print(f"\nLoading EchoDiT checkpoint: {flow_model_path}")
        if not os.path.exists(flow_model_path):
            raise FileNotFoundError(f"Checkpoint not found: {flow_model_path}")

        if "_ema" in flow_model_path or "ema_model" in flow_model_path:
            print("Detected EMA checkpoint (partial weights)")
            base_model_path = flow_model_path.replace("_ema", "").replace(
                "ema_model", "pytorch_model"
            )
            if os.path.exists(base_model_path):
                print(f"Loading base model first: {base_model_path}")
                base_state_dict = torch.load(
                    base_model_path,
                    map_location="cpu",
                    weights_only=True,
                )
                self.flow_model.load_state_dict(base_state_dict)
                print(f"Applying EMA weights: {flow_model_path}")
                ema_state_dict = torch.load(
                    flow_model_path,
                    map_location="cpu",
                    weights_only=True,
                )
                self.flow_model.load_state_dict(ema_state_dict, strict=False)
            else:
                state_dict = torch.load(
                    flow_model_path,
                    map_location="cpu",
                    weights_only=True,
                )
                self.flow_model.load_state_dict(state_dict, strict=False)
        else:
            state_dict = torch.load(
                flow_model_path,
                map_location="cpu",
                weights_only=True,
            )
            self.flow_model.load_state_dict(state_dict)

        self.flow_model.to(self.device)
        self.flow_model.eval()

        self.dacvae = load_dacvae(
            dacvae_model,
            backend=dacvae_backend,
            device=self.device,
            freeze=True,
            expected_latent_size=latent_size,
        )

        for param in self.flow_model.parameters():
            param.requires_grad = False
        # Set audio properties before compile (needed for warmup)
        self.sample_rate = self.dacvae.sample_rate
        self.hop_length = self.dacvae.hop_length
        self.frame_rate = self.sample_rate / self.hop_length

        self._decode = self.dacvae.decode
        if self.compile_model:
            print(f"\nCompiling models with torch.compile (mode={compile_mode})...")
            print("Note: This may take a minute or two for the initial compilation...")

            self.flow_model = torch.compile(self.flow_model, mode=compile_mode)
            self._decode = torch.compile(self._decode, mode=compile_mode)

            # Warmup: trigger compilation with dummy inference
            self._warmup()
            print("Model compilation and warmup complete.")
        print(f"\nReal-time TTS ready on {self.device}")
        print(f"  Sample rate: {self.sample_rate} Hz")
        print(f"  Frame rate: {self.frame_rate:.1f} frames/sec")

    def _warmup(self):
        """Run one inference pass to initialize compiled kernels."""
        print("Running warmup to trigger compilation kernels...")
        dummy_text = "Hello world"
        try:
            with torch.no_grad():
                # Disable caching during warmup to ensure full compilation
                self.synthesize_fast(dummy_text, num_steps=50, solver="euler", cache_mode="none")
        except Exception as e:
            print(f"Warmup failed (non-critical): {e}")

    def _prepare_conditioning(self, text: str) -> torch.Tensor:
        """Prepare conditioning tensor from text."""
        conditioning_ids = encode_tts_text(text, self.tokenizer)
        return torch.tensor([conditioning_ids], dtype=torch.long, device=self.device)

    @torch.no_grad()
    def synthesize_fast(
        self,
        text: str,
        num_steps: int = 16,
        solver: str = "euler",
        cfg_scale: float = 1.5,
        cfg_mode: str = "independent",
        cfg_scale_text: float | None = 2.0,
        cfg_scale_speaker: float | None = 1.5,
        cfg_min_t: float = 0.2,
        cfg_max_t: float = 0.9,
        initial_noise_scale: float = 0.9,
        target_latent_std: float | None = 0.74,
        duration: float | None = None,
        return_timing: bool = False,
        # SCM caching options (uses cache_dit.steps_mask)
        cache_mode: str | None = None,  # Override instance cache_mode
        predictor_order: int = 1,  # TaylorSeer order (0=reuse, 1=linear)
    ) -> torch.Tensor:
        """Fast synthesis optimized for real-time use.

        Args:
            text: Input text to synthesize
            num_steps: Number of ODE solver steps (default 16)
            solver: ODE solver type ("euler", "heun", "rk4")
            cfg_scale: Classifier-free guidance scale
            cfg_mode: CFG mode ("joint", "independent", "alternating")
            cfg_scale_text: Text guidance scale (for independent mode)
            cfg_scale_speaker: Speaker guidance scale (for independent mode)
            cfg_min_t: Min timestep for CFG application
            cfg_max_t: Max timestep for CFG application
            initial_noise_scale: Initial noise scaling
            target_latent_std: Target latent standard deviation
            duration: Target audio duration in seconds
            return_timing: Return timing dict along with audio
            cache_mode: SCM policy ("none", "fast", "ultra"). Defaults to instance setting.
            predictor_order: TaylorSeer extrapolation order (0=reuse, 1=linear)

        Returns:
            Audio tensor, or tuple of (audio, timings) if return_timing=True
        """
        timings = {}

        # Conditioning preparation
        t_start = time.perf_counter()
        conditioning_ids = self._prepare_conditioning(text)
        timings["conditioning"] = time.perf_counter() - t_start

        if duration is None:
            estimated_duration = max(len(text) * 0.08, 1.0)
        else:
            estimated_duration = duration

        num_frames = int(estimated_duration * self.frame_rate)
        latent_shape = (1, self.latent_size, num_frames)

        # Create SCM context
        scm_ctx = None
        effective_cache_mode = cache_mode or self.cache_mode
        if effective_cache_mode != "none" and solver == "euler":
            scm_ctx = create_scm_context(
                mask_policy=effective_cache_mode,
                num_steps=num_steps,
                predictor_order=predictor_order,
            )

        # ODE sampling
        t_ode_start = time.perf_counter()
        generated_latents = ODESolver.sample(
            model=self.flow_model,
            conditioning_ids=conditioning_ids,
            num_steps=num_steps,
            latent_shape=latent_shape,
            solver=solver,
            cfg_scale=cfg_scale,
            cfg_mode=cfg_mode,
            cfg_scale_text=cfg_scale_text,
            cfg_scale_speaker=cfg_scale_speaker,
            cfg_min_t=cfg_min_t,
            cfg_max_t=cfg_max_t,
            initial_noise_scale=initial_noise_scale,
            temporal_rescale_k=1.0,
            temporal_rescale_sigma=3.0,
            target_latent_std=target_latent_std,
            conditioning_mask=None,
            show_progress=False,
            device=self.device,
            scm_ctx=scm_ctx,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        timings["ode_sampling"] = time.perf_counter() - t_ode_start

        # Record SCM caching statistics
        if scm_ctx is not None:
            timings["cached_steps"] = scm_ctx.cached_steps
            timings["total_steps"] = scm_ctx.total_steps
            timings["cache_ratio"] = scm_ctx.cache_ratio

        # TTFT: Time to first frame (conditioning + first ODE step)
        timings["ttft"] = timings["conditioning"] + (timings["ode_sampling"] / num_steps)

        # Decoding
        t_decode_start = time.perf_counter()
        audio = self._decode(generated_latents)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        timings["decoding"] = time.perf_counter() - t_decode_start

        # Total time
        timings["total"] = timings["conditioning"] + timings["ode_sampling"] + timings["decoding"]

        audio = audio.squeeze().cpu()

        if return_timing:
            return audio, timings
        return audio

    def _split_text(self, text: str, chunk_size: int, overlap: int) -> list[str]:
        """Split text into chunks at sentence boundaries when possible."""
        chunks = []
        remaining = text
        while remaining:
            if len(remaining) <= chunk_size:
                chunks.append(remaining)
                break
            split_point = chunk_size
            for punct in [". ", "! ", "? ", ", ", "; ", " "]:
                idx = remaining[:chunk_size].rfind(punct)
                if idx > chunk_size // 2:
                    split_point = idx + len(punct)
                    break
            chunk = remaining[:split_point].strip()
            if chunk:
                chunks.append(chunk)
            remaining = (
                remaining[split_point - overlap :].strip()
                if overlap
                else remaining[split_point:].strip()
            )
        return chunks

    def save_audio(self, audio: torch.Tensor, path: str):
        """Save audio tensor to file."""
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)
        torchaudio.save(path, audio, self.sample_rate)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the low-step Vyvo Turbo inference pipeline")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, default=Path("realtime-output.wav"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compile", action="store_true", dest="compile_model")
    parser.add_argument("--num-steps", type=int, default=16)
    parser.add_argument(
        "--cache-mode",
        choices=("none", "fast", "ultra"),
        default="none",
    )
    parser.add_argument(
        "--dacvae-model",
        default="facebook/dacvae-watermarked",
    )
    parser.add_argument(
        "--dacvae-backend",
        choices=DACVAE_BACKENDS,
        default="bundled",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tts = RealtimeTTSInference(
        flow_model_path=args.checkpoint,
        dacvae_model=args.dacvae_model,
        dacvae_backend=args.dacvae_backend,
        device=args.device,
        compile_model=args.compile_model,
        cache_mode=args.cache_mode,
    )
    audio, timings = tts.synthesize_fast(
        args.text,
        num_steps=args.num_steps,
        return_timing=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tts.save_audio(audio, str(args.output))
    print(f"Saved {len(audio) / tts.sample_rate:.2f}s audio to {args.output}")
    print(f"Generation time: {timings['total']:.3f}s")


if __name__ == "__main__":
    main()
