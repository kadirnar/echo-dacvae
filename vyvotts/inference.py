import argparse
import math
import time
from pathlib import Path

import tiktoken
import torch
import torch.nn.functional as F
import torchaudio

from vyvotts.checkpoint import (
    DEFAULT_DACVAE_HF_ID,
    MAIN_MODEL_HF_ID,
    FlowCheckpoint,
)
from vyvotts.configuration import GenerationConfig, load_inference_settings
from vyvotts.dacvae import DACVAE_BACKENDS, load_dacvae
from vyvotts.models.flow_matching import create_flow_matching_echodit
from vyvotts.solvers.ode_solver import ODESolver
from vyvotts.tokenization import TOTAL_VOCAB_SIZE, encode_tts_text

AudioReference = str | Path | torch.Tensor


class VoiceCloningUnsupportedError(RuntimeError):
    """Raised when reference audio is used with a text-only checkpoint."""


class FlowMatchingTTSInference:
    """
    Inference pipeline for EchoDiT Flow Matching TTS.

    Generates speech audio from text using:
    1. Standalone tokenizer (text → token IDs) - tiktoken, no LLM
    2. EchoDiT (built-in text encoder processes token IDs → embeddings)
    3. ODE solver (generates latents from noise)
    4. DACVAE decoder (latents → audio)

    Args:
        flow_model_path: Path to trained EchoDiT checkpoint
        dacvae_model: DACVAE model name or path (default: "facebook/dacvae-watermarked")
        dacvae_backend: DACVAE implementation ("bundled", "fast", or "auto")
        device: Device to run on (default: "cuda")
        latent_size: DACVAE latent dimension (default: 128)
        model_size: EchoDiT hidden size (default: 1024 for 1B model)
        num_layers: Number of EchoDiT layers (default: 24 for 1B model)
        num_heads: Number of attention heads (default: 16 for 1B model)
        intermediate_size: MLP intermediate size (default: 4096 for 1B model)
        text_vocab_size: Vocabulary size (default: inferred from checkpoint)
        text_num_layers: Text encoder layers (default: 6)
        speaker_patch_size: Speaker encoder patch size (inferred for clone-capable checkpoints)
        speaker_model_size: Speaker encoder hidden size (default: 512)
        speaker_num_layers: Speaker encoder layers (default: 4)
        speaker_num_heads: Speaker encoder attention heads (default: 8)
        speaker_intermediate_size: Speaker encoder MLP size (default: 2048)
        use_speaker_conditioning: Build speaker-conditioning state (default: inferred)
    """

    def __init__(
        self,
        flow_model_path: str = MAIN_MODEL_HF_ID,
        dacvae_model: str = DEFAULT_DACVAE_HF_ID,
        dacvae_backend: str = "bundled",
        device: str = "cuda",
        # EchoDiT model config (must match training) - 1B model defaults
        latent_size: int = 128,
        model_size: int = 1024,
        num_layers: int = 24,
        num_heads: int = 16,
        intermediate_size: int = 4096,
        text_vocab_size: int | None = None,
        text_num_layers: int = 6,
        # Speaker encoder config (must match training)
        speaker_patch_size: int | None = None,  # Inferred for speaker checkpoints
        speaker_model_size: int = 512,
        speaker_num_layers: int = 4,
        speaker_num_heads: int = 8,
        speaker_intermediate_size: int = 2048,
        use_speaker_conditioning: bool | None = None,
        prefer_ema: bool = True,
        max_reference_seconds: float = 30.0,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.latent_size = latent_size
        self.max_reference_seconds = max_reference_seconds
        self.settings = load_inference_settings()
        checkpoint = FlowCheckpoint.load(flow_model_path, prefer_ema=prefer_ema)
        if text_vocab_size is None:
            text_vocab_size = checkpoint.infer_text_vocab_size(TOTAL_VOCAB_SIZE)
        checkpoint_supports_voice_cloning = checkpoint.infer_speaker_conditioning(False)
        requested_speaker_patch_size = speaker_patch_size
        if checkpoint_supports_voice_cloning:
            inferred_patch_size = checkpoint.infer_speaker_patch_size(4)
            if (
                requested_speaker_patch_size is not None
                and requested_speaker_patch_size != inferred_patch_size
            ):
                raise VoiceCloningUnsupportedError(
                    f"Checkpoint speaker patch size is {inferred_patch_size}, but "
                    f"{requested_speaker_patch_size} was requested."
                )
            speaker_patch_size = inferred_patch_size
        else:
            speaker_patch_size = requested_speaker_patch_size or 4
        self.speaker_patch_size = speaker_patch_size
        if use_speaker_conditioning is None:
            use_speaker_conditioning = checkpoint_supports_voice_cloning
        elif use_speaker_conditioning and not checkpoint_supports_voice_cloning:
            raise VoiceCloningUnsupportedError(
                "The selected checkpoint was not trained with speaker conditioning. "
                "Choose a versioned speaker-conditioned checkpoint."
            )
        self.text_vocab_size = text_vocab_size
        self.supports_voice_cloning = bool(use_speaker_conditioning)
        self.checkpoint_path = checkpoint.path

        # Load standalone tokenizer (tiktoken - NOT from any LLM)
        print("Loading standalone tokenizer: tiktoken cl100k_base")
        print("(No LLM model involved - just text → token ID conversion)")
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

        # Create EchoDiT model with built-in text encoder
        print("\nCreating EchoDiT model...")
        print(f"EchoDiT has a built-in {text_num_layers}-layer text encoder")
        print(f"Speaker encoder: patch_size={speaker_patch_size}")
        self.flow_model = create_flow_matching_echodit(
            latent_size=latent_size,
            model_size=model_size,
            num_layers=num_layers,
            num_heads=num_heads,
            intermediate_size=intermediate_size,  # Use explicit parameter
            text_vocab_size=text_vocab_size,
            text_model_size=768,
            text_num_layers=text_num_layers,
            text_num_heads=12,
            text_intermediate_size=3072,
            # Speaker encoder config
            speaker_patch_size=speaker_patch_size,
            speaker_model_size=speaker_model_size,
            speaker_num_layers=speaker_num_layers,
            speaker_num_heads=speaker_num_heads,
            speaker_intermediate_size=speaker_intermediate_size,
            cfg_dropout=0.1,
            use_speaker_conditioning=use_speaker_conditioning,
        )

        # Load checkpoint
        print(f"\nLoading EchoDiT checkpoint: {checkpoint.path}")
        checkpoint.load_into(self.flow_model)
        del checkpoint

        self.flow_model.to(self.device)
        self.flow_model.eval()

        self.dacvae = load_dacvae(
            dacvae_model,
            backend=dacvae_backend,
            device=self.device,
            freeze=True,
            expected_latent_size=latent_size,
        )

        # Freeze all parameters
        for param in self.flow_model.parameters():
            param.requires_grad = False
        # DACVAE specs
        self.sample_rate = self.dacvae.sample_rate
        self.hop_length = self.dacvae.hop_length
        self.frame_rate = self.sample_rate / self.hop_length
        self._decode = self.dacvae.decode

        print(f"\n✓ Inference pipeline ready on {self.device}")
        print(f"  Sample rate: {self.sample_rate} Hz")
        print(f"  Frame rate: {self.frame_rate:.1f} frames/sec")
        print("  Model: EchoDiT (built-in text encoder, no external LLM)")
        print("  Tokenizer: tiktoken cl100k_base (standalone)")
        print(f"  Voice cloning: {'available' if self.supports_voice_cloning else 'unavailable'}")

    def generation_profile(self, name: str = "quality") -> GenerationConfig:
        """Return one of the packaged, validated inference profiles."""
        return self.settings.profile(name)

    def _prepare_conditioning(self, text: str) -> torch.Tensor:
        if not text or not text.strip():
            raise ValueError("text must contain at least one non-whitespace character.")
        token_ids = encode_tts_text(
            text.strip(),
            self.tokenizer,
            vocab_size=getattr(self, "text_vocab_size", None),
        )
        return torch.tensor([token_ids], dtype=torch.long, device=self.device)

    def estimate_duration(self, text: str, duration: float | None = None) -> float:
        """Estimate output length with the packaged, bounded duration policy."""
        return self.settings.duration.estimate(text, duration)

    def _align_speaker_latent(self, speaker_latent: torch.Tensor) -> torch.Tensor:
        if speaker_latent.ndim == 2:
            speaker_latent = speaker_latent.unsqueeze(0)
        if speaker_latent.ndim != 3:
            raise ValueError(
                "speaker_latent must have shape [channels, frames] or [1, channels, frames]."
            )
        if speaker_latent.shape[0] != 1:
            raise ValueError("Single-utterance inference accepts one speaker reference.")
        if speaker_latent.shape[1] != self.latent_size:
            raise ValueError(
                f"speaker_latent has {speaker_latent.shape[1]} channels; "
                f"expected {self.latent_size}."
            )
        if speaker_latent.shape[-1] == 0:
            raise ValueError("speaker_latent must contain at least one frame.")
        if not torch.isfinite(speaker_latent).all():
            raise ValueError("speaker_latent contains non-finite values.")

        remainder = speaker_latent.shape[-1] % self.speaker_patch_size
        if remainder:
            speaker_latent = F.pad(
                speaker_latent,
                (0, self.speaker_patch_size - remainder),
            )
        return speaker_latent.to(self.device, dtype=torch.float32)

    @torch.no_grad()
    def encode_reference_audio(
        self,
        reference_audio: AudioReference,
        *,
        sample_rate: int | None = None,
        max_seconds: float | None = None,
    ) -> torch.Tensor:
        """Encode one reference recording for a speaker-conditioned checkpoint."""
        if not self.supports_voice_cloning:
            raise VoiceCloningUnsupportedError(
                "Voice cloning is unavailable for this checkpoint. "
                f"{self.checkpoint_path.name!r} has no trained speaker-conditioning state. "
                "Use a versioned speaker-conditioned checkpoint."
            )

        if isinstance(reference_audio, (str, Path)):
            if sample_rate is not None:
                raise ValueError("sample_rate must be omitted when reference_audio is a file.")
            waveform, source_sample_rate = torchaudio.load(str(reference_audio))
        elif isinstance(reference_audio, torch.Tensor):
            if sample_rate is None:
                raise ValueError("sample_rate is required for a reference audio tensor.")
            waveform = reference_audio.detach().cpu()
            source_sample_rate = sample_rate
        else:
            raise TypeError("reference_audio must be a path or torch.Tensor.")

        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.ndim != 2:
            raise ValueError("reference audio must have shape [samples] or [channels, samples].")
        if waveform.shape[-1] == 0:
            raise ValueError("reference audio is empty.")
        if source_sample_rate <= 0:
            raise ValueError("reference sample_rate must be positive.")
        waveform = waveform.float().mean(dim=0, keepdim=True)
        if not torch.isfinite(waveform).all():
            raise ValueError("reference audio contains non-finite samples.")

        if source_sample_rate != self.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                source_sample_rate,
                self.sample_rate,
            )

        reference_limit = self.max_reference_seconds if max_seconds is None else max_seconds
        if not math.isfinite(reference_limit) or reference_limit <= 0:
            raise ValueError("max reference duration must be finite and positive.")
        max_reference_samples = int(reference_limit * self.sample_rate)
        if max_reference_samples < self.hop_length:
            minimum_seconds = self.hop_length / self.sample_rate
            raise ValueError(
                "max reference duration is too short to encode one DACVAE frame; "
                f"use at least {minimum_seconds:.3f} seconds."
            )
        waveform = waveform[..., :max_reference_samples]
        if waveform.shape[-1] < self.hop_length:
            waveform = F.pad(waveform, (0, self.hop_length - waveform.shape[-1]))

        speaker_latent = self.dacvae.encode(waveform.unsqueeze(0).to(self.device))
        return self._align_speaker_latent(speaker_latent)

    def _resolve_speaker_latent(
        self,
        *,
        reference_audio: AudioReference | None,
        reference_sample_rate: int | None,
        speaker_latent: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if reference_audio is not None and speaker_latent is not None:
            raise ValueError("Pass either reference_audio or speaker_latent, not both.")
        if reference_audio is not None:
            return self.encode_reference_audio(
                reference_audio,
                sample_rate=reference_sample_rate,
            )
        if speaker_latent is not None:
            if not self.supports_voice_cloning:
                raise VoiceCloningUnsupportedError(
                    "The selected checkpoint does not support speaker conditioning."
                )
            return self._align_speaker_latent(speaker_latent)
        return None

    def _effective_cfg(
        self,
        *,
        cfg_scale: float,
        cfg_mode: str,
        cfg_scale_text: float | None,
        cfg_scale_speaker: float | None,
        speaker_latent: torch.Tensor | None,
    ) -> tuple[float, str, float | None, float | None]:
        # With no speaker-conditioned model, the independent speaker branch is
        # identical to the conditional branch. Joint text CFG is algebraically
        # equivalent and avoids one redundant model evaluation.
        if (
            not getattr(self, "supports_voice_cloning", False)
            and speaker_latent is None
            and cfg_mode == "independent"
            and cfg_scale_text is not None
        ):
            return 1.0 + cfg_scale_text, "joint", None, None
        return cfg_scale, cfg_mode, cfg_scale_text, cfg_scale_speaker

    @torch.no_grad()
    def synthesize(
        self,
        text: str,
        # ODE Solver settings (higher = better quality, slower)
        num_steps: int = 64,
        solver: str = "heun",
        # CFG settings - optimized for natural speech
        cfg_scale: float = 2.0,
        cfg_mode: str = "independent",
        cfg_scale_text: float | None = 2.5,
        cfg_scale_speaker: float | None = 2.0,
        cfg_min_t: float = 0.15,
        cfg_max_t: float = 0.95,
        # Noise and rescaling
        initial_noise_scale: float = 0.92,
        temporal_rescale_k: float = 1.05,
        temporal_rescale_sigma: float = 2.5,
        # Latent rescaling (match training data)
        target_latent_std: float | None = 0.74,
        # Other
        duration: float | None = None,
        show_progress: bool = True,
        reference_audio: AudioReference | None = None,
        reference_sample_rate: int | None = None,
        speaker_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Synthesize speech from text.

        Args:
            text: Input text string
            num_steps: Number of ODE solver steps (50-100 for quality)
            solver: ODE solver type ("euler", "heun", "rk4") - heun recommended
            cfg_scale: Joint guidance scale (for joint mode)
            cfg_mode: CFG mode - "independent" (best), "joint", or "alternating"
            cfg_scale_text: Text guidance scale (2-4 range)
            cfg_scale_speaker: Speaker guidance scale (2-5 range)
            cfg_min_t: Minimum timestep for CFG (0.2-0.4)
            cfg_max_t: Maximum timestep for CFG
            initial_noise_scale: Initial noise scale (0.85-0.95)
            temporal_rescale_k: Temporal rescaling (1.0=off, 1.1-1.2=consistent)
            temporal_rescale_sigma: Temporal rescaling sigma
            target_latent_std: Target latent std (0.74 from training data)
            duration: Target duration in seconds (None = auto-estimate)
            show_progress: Whether to show progress bar
            reference_audio: Reference WAV path or waveform for voice cloning
            reference_sample_rate: Required when reference_audio is a tensor
            speaker_latent: Pre-encoded speaker reference, mutually exclusive
                with reference_audio

        Returns:
            Audio waveform tensor [samples]
        """
        conditioning_ids = self._prepare_conditioning(text)
        speaker_latent = self._resolve_speaker_latent(
            reference_audio=reference_audio,
            reference_sample_rate=reference_sample_rate,
            speaker_latent=speaker_latent,
        )

        # Estimate latent length
        estimated_duration = self.estimate_duration(text, duration)

        num_frames = int(estimated_duration * self.frame_rate)
        latent_shape = (1, self.latent_size, num_frames)
        cfg_scale, cfg_mode, cfg_scale_text, cfg_scale_speaker = self._effective_cfg(
            cfg_scale=cfg_scale,
            cfg_mode=cfg_mode,
            cfg_scale_text=cfg_scale_text,
            cfg_scale_speaker=cfg_scale_speaker,
            speaker_latent=speaker_latent,
        )

        print(f"\nGenerating {estimated_duration:.2f}s of audio ({num_frames} frames)...")

        generation_started_at = time.perf_counter()

        # Generate latents with ODE solver
        # EchoDiT's built-in text encoder processes conditioning_ids
        generated_latents = ODESolver.sample(
            model=self.flow_model,
            conditioning_ids=conditioning_ids,
            num_steps=num_steps,
            latent_shape=latent_shape,
            solver=solver,
            # CFG parameters
            cfg_scale=cfg_scale,
            cfg_mode=cfg_mode,
            cfg_scale_text=cfg_scale_text,
            cfg_scale_speaker=cfg_scale_speaker,
            cfg_min_t=cfg_min_t,
            cfg_max_t=cfg_max_t,
            # Noise and rescaling
            initial_noise_scale=initial_noise_scale,
            temporal_rescale_k=temporal_rescale_k,
            temporal_rescale_sigma=temporal_rescale_sigma,
            # Latent rescaling
            target_latent_std=target_latent_std,
            # Other
            conditioning_mask=None,
            speaker_latent=speaker_latent,
            show_progress=show_progress,
            device=self.device,
        )

        # Decode with DACVAE
        print("Decoding audio with DACVAE...")
        audio = self._decode(generated_latents)  # [1, 1, samples]

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        generation_time_s = time.perf_counter() - generation_started_at
        print(f"Generation time: {generation_time_s:.2f}s")

        # Return as 1D tensor
        audio = audio.squeeze().cpu()

        return audio

    def synthesize_with_config(
        self,
        text: str,
        config: GenerationConfig,
        *,
        duration: float | None = None,
        show_progress: bool = True,
        reference_audio: AudioReference | None = None,
        reference_sample_rate: int | None = None,
        speaker_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Synthesize using one named or custom typed generation profile."""
        return self.synthesize(
            text,
            num_steps=config.num_steps,
            solver=config.solver,
            cfg_scale=config.cfg_scale,
            cfg_mode=config.cfg_mode,
            cfg_scale_text=config.cfg_scale_text,
            cfg_scale_speaker=config.cfg_scale_speaker,
            cfg_min_t=config.cfg_min_t,
            cfg_max_t=config.cfg_max_t,
            initial_noise_scale=config.initial_noise_scale,
            temporal_rescale_k=config.temporal_rescale_k,
            temporal_rescale_sigma=config.temporal_rescale_sigma,
            target_latent_std=config.target_latent_std,
            duration=duration,
            show_progress=show_progress,
            reference_audio=reference_audio,
            reference_sample_rate=reference_sample_rate,
            speaker_latent=speaker_latent,
        )

    def synthesize_batch(
        self,
        texts: list[str],
        num_steps: int = 32,
        cfg_scale: float = 2.0,
        solver: str = "euler",
        max_duration: float = 10.0,
    ) -> list[torch.Tensor]:
        """
        Synthesize multiple texts in batch.

        Args:
            texts: List of text strings
            num_steps: ODE solver steps
            cfg_scale: Guidance scale
            solver: Solver type
            max_duration: Maximum duration per sample (for batching)

        Returns:
            List of audio tensors
        """
        minimum_duration = self.settings.duration.minimum_seconds
        if max_duration < minimum_duration:
            raise ValueError(f"max_duration must be at least {minimum_duration:g} seconds.")
        audios = []
        for text in texts:
            duration = min(self.estimate_duration(text), max_duration)
            audio = self.synthesize(
                text=text,
                num_steps=num_steps,
                cfg_scale=cfg_scale,
                solver=solver,
                duration=duration,
                show_progress=False,
            )
            audios.append(audio)

        return audios

    def save_audio(self, audio: torch.Tensor, path: str):
        """
        Save audio to file.

        Args:
            audio: Audio tensor [samples] or [1, samples]
            path: Output file path (e.g., "output.wav")
        """
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)  # [1, samples]

        torchaudio.save(path, audio, self.sample_rate)
        print(f"✓ Saved audio to {path}")

    def synthesize_to_file(
        self,
        text: str,
        output_path: str,
        num_steps: int = 64,
        cfg_scale: float = 2.0,
        solver: str = "heun",
        duration: float | None = None,
        # Optimized parameters for natural speech
        cfg_mode: str = "independent",
        cfg_scale_text: float | None = 2.5,
        cfg_scale_speaker: float | None = 2.0,
        cfg_min_t: float = 0.15,
        cfg_max_t: float = 0.95,
        initial_noise_scale: float = 0.92,
        temporal_rescale_k: float = 1.05,
        temporal_rescale_sigma: float = 2.5,
        target_latent_std: float | None = 0.74,
        reference_audio: AudioReference | None = None,
        reference_sample_rate: int | None = None,
        speaker_latent: torch.Tensor | None = None,
    ):
        audio = self.synthesize(
            text=text,
            num_steps=num_steps,
            cfg_scale=cfg_scale,
            solver=solver,
            duration=duration,
            show_progress=True,
            cfg_mode=cfg_mode,
            cfg_scale_text=cfg_scale_text,
            cfg_scale_speaker=cfg_scale_speaker,
            cfg_min_t=cfg_min_t,
            cfg_max_t=cfg_max_t,
            initial_noise_scale=initial_noise_scale,
            temporal_rescale_k=temporal_rescale_k,
            temporal_rescale_sigma=temporal_rescale_sigma,
            target_latent_std=target_latent_std,
            reference_audio=reference_audio,
            reference_sample_rate=reference_sample_rate,
            speaker_latent=speaker_latent,
        )
        self.save_audio(audio, output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthesize speech with Vyvo Turbo")
    parser.add_argument(
        "--checkpoint",
        default=MAIN_MODEL_HF_ID,
        help=(
            "Local EchoDiT checkpoint/snapshot or Hugging Face model ID "
            f"(default: {MAIN_MODEL_HF_ID})"
        ),
    )
    parser.add_argument("--text", required=True, help="Text to synthesize")
    parser.add_argument("--output", type=Path, default=Path("output.wav"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dacvae-model",
        default=DEFAULT_DACVAE_HF_ID,
        help="DACVAE checkpoint path or Hugging Face repository ID",
    )
    parser.add_argument(
        "--dacvae-backend",
        choices=DACVAE_BACKENDS,
        default="bundled",
    )
    parser.add_argument(
        "--profile",
        choices=tuple(load_inference_settings().profiles),
        default="quality",
        help="Generation profile from configs/inference.toml (default: quality)",
    )
    parser.add_argument("--num-steps", type=int, help="Override the profile step count")
    parser.add_argument(
        "--solver",
        choices=("euler", "heun", "rk4"),
        help="Override the profile ODE solver",
    )
    parser.add_argument("--duration", type=float)
    parser.add_argument(
        "--reference-audio",
        type=Path,
        help="Reference WAV for a speaker-conditioned checkpoint",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--base-weights",
        action="store_true",
        help="Use the full base checkpoint instead of preferring the EMA overlay",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    inference = FlowMatchingTTSInference(
        flow_model_path=args.checkpoint,
        dacvae_model=args.dacvae_model,
        dacvae_backend=args.dacvae_backend,
        device=args.device,
        prefer_ema=not args.base_weights,
    )
    config = inference.generation_profile(args.profile).with_overrides(
        num_steps=args.num_steps,
        solver=args.solver,
    )
    torch.manual_seed(args.seed)
    if inference.device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    audio = inference.synthesize_with_config(
        args.text,
        config,
        duration=args.duration,
        reference_audio=args.reference_audio,
    )
    inference.save_audio(audio, str(args.output))
    print(
        f"Generated {audio.numel() / inference.sample_rate:.2f}s with "
        f"profile={args.profile}, solver={config.solver}, steps={config.num_steps}."
    )


if __name__ == "__main__":
    main()
