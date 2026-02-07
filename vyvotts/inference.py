import torch
import torchaudio
import tiktoken
from vyvotts.models.flow_matching import FlowMatchingEchoDiT, create_flow_matching_echodit
from vyvotts.dacvae import DACVAE
from vyvotts.solvers.ode_solver import ODESolver
from typing import Optional
import os
import time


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
        device: Device to run on (default: "cuda")
        latent_size: DACVAE latent dimension (default: 128)
        model_size: EchoDiT hidden size (default: 1024 for 1B model)
        num_layers: Number of EchoDiT layers (default: 24 for 1B model)
        num_heads: Number of attention heads (default: 16 for 1B model)
        intermediate_size: MLP intermediate size (default: 4096 for 1B model)
        text_vocab_size: Vocabulary size (default: 100287 for tiktoken + special tokens)
        text_num_layers: Text encoder layers (default: 6)
        speaker_patch_size: Speaker encoder patch size (default: 4, must match training)
        speaker_model_size: Speaker encoder hidden size (default: 512)
        speaker_num_layers: Speaker encoder layers (default: 4)
        speaker_num_heads: Speaker encoder attention heads (default: 8)
        speaker_intermediate_size: Speaker encoder MLP size (default: 2048)
    """

    def __init__(
        self,
        flow_model_path: str,
        dacvae_model: str = "facebook/dacvae-watermarked",
        device: str = "cuda",
        # EchoDiT model config (must match training) - 1B model defaults
        latent_size: int = 128,
        model_size: int = 1024,
        num_layers: int = 24,
        num_heads: int = 16,
        intermediate_size: int = 4096,
        text_vocab_size: int = 100287,  # tiktoken + special tokens (must match training)
        text_num_layers: int = 6,
        # Speaker encoder config (must match training)
        speaker_patch_size: int = 4,  # Echo paper uses 4
        speaker_model_size: int = 512,
        speaker_num_layers: int = 4,
        speaker_num_heads: int = 8,
        speaker_intermediate_size: int = 2048,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Load standalone tokenizer (tiktoken - NOT from any LLM)
        print("Loading standalone tokenizer: tiktoken cl100k_base")
        print("(No LLM model involved - just text → token ID conversion)")
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

        # Special tokens (must match dataset preparation)
        self.tokeniser_length = 100277  # tiktoken vocab size
        self.start_of_human = self.tokeniser_length + 5
        self.end_of_human = self.tokeniser_length + 6
        self.start_of_ai = self.tokeniser_length + 7
        self.start_of_speech = self.tokeniser_length + 3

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
        )

        # Load checkpoint
        print(f"\nLoading EchoDiT checkpoint: {flow_model_path}")
        if not os.path.exists(flow_model_path):
            raise FileNotFoundError(f"Checkpoint not found: {flow_model_path}")

        # Check if this is an EMA checkpoint (partial weights)
        if "_ema" in flow_model_path or "ema_model" in flow_model_path:
            print("Detected EMA checkpoint (partial weights)")
            # EMA checkpoints only contain trainable parameters
            # First load base model, then apply EMA weights
            base_model_path = flow_model_path.replace("_ema", "").replace("ema_model", "pytorch_model")
            if os.path.exists(base_model_path):
                print(f"Loading base model first: {base_model_path}")
                base_state_dict = torch.load(base_model_path, map_location="cpu")
                self.flow_model.load_state_dict(base_state_dict)

                # Now apply EMA weights (overwrites trainable params)
                print(f"Applying EMA weights: {flow_model_path}")
                ema_state_dict = torch.load(flow_model_path, map_location="cpu")
                self.flow_model.load_state_dict(ema_state_dict, strict=False)
            else:
                print(f"Warning: Base model not found at {base_model_path}")
                print("Attempting to load EMA checkpoint directly (may fail if partial)")
                state_dict = torch.load(flow_model_path, map_location="cpu")
                self.flow_model.load_state_dict(state_dict, strict=False)
        else:
            # Regular checkpoint - load directly
            state_dict = torch.load(flow_model_path, map_location="cpu")
            self.flow_model.load_state_dict(state_dict)

        self.flow_model.to(self.device)
        self.flow_model.eval()

        # Load DACVAE decoder
        print(f"\nLoading DACVAE: {dacvae_model}")
        self.dacvae = DACVAE.load(dacvae_model)
        self.dacvae.to(self.device)
        self.dacvae.eval()

        # Freeze all parameters
        for param in self.flow_model.parameters():
            param.requires_grad = False
        for param in self.dacvae.parameters():
            param.requires_grad = False

        # DACVAE specs
        self.sample_rate = self.dacvae.sample_rate  # 44100 Hz
        self.hop_length = self.dacvae.hop_length    # 512 samples
        self.frame_rate = self.sample_rate / self.hop_length  # ~86.1 frames/sec

        print(f"\n✓ Inference pipeline ready on {self.device}")
        print(f"  Sample rate: {self.sample_rate} Hz")
        print(f"  Frame rate: {self.frame_rate:.1f} frames/sec")
        print(f"  Model: EchoDiT (built-in text encoder, no external LLM)")
        print(f"  Tokenizer: tiktoken cl100k_base (standalone)")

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
        cfg_scale_text: Optional[float] = 2.5,
        cfg_scale_speaker: Optional[float] = 2.0,
        cfg_min_t: float = 0.15,
        cfg_max_t: float = 0.95,
        # Noise and rescaling
        initial_noise_scale: float = 0.92,
        temporal_rescale_k: float = 1.05,
        temporal_rescale_sigma: float = 2.5,
        # Latent rescaling (match training data)
        target_latent_std: Optional[float] = 0.74,
        # Other
        duration: Optional[float] = None,
        show_progress: bool = True,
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

        Returns:
            Audio waveform tensor [samples]
        """
        # CUDA timing events
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        # Tokenize text (convert text → token IDs using standalone tokenizer)
        # EchoDiT's built-in text encoder will process these IDs
        text_tokens = self.tokenizer.encode(text)

        # Add special tokens for TTS format
        conditioning_ids = (
            [self.start_of_human]
            + text_tokens
            + [self.end_of_human]
            + [self.start_of_ai]
            + [self.start_of_speech]
        )

        conditioning_ids = torch.tensor(
            [conditioning_ids], dtype=torch.long, device=self.device
        )  # [1, L]

        # Estimate latent length
        if duration is None:
            # Auto-estimate based on text length
            # ~6-8 characters per second for natural speech
            estimated_duration = max(len(text) * 0.08, 1.5)  # At least 1.5 seconds
        else:
            estimated_duration = duration

        num_frames = int(estimated_duration * self.frame_rate)
        latent_shape = (1, 128, num_frames)  # Match DACVAE latent dimension

        print(f"\nGenerating {estimated_duration:.2f}s of audio ({num_frames} frames)...")

        # Start timing
        start.record()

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
            show_progress=show_progress,
            device=self.device,
        )

        # Decode with DACVAE
        print("Decoding audio with DACVAE...")
        audio = self.dacvae.decode(generated_latents)  # [1, 1, samples]

        # End timing
        end.record()
        torch.cuda.synchronize()

        # Calculate and print generation time
        generation_time_ms = start.elapsed_time(end)
        generation_time_s = generation_time_ms / 1000.0
        print(f"Generation time: {generation_time_s:.2f}s")

        # Return as 1D tensor
        audio = audio.squeeze().cpu()

        return audio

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
        audios = []
        for text in texts:
            audio = self.synthesize(
                text=text,
                num_steps=num_steps,
                cfg_scale=cfg_scale,
                solver=solver,
                duration=None,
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
        duration: Optional[float] = None,
        # Optimized parameters for natural speech
        cfg_mode: str = "independent",
        cfg_scale_text: Optional[float] = 2.5,
        cfg_scale_speaker: Optional[float] = 2.0,
        cfg_min_t: float = 0.15,
        cfg_max_t: float = 0.95,
        initial_noise_scale: float = 0.92,
        temporal_rescale_k: float = 1.05,
        temporal_rescale_sigma: float = 2.5,
        target_latent_std: Optional[float] = 0.74,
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
            target_latent_std=target_latent_std, # <--- BURAYI EKLEYİN
        )
        self.save_audio(audio, output_path)


def main():
    checkpoint_path = "/home/microway/kadirnar/github/Vyvo-Next/checkpoints/echodit_finetuned/final/flow_model/pytorch_model.bin"
    text = "I totally get that! It can be overwhelming, but it's also super intriguing. Maybe we take it slow and start with something simple, like why we're here?"
    output_path = "output.wav"
    device = "cuda"

    # --- YÜKSEK KALİTE VE DOĞALLIK İÇİN OPTİMİZE EDİLMİŞ AYARLAR ---

    # ODE Solver Ayarları
    num_steps = 64             # Heun için 64 adım optimal kalite/hız dengesi
    solver = "heun"            # Euler'dan daha kaliteli, RK4'ten daha hızlı

    # CFG Ayarları (Doğal ses için kritik)
    cfg_mode = "independent"   # Metin ve konuşmacı rehberliğini bağımsız uygular
    cfg_scale = 2.0            # Fallback değer (independent modda kullanılmaz)

    # Metin netliği - düşük tutarak robotikleşmeyi önle
    cfg_scale_text = 2.5       # 2.0-3.0 arası doğal ses için ideal

    # Konuşmacı doğallığı - orta seviye
    cfg_scale_speaker = 2.0    # 1.5-2.5 arası en doğal sonuçları verir

    # Rehberlik zaman penceresi - erken başlat, erken bitir
    cfg_min_t = 0.15           # Erken başlangıç yapısal tutarlılık sağlar
    cfg_max_t = 0.95           # Son aşamada serbest bırak, aşırı düzeltmeyi önle

    # Gürültü ve temporal ayarlar
    initial_noise_scale = 0.92 # Hafif düşük gürültü daha temiz başlangıç
    temporal_rescale_k = 1.05  # Hafif temporal tutarlılık
    temporal_rescale_sigma = 2.5

    # Initialize inference pipeline
    inference = FlowMatchingTTSInference(
        flow_model_path=checkpoint_path,
        device=device,
    )

    # Synthesize
    print("\n" + "="*80)
    print(f"Input text: {text}")
    print("="*80)

    inference.synthesize_to_file(
        text=text,
        output_path=output_path,
        num_steps=num_steps,
        cfg_scale=cfg_scale,
        solver=solver,
        duration=None,
        cfg_mode=cfg_mode,
        cfg_scale_text=cfg_scale_text,
        cfg_scale_speaker=cfg_scale_speaker,
        cfg_min_t=cfg_min_t,
        cfg_max_t=cfg_max_t,
        initial_noise_scale=initial_noise_scale,
        temporal_rescale_k=temporal_rescale_k,
        temporal_rescale_sigma=temporal_rescale_sigma,
    )

if __name__ == "__main__":
    main()