"""Reproducible TTFT/TTFA benchmark for Vyvo Turbo."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from vyvotts.benchmarking import (
    environment,
    file_metadata,
    package_source_hashes,
    summarize,
)
from vyvotts.checkpoint import (
    DEFAULT_DACVAE_HF_ID,
    MAIN_MODEL_BASE_FILENAME,
    MAIN_MODEL_EMA_FILENAME,
    MAIN_MODEL_HF_ID,
    MAIN_MODEL_REVISION,
    resolve_flow_checkpoint,
)
from vyvotts.configuration import GenerationConfig, load_inference_settings
from vyvotts.dacvae import DACVAE_BACKENDS
from vyvotts.inference_realtime import RealtimeTTSInference


def _hub_revision(repo_id: str) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(repo_id).sha
    except Exception:
        return None


def _is_hf_id(value: str) -> bool:
    path = Path(value).expanduser()
    return (
        value.count("/") == 1 and not path.exists() and not path.is_absolute() and not path.suffix
    )


def _run_once(
    tts: RealtimeTTSInference,
    *,
    text: str,
    duration: float | None,
    config: GenerationConfig,
    seed: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()

    audio, timings = tts.synthesize_fast(
        text,
        config=config,
        duration=duration,
        return_timing=True,
    )
    if not torch.isfinite(audio).all():
        raise RuntimeError("Inference returned non-finite audio samples.")
    return audio, timings


def build_parser() -> argparse.ArgumentParser:
    settings = load_inference_settings()
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the first completed latent step (TTFT) and complete "
            "waveform availability (TTFA)."
        )
    )
    parser.add_argument(
        "--checkpoint",
        default=MAIN_MODEL_HF_ID,
        help=f"Local checkpoint/snapshot or HF model ID (default: {MAIN_MODEL_HF_ID})",
    )
    parser.add_argument(
        "--model-hf-id",
        help="HF model ID to record when --checkpoint is a local path.",
    )
    parser.add_argument(
        "--model-revision",
        help="Pinned HF revision corresponding to the selected checkpoint.",
    )
    parser.add_argument(
        "--dacvae-model",
        default=DEFAULT_DACVAE_HF_ID,
        help=f"Local codec checkpoint or HF model ID (default: {DEFAULT_DACVAE_HF_ID})",
    )
    parser.add_argument(
        "--dacvae-backend",
        choices=DACVAE_BACKENDS,
        default="bundled",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--text", default="The quick brown fox jumps over the lazy dog.")
    parser.add_argument(
        "--profile",
        choices=tuple(settings.profiles),
        default="fast",
        help="Meaningful generation profile (default: fast)",
    )
    parser.add_argument("--duration", type=float)
    parser.add_argument("--num-steps", type=int, help="Override the profile step count")
    parser.add_argument("--solver", choices=("euler", "heun", "rk4"))
    parser.add_argument("--cfg-scale", type=float, help="Override the profile CFG scale")
    parser.add_argument(
        "--cfg-mode",
        choices=("joint", "independent", "alternating"),
        help="Override the profile CFG mode",
    )
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--compile", action="store_true", dest="compile_model")
    parser.add_argument(
        "--base-weights",
        action="store_true",
        help="Use base weights instead of preferring the EMA overlay",
    )
    parser.add_argument(
        "--cache-mode",
        choices=("none", "fast", "ultra"),
        default="none",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark_results.json"),
    )
    parser.add_argument("--save-audio", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.duration is not None and args.duration <= 0:
        raise ValueError("--duration must be positive.")
    if args.num_steps is not None and args.num_steps <= 0:
        raise ValueError("--num-steps must be positive.")
    if args.warmup_runs < 0 or args.runs <= 0:
        raise ValueError("--warmup-runs must be non-negative and --runs must be positive.")

    config = (
        load_inference_settings()
        .profile(args.profile)
        .with_overrides(
            num_steps=args.num_steps,
            solver=args.solver,
            cfg_scale=args.cfg_scale,
            cfg_mode=args.cfg_mode,
        )
    )

    requested_checkpoint = args.checkpoint
    checkpoint_path = resolve_flow_checkpoint(
        requested_checkpoint,
        prefer_ema=not args.base_weights,
    )
    if _is_hf_id(requested_checkpoint):
        model_hf_id = requested_checkpoint
        model_revision = args.model_revision or (
            MAIN_MODEL_REVISION if model_hf_id == MAIN_MODEL_HF_ID else _hub_revision(model_hf_id)
        )
    else:
        model_hf_id = args.model_hf_id
        model_revision = args.model_revision

    dacvae_hf_id = args.dacvae_model if _is_hf_id(args.dacvae_model) else None
    dacvae_revision = _hub_revision(dacvae_hf_id) if dacvae_hf_id else None

    tts = RealtimeTTSInference(
        flow_model_path=str(checkpoint_path),
        dacvae_model=args.dacvae_model,
        dacvae_backend=args.dacvae_backend,
        device=args.device,
        compile_model=args.compile_model,
        cache_mode=args.cache_mode,
        prefer_ema=not args.base_weights,
    )
    effective_cfg = tts._effective_cfg(
        cfg_scale=config.cfg_scale,
        cfg_mode=config.cfg_mode,
        cfg_scale_text=config.cfg_scale_text,
        cfg_scale_speaker=config.cfg_scale_speaker,
        speaker_latent=None,
    )

    if tts.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(tts.device)

    warmups = []
    audio = None
    for index in range(args.warmup_runs):
        audio, timings = _run_once(
            tts,
            text=args.text,
            duration=args.duration,
            config=config,
            seed=args.seed + index,
        )
        warmups.append({"run": index + 1, **timings})

    measurements = []
    for index in range(args.runs):
        audio, timings = _run_once(
            tts,
            text=args.text,
            duration=args.duration,
            config=config,
            seed=args.seed + args.warmup_runs + index,
        )
        measurements.append({"run": index + 1, **timings})

    assert audio is not None
    timing_names = (
        "ttft",
        "ttfa",
        "conditioning",
        "ode_sampling",
        "decoding",
        "output_transfer",
        "total",
    )
    summary = {name: summarize([float(run[name]) for run in measurements]) for name in timing_names}

    source_hashes = package_source_hashes(Path(__file__).parent)

    dacvae_artifact = None
    if dacvae_hf_id is not None:
        try:
            from huggingface_hub import hf_hub_download

            dacvae_artifact = Path(
                hf_hub_download(
                    repo_id=dacvae_hf_id,
                    filename="weights.pth",
                    revision=dacvae_revision,
                )
            )
        except Exception:
            dacvae_artifact = None
    else:
        candidate = Path(args.dacvae_model).expanduser()
        if candidate.is_dir():
            candidate = candidate / "weights.pth"
        if candidate.is_file():
            dacvae_artifact = candidate

    selected_checkpoint_label = (
        MAIN_MODEL_EMA_FILENAME
        if model_hf_id == MAIN_MODEL_HF_ID and checkpoint_path.name == "pytorch_model_ema.bin"
        else (MAIN_MODEL_BASE_FILENAME if model_hf_id == MAIN_MODEL_HF_ID else checkpoint_path.name)
    )
    model_artifacts = {
        "selected": file_metadata(checkpoint_path, label=selected_checkpoint_label),
    }
    if checkpoint_path.name == "pytorch_model_ema.bin":
        base_checkpoint = checkpoint_path.with_name("pytorch_model.bin")
        if base_checkpoint.is_file():
            base_label = (
                MAIN_MODEL_BASE_FILENAME
                if model_hf_id == MAIN_MODEL_HF_ID
                else base_checkpoint.name
            )
            model_artifacts["base"] = file_metadata(base_checkpoint, label=base_label)

    if args.save_audio is not None:
        args.save_audio.parent.mkdir(parents=True, exist_ok=True)
        tts.save_audio(audio, str(args.save_audio))

    result = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "definitions": {
            "ttft": (
                "Elapsed time from synthesize_fast entry through the first completed "
                "ODE latent integration step. This is not time-to-first-text-token."
            ),
            "ttfa": (
                "Elapsed time from synthesize_fast entry until the complete, "
                "non-streaming waveform is available on CPU."
            ),
            "streaming": False,
        },
        "model": {
            "hf_id": model_hf_id,
            "requested_source": requested_checkpoint,
            "revision": model_revision,
            "artifacts": model_artifacts,
            "dtype": str(next(tts.flow_model.parameters()).dtype),
        },
        "dacvae": {
            "hf_id": dacvae_hf_id,
            "requested_source": args.dacvae_model,
            "revision": dacvae_revision,
            "backend": args.dacvae_backend,
            "sample_rate": int(tts.sample_rate),
            "hop_length": int(tts.hop_length),
            "artifact": (
                file_metadata(dacvae_artifact, label="weights.pth")
                if dacvae_artifact is not None
                else None
            ),
        },
        "configuration": {
            "text": args.text,
            "profile": args.profile,
            "requested_duration_s": args.duration,
            "actual_duration_s": audio.numel() / tts.sample_rate,
            "num_steps": config.num_steps,
            "solver": config.solver,
            "cfg_scale": config.cfg_scale,
            "cfg_mode": config.cfg_mode,
            "cfg_scale_text": config.cfg_scale_text,
            "cfg_scale_speaker": config.cfg_scale_speaker,
            "effective_cfg_scale": effective_cfg[0],
            "effective_cfg_mode": effective_cfg[1],
            "effective_cfg_scale_text": effective_cfg[2],
            "effective_cfg_scale_speaker": effective_cfg[3],
            "cfg_min_t": config.cfg_min_t,
            "cfg_max_t": config.cfg_max_t,
            "initial_noise_scale": config.initial_noise_scale,
            "temporal_rescale_k": config.temporal_rescale_k,
            "temporal_rescale_sigma": config.temporal_rescale_sigma,
            "target_latent_std": config.target_latent_std,
            "prefer_ema": not args.base_weights,
            "compile_model": args.compile_model,
            "cache_mode": args.cache_mode,
            "warmup_runs": args.warmup_runs,
            "measured_runs": args.runs,
            "seed": args.seed,
        },
        "environment": environment(),
        "source_sha256": source_hashes,
        "warmup": warmups,
        "measurements": measurements,
        "summary": summary,
        "audio_validation": {
            "samples": int(audio.numel()),
            "duration_s": audio.numel() / tts.sample_rate,
            "finite": bool(torch.isfinite(audio).all()),
            "peak": float(audio.abs().max()),
            "rms": float(audio.square().mean().sqrt()),
            "artifact": (
                file_metadata(args.save_audio, label=str(args.save_audio))
                if args.save_audio is not None
                else None
            ),
        },
    }
    if tts.device.type == "cuda":
        result["environment"]["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(
            tts.device
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"Results saved to {args.output}")
    print(f"TTFT median: {summary['ttft']['median_s']:.6f}s")
    print(f"TTFA median: {summary['ttfa']['median_s']:.6f}s")


if __name__ == "__main__":
    main()
