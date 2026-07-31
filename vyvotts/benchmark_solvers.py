"""Compare meaningful-output durations for every supported ODE solver."""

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
)
from vyvotts.configuration import SOLVERS, load_inference_settings
from vyvotts.dacvae import DACVAE_BACKENDS
from vyvotts.inference_realtime import RealtimeTTSInference
from vyvotts.quality import audio_metrics, evaluate_audio_file


def _markdown_table(result: dict) -> str:
    lines = [
        "| ODE solver | Steps | Median TTFT | Median TTFA | p95 TTFA | Median RTF | WER | Meaningful |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for solver in SOLVERS:
        entry = result["solvers"][solver]
        quality = entry.get("quality")
        wer = f"{quality['word_error_rate']:.1%}" if quality else "not run"
        passed = "yes" if quality and quality["passed"] else ("not tested" if not quality else "no")
        lines.append(
            f"| {solver} | {result['configuration']['num_steps']} "
            f"| {entry['summary']['ttft']['median_s'] * 1000:.2f} ms "
            f"| {entry['summary']['ttfa']['median_s']:.3f} s "
            f"| {entry['summary']['ttfa']['p95_s']:.3f} s "
            f"| {entry['median_rtf']:.3f} "
            f"| {wer} | {passed} |"
        )
    if result.get("configuration", {}).get("measured_runs", 0) < 20:
        lines.extend(
            [
                "",
                "> p95 values are preliminary because fewer than 20 measured runs were used.",
            ]
        )
    return "\n".join(lines) + "\n"


def _is_hf_id(value: str) -> bool:
    path = Path(value).expanduser()
    return (
        value.count("/") == 1 and not path.exists() and not path.is_absolute() and not path.suffix
    )


def _hub_revision(repo_id: str | None) -> str | None:
    if repo_id is None:
        return None
    if repo_id == MAIN_MODEL_HF_ID:
        return MAIN_MODEL_REVISION
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(repo_id).sha
    except Exception:
        return None


def build_parser() -> argparse.ArgumentParser:
    settings = load_inference_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=MAIN_MODEL_HF_ID)
    parser.add_argument("--model-hf-id")
    parser.add_argument("--model-revision")
    parser.add_argument("--dacvae-model", default=DEFAULT_DACVAE_HF_ID)
    parser.add_argument("--dacvae-backend", choices=DACVAE_BACKENDS, default="bundled")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--text", default="The quick brown fox jumps over the lazy dog.")
    parser.add_argument("--profile", choices=tuple(settings.profiles), default="fast")
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260730)
    parser.add_argument("--base-weights", action="store_true")
    parser.add_argument("--evaluate-asr", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("optimizer_durations.json"))
    parser.add_argument("--markdown", type=Path, default=Path("optimizer_durations.md"))
    parser.add_argument("--audio-dir", type=Path, default=Path("solver-outputs"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.num_steps is not None and args.num_steps <= 0:
        raise ValueError("--num-steps must be positive.")
    if args.warmup_runs < 0 or args.runs <= 0:
        raise ValueError("--warmup-runs must be non-negative and --runs must be positive.")

    base_config = (
        load_inference_settings().profile(args.profile).with_overrides(num_steps=args.num_steps)
    )
    tts = RealtimeTTSInference(
        flow_model_path=args.checkpoint,
        dacvae_model=args.dacvae_model,
        dacvae_backend=args.dacvae_backend,
        device=args.device,
        compile_model=False,
        cache_mode="none",
        prefer_ema=not args.base_weights,
    )
    effective_cfg = tts._effective_cfg(
        cfg_scale=base_config.cfg_scale,
        cfg_mode=base_config.cfg_mode,
        cfg_scale_text=base_config.cfg_scale_text,
        cfg_scale_speaker=base_config.cfg_scale_speaker,
        speaker_latent=None,
    )
    args.audio_dir.mkdir(parents=True, exist_ok=True)
    solver_results = {}

    for solver in SOLVERS:
        config = base_config.with_overrides(solver=solver)
        warmups = []
        measurements = []
        audio = None
        for index in range(args.warmup_runs + args.runs):
            seed = args.seed + index
            torch.manual_seed(seed)
            if tts.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
                torch.cuda.synchronize(tts.device)
            audio, timings = tts.synthesize_fast(
                args.text,
                config=config,
                duration=args.duration,
                return_timing=True,
            )
            row = {"run": index + 1, **timings}
            if index < args.warmup_runs:
                warmups.append(row)
            else:
                row["run"] = index - args.warmup_runs + 1
                measurements.append(row)

        assert audio is not None
        audio_path = args.audio_dir / f"{solver}.wav"
        tts.save_audio(audio, str(audio_path))
        timing_names = (
            "ttft",
            "ttfa",
            "conditioning",
            "ode_sampling",
            "decoding",
            "output_transfer",
            "total",
        )
        summary = {
            name: summarize([float(row[name]) for row in measurements]) for name in timing_names
        }
        median_rtf = summary["ttfa"]["median_s"] / (audio.numel() / tts.sample_rate)
        quality = (
            evaluate_audio_file(audio_path, args.text, device=args.device)
            if args.evaluate_asr
            else None
        )
        solver_results[solver] = {
            "warmup": warmups,
            "measurements": measurements,
            "summary": summary,
            "median_rtf": median_rtf,
            "audio_path": str(audio_path),
            "audio_artifact": file_metadata(audio_path, label=str(audio_path)),
            "audio": audio_metrics(audio, tts.sample_rate),
            "quality": quality,
        }
        print(f"{solver}: median TTFA={summary['ttfa']['median_s']:.3f}s, RTF={median_rtf:.3f}")

    model_hf_id = args.checkpoint if _is_hf_id(args.checkpoint) else args.model_hf_id
    selected_checkpoint = tts.checkpoint_path
    selected_checkpoint_label = (
        MAIN_MODEL_EMA_FILENAME
        if model_hf_id == MAIN_MODEL_HF_ID and selected_checkpoint.name == "pytorch_model_ema.bin"
        else (
            MAIN_MODEL_BASE_FILENAME
            if model_hf_id == MAIN_MODEL_HF_ID
            else selected_checkpoint.name
        )
    )
    model_artifacts = {
        "selected": file_metadata(selected_checkpoint, label=selected_checkpoint_label),
    }
    if selected_checkpoint.name == "pytorch_model_ema.bin":
        base_checkpoint = selected_checkpoint.with_name("pytorch_model.bin")
        if base_checkpoint.is_file():
            model_artifacts["base"] = file_metadata(
                base_checkpoint,
                label=(
                    MAIN_MODEL_BASE_FILENAME
                    if model_hf_id == MAIN_MODEL_HF_ID
                    else base_checkpoint.name
                ),
            )

    dacvae_hf_id = args.dacvae_model if _is_hf_id(args.dacvae_model) else None
    dacvae_revision = _hub_revision(dacvae_hf_id)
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
            pass
    else:
        candidate = Path(args.dacvae_model).expanduser()
        if candidate.is_dir():
            candidate = candidate / "weights.pth"
        if candidate.is_file():
            dacvae_artifact = candidate

    source_hashes = package_source_hashes(Path(__file__).parent)

    result = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": {
            "hf_id": model_hf_id,
            "requested_source": args.checkpoint,
            "revision": args.model_revision or _hub_revision(model_hf_id),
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
            "num_steps": base_config.num_steps,
            "requested_duration_s": args.duration,
            "warmup_runs": args.warmup_runs,
            "measured_runs": args.runs,
            "seed": args.seed,
            "weights": "base" if args.base_weights else "ema",
            "same_step_count_for_all_solvers": True,
            "requested_cfg_scale": base_config.cfg_scale,
            "requested_cfg_mode": base_config.cfg_mode,
            "requested_cfg_scale_text": base_config.cfg_scale_text,
            "requested_cfg_scale_speaker": base_config.cfg_scale_speaker,
            "cfg_min_t": base_config.cfg_min_t,
            "cfg_max_t": base_config.cfg_max_t,
            "initial_noise_scale": base_config.initial_noise_scale,
            "temporal_rescale_k": base_config.temporal_rescale_k,
            "temporal_rescale_sigma": base_config.temporal_rescale_sigma,
            "target_latent_std": base_config.target_latent_std,
            "effective_cfg_scale": effective_cfg[0],
            "effective_cfg_mode": effective_cfg[1],
            "effective_cfg_scale_text": effective_cfg[2],
            "effective_cfg_scale_speaker": effective_cfg[3],
        },
        "environment": environment(),
        "source_sha256": source_hashes,
        "solvers": solver_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(_markdown_table(result), encoding="utf-8")
    print(f"Saved JSON to {args.output}")
    print(f"Saved table to {args.markdown}")


if __name__ == "__main__":
    main()
