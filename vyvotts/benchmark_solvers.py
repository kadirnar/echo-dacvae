"""Compare meaningful-output durations for every supported ODE solver."""

from __future__ import annotations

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
from vyvotts.configuration import SOLVER_NFE_PER_STEP, SOLVERS, load_inference_settings
from vyvotts.dacvae import DACVAE_BACKENDS
from vyvotts.inference_realtime import RealtimeTTSInference
from vyvotts.languages import DEFAULT_LANGUAGE, normalize_language
from vyvotts.quality import audio_metrics, evaluate_audio_file
from vyvotts.serving import StageTiming, non_claim_evidence, summarize_stage_timings


def _markdown_table(result: dict) -> str:
    lines = [
        "| ODE solver | Steps | NFE | Median TTFT | Median TTFA | p95 TTFA | Median RTF | WER | Meaningful |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for solver in SOLVERS:
        entry = result["solvers"][solver]
        quality = entry.get("quality")
        wer = f"{quality['word_error_rate']:.1%}" if quality else "not run"
        passed = "yes" if quality and quality["passed"] else ("not tested" if not quality else "no")
        lines.append(
            f"| {solver} | {entry['num_steps']} | {entry['nfe']} "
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


def compare_solvers(
    *,
    checkpoint: str | Path = MAIN_MODEL_HF_ID,
    model_hf_id: str | None = None,
    model_revision: str | None = None,
    dacvae_model: str | Path = DEFAULT_DACVAE_HF_ID,
    dacvae_backend: str = "bundled",
    device: str = "cuda",
    text: str = "The quick brown fox jumps over the lazy dog.",
    language: str = DEFAULT_LANGUAGE,
    profile: str = "fast",
    num_steps: int | None = None,
    nfe_budget: int | None = None,
    duration: float | None = None,
    warmup_runs: int = 1,
    runs: int = 3,
    seed: int = 20260730,
    base_weights: bool = False,
    compile_model: bool = False,
    compile_mode: str = "reduce-overhead",
    evaluate_asr: bool = False,
    output: str | Path = "optimizer_durations.json",
    markdown: str | Path = "optimizer_durations.md",
    audio_dir: str | Path = "solver-outputs",
) -> dict[str, object]:
    """Benchmark each supported ODE solver and return the comparison data.

    JSON, Markdown, and solver audio files are written to the supplied paths.
    """
    if num_steps is not None and num_steps <= 0:
        raise ValueError("num_steps must be positive.")
    if nfe_budget is not None and nfe_budget <= 0:
        raise ValueError("nfe_budget must be positive.")
    if num_steps is not None and nfe_budget is not None:
        raise ValueError("num_steps and nfe_budget are mutually exclusive.")
    if nfe_budget is not None:
        incompatible = [
            solver
            for solver, evaluations in SOLVER_NFE_PER_STEP.items()
            if nfe_budget % evaluations
        ]
        if incompatible:
            names = ", ".join(incompatible)
            raise ValueError(f"nfe_budget must divide evenly across every solver: {names}.")
    if duration is not None and duration <= 0:
        raise ValueError("duration must be positive.")
    if warmup_runs < 0 or runs <= 0:
        raise ValueError("warmup_runs must be non-negative and runs must be positive.")
    if dacvae_backend not in DACVAE_BACKENDS:
        raise ValueError(
            f"Unknown DACVAE backend {dacvae_backend!r}; expected one of {DACVAE_BACKENDS}."
        )

    requested_checkpoint = str(checkpoint)
    language = normalize_language(language)
    requested_dacvae_model = str(dacvae_model)
    output_path = Path(output)
    markdown_path = Path(markdown)
    audio_directory = Path(audio_dir)

    base_config = (
        load_inference_settings()
        .profile(profile)
        .with_overrides(num_steps=num_steps, cache_mode="none")
    )
    tts = RealtimeTTSInference(
        flow_model_path=requested_checkpoint,
        dacvae_model=requested_dacvae_model,
        dacvae_backend=dacvae_backend,
        device=device,
        compile_model=compile_model,
        compile_mode=compile_mode,
        cache_mode="none",
        prefer_ema=not base_weights,
    )
    effective_cfg = tts._effective_cfg(
        cfg_scale=base_config.cfg_scale,
        cfg_mode=base_config.cfg_mode,
        cfg_scale_text=base_config.cfg_scale_text,
        cfg_scale_speaker=base_config.cfg_scale_speaker,
        speaker_latent=None,
    )
    audio_directory.mkdir(parents=True, exist_ok=True)
    solver_results = {}

    for solver in SOLVERS:
        evaluations_per_step = SOLVER_NFE_PER_STEP[solver]
        solver_steps = (
            nfe_budget // evaluations_per_step if nfe_budget is not None else base_config.num_steps
        )
        config = base_config.with_overrides(solver=solver, num_steps=solver_steps)
        warmups = []
        measurements = []
        audio = None
        for index in range(warmup_runs + runs):
            run_seed = seed + index
            torch.manual_seed(run_seed)
            if tts.device.type == "cuda":
                torch.cuda.manual_seed_all(run_seed)
                torch.cuda.synchronize(tts.device)
            audio, timings = tts.synthesize_fast(
                text,
                config=config,
                duration=duration,
                return_timing=True,
                language=language,
            )
            row = {"run": index + 1, **timings}
            row["stages"] = StageTiming.from_complete_waveform_timings(timings).to_dict()
            if index < warmup_runs:
                warmups.append(row)
            else:
                row["run"] = index - warmup_runs + 1
                measurements.append(row)

        assert audio is not None
        audio_path = audio_directory / f"{solver}.wav"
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
        summary["stages"] = summarize_stage_timings(
            StageTiming.from_complete_waveform_timings(row) for row in measurements
        )
        median_rtf = summary["ttfa"]["median_s"] / (audio.numel() / tts.sample_rate)
        quality = (
            evaluate_audio_file(audio_path, text, device=device, language=language)
            if evaluate_asr
            else None
        )
        solver_results[solver] = {
            "num_steps": solver_steps,
            "nfe": solver_steps * evaluations_per_step,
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

    resolved_model_hf_id = requested_checkpoint if _is_hf_id(requested_checkpoint) else model_hf_id
    selected_checkpoint = tts.checkpoint_path
    selected_checkpoint_label = (
        MAIN_MODEL_EMA_FILENAME
        if resolved_model_hf_id == MAIN_MODEL_HF_ID
        and selected_checkpoint.name == "pytorch_model_ema.bin"
        else (
            MAIN_MODEL_BASE_FILENAME
            if resolved_model_hf_id == MAIN_MODEL_HF_ID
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
                    if resolved_model_hf_id == MAIN_MODEL_HF_ID
                    else base_checkpoint.name
                ),
            )

    dacvae_hf_id = requested_dacvae_model if _is_hf_id(requested_dacvae_model) else None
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
        candidate = Path(requested_dacvae_model).expanduser()
        if candidate.is_dir():
            candidate = candidate / "weights.pth"
        if candidate.is_file():
            dacvae_artifact = candidate

    source_hashes = package_source_hashes(Path(__file__).parent)

    result = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evidence": non_claim_evidence(
            result_kind="complete_waveform_solver_comparison",
            synthetic=False,
            hardware_measured=True,
        ),
        "definitions": {
            "ttft": "Internal first completed ODE step; not playable audio.",
            "ttfa": "Complete non-streaming waveform availability on CPU.",
            "streaming": False,
        },
        "model": {
            "hf_id": resolved_model_hf_id,
            "requested_source": requested_checkpoint,
            "revision": model_revision or _hub_revision(resolved_model_hf_id),
            "artifacts": model_artifacts,
            "dtype": str(next(tts.flow_model.parameters()).dtype),
            "capabilities": {
                "speaker_conditioning": tts.supports_voice_cloning,
                "multilingual": tts.supports_multilingual,
                "cross_lingual": tts.supports_cross_lingual,
                "learned_duration": getattr(tts, "uses_learned_duration", False),
                "target_languages": list(tts.supported_languages),
                "reference_languages": list(tts.supported_reference_languages),
            },
        },
        "dacvae": {
            "hf_id": dacvae_hf_id,
            "requested_source": requested_dacvae_model,
            "revision": dacvae_revision,
            "backend": dacvae_backend,
            "sample_rate": int(tts.sample_rate),
            "hop_length": int(tts.hop_length),
            "artifact": (
                file_metadata(dacvae_artifact, label="weights.pth")
                if dacvae_artifact is not None
                else None
            ),
        },
        "configuration": {
            "text": text,
            "language": language,
            "language_pair": {
                "target": language,
                "reference": None,
                "cross_lingual": False,
            },
            "profile": profile,
            "num_steps": base_config.num_steps if nfe_budget is None else None,
            "nfe_budget": nfe_budget,
            "requested_duration_s": duration,
            "warmup_runs": warmup_runs,
            "measured_runs": runs,
            "seed": seed,
            "weights": "base" if base_weights else "ema",
            "compile_model": compile_model,
            "compile_mode": compile_mode if compile_model else None,
            "same_step_count_for_all_solvers": nfe_budget is None,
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
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(_markdown_table(result), encoding="utf-8")
    tts.close()
    print(f"Saved JSON to {output_path}")
    print(f"Saved table to {markdown_path}")
    return result
