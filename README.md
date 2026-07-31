# Vyvo Turbo

Vyvo Turbo is an experimental text-to-speech toolkit built around EchoDiT,
flow matching and DACVAE audio latents.

> A compatible EchoDiT checkpoint is required for inference. Model dimensions
> passed to the inference class must match the checkpoint used during training.

## Requirements

- Python 3.10+
- PyTorch and torchaudio
- An NVIDIA CUDA GPU for training
- An NVIDIA CUDA 12 environment for the optional `fast-dacvae` package

## Installation

```bash
git clone https://github.com/Vyvo-Labs/Vyvo-Turbo.git
cd Vyvo-Turbo
pip install -e .
```

Training dependencies are optional:

```bash
pip install -e ".[train]"
```

Install the optional
[`fast-dacvae`](https://github.com/kadirnar/fast-dacvae) backend with:

```bash
pip install -e ".[fast-dacvae]"
```

The default `bundled` backend works without this extra.

To download a Hugging Face checkpoint:

```bash
hf auth login
vyvo-download --local-dir checkpoints/Vyvo--echo-ft
```

Public repositories do not require a login. The packaged downloader pins the
published revision and downloads only the config, full base weights and partial
EMA overlay needed for inference. Pass `--full-snapshot` only when optimizer
and trainer state are genuinely required.

## Inference

```bash
vyvo-infer \
  --checkpoint checkpoints/Vyvo--echo-ft \
  --profile quality \
  --text "The quick brown fox jumps over the lazy dog." \
  --output output.wav
```

`--checkpoint` accepts a checkpoint file, a downloaded snapshot directory, or
a Hugging Face model ID. It defaults to the main model ID
[`Vyvo/echo-ft`](https://huggingface.co/Vyvo/echo-ft) and downloads the final
base and EMA inference checkpoints when they are not cached. The EMA overlay is
preferred automatically; pass `--base-weights` for an explicit base-weight
comparison. The ID is declared in executable code as `MAIN_MODEL_HF_ID`.

Generation settings live in
[`vyvotts/configs/inference.toml`](https://github.com/Vyvo-Labs/Vyvo-Turbo/blob/main/vyvotts/configs/inference.toml):

| Profile | Solver | Steps | Intended use |
| --- | --- | ---: | --- |
| `quality` | Heun | 50 | Checkpoint/reference quality settings |
| `balanced` | Euler | 32 | Faster high-quality iteration |
| `fast` | Euler | 16 | Lowest tested intelligible setting |

All profiles use automatic duration estimation with a 1.5-second minimum.
One-step sampling is intentionally not a user-facing profile: it produces a
waveform quickly, but it does not reliably produce speech.

Select the external DACVAE implementation with
`--dacvae-backend fast`:

```bash
vyvo-infer \
  --checkpoint checkpoints/Vyvo--echo-ft \
  --profile fast \
  --text "The quick brown fox jumps over the lazy dog." \
  --output output.wav \
  --dacvae-backend fast
```

Python API:

```python
from vyvotts import FlowMatchingTTSInference

tts = FlowMatchingTTSInference(
    flow_model_path="checkpoints/Vyvo--echo-ft",
    dacvae_backend="bundled",  # "bundled", "fast", or "auto"
    device="cuda",
)
audio = tts.synthesize_with_config(
    "The quick brown fox jumps over the lazy dog.",
    tts.generation_profile("quality"),
)
tts.save_audio(audio, "output.wav")
```

The loader infers checkpoint-dependent vocabulary and speaker-conditioning
settings from the weights. This is required for the published checkpoint,
whose text vocabulary has 100,287 entries and whose null-speaker buffer is
absent.

## Meaningful-audio validation

Signal finiteness and RMS do not prove that an output contains speech. The
quality command independently transcribes a WAV, calculates word error rate
(WER), and checks duration, silence, clipping and finite samples:

```bash
vyvo-evaluate \
  --audio output.wav \
  --text "The quick brown fox jumps over the lazy dog." \
  --output meaningful_audio_validation.json
```

Final local verification of the `fast` profile produced a 3.52-second, 48 kHz
waveform with this independent ASR result:

```text
Expected:   THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG
Transcript: THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG
WER:        0.0%
```

## TTFT, TTFA and optimizer durations

The model is non-streaming and does not generate text tokens:

- TTFT is the time through the first completed ODE latent integration step. It
  is an internal milestone, not time to playable audio.
- TTFA is the time until the complete decoded waveform is available on CPU.

Run a synchronized benchmark for one profile with:

```bash
vyvo-benchmark \
  --checkpoint checkpoints/Vyvo--echo-ft \
  --model-hf-id Vyvo/echo-ft \
  --model-revision 5eebf2d761495948c04194bf465c817a749ad45d \
  --profile fast \
  --output benchmark_results.json \
  --warmup-runs 2 \
  --runs 10 \
  --save-audio benchmark-output.wav
```

Compare every ODE solver (sometimes informally called the inference
“optimizer”) at the same step count with:

```bash
vyvo-benchmark-solvers \
  --checkpoint checkpoints/Vyvo--echo-ft \
  --model-hf-id Vyvo/echo-ft \
  --model-revision 5eebf2d761495948c04194bf465c817a749ad45d \
  --profile fast \
  --num-steps 16 \
  --warmup-runs 1 \
  --runs 3 \
  --evaluate-asr
```

The final local 10-run fast-profile benchmark measured a 79.72 ms median TTFT
and 2.049 s median TTFA (2.082 s p95) for 3.52 seconds of audio.

The equal-step optimizer comparison was measured on an RTX 4090 with PyTorch
2.4.1/CUDA 12.4, FP32/TF32, EMA weights and a 3.52-second output:

| ODE solver | Steps | Median TTFT | Median TTFA | p95 TTFA | Median RTF | WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Euler | 16 | 56.46 ms | 2.001 s | 2.004 s | 0.568 | 0.0% |
| Heun | 16 | 113.05 ms | 4.027 s | 4.051 s | 1.144 | 0.0% |
| RK4 | 16 | 259.90 ms | 8.098 s | 8.099 s | 2.301 | 0.0% |

Each solver's generated WAV passed the ASR and signal-quality gate. Benchmark
TTFA does not include WAV file writing or the later ASR validation.
The p95 figures are preliminary because this comparison used three measured
runs per solver.

## Voice cloning

The inference API and every ODE solver now accept a reference recording:

```bash
vyvo-infer \
  --checkpoint path/to/speaker-conditioned-checkpoint \
  --reference-audio reference.wav \
  --text "This will use the reference speaker." \
  --output cloned.wav
```

Reference audio is converted to mono, resampled to the codec rate, limited to
30 seconds, encoded with DACVAE and aligned to speaker patches. A compatible
checkpoint must have been trained with speaker references and contain
versioned speaker-conditioning and patch-layout metadata.

The published `Vyvo/echo-ft` checkpoint is a fixed-voice model and cannot
meaningfully clone voices: its speaker encoder was frozen, its fine-tuning data
contains no speaker references, and its state dict has no speaker-conditioning
buffer. Passing `--reference-audio` to this checkpoint raises a clear error
instead of silently claiming a clone.

## DACVAE backends

| Backend | Description |
| --- | --- |
| `bundled` | Repository implementation and the default for compatibility |
| `fast` | Optional `fast-dacvae` model implementation |
| `auto` | Uses `fast` when the `fast-dacvae` distribution is installed, otherwise `bundled` |

The `fast` backend loads checkpoint architecture metadata and validates every
weight strictly. This is necessary because
[`facebook/dacvae-watermarked`](https://huggingface.co/facebook/dacvae-watermarked)
uses 48 kHz audio, hop length 1920 and 128-channel latents rather than the
external package's constructor defaults.

Vyvo Turbo intentionally does not call `fast-dacvae`'s current
`optimize_dacvae()` function. That function captures a fixed-size, full
encode-to-decode CUDA graph, while TTS needs to decode new, variable-length
latent tensors. The optional backend therefore provides compatible eager
loading, encoding and decoding; it does not currently claim the upstream
full-codec benchmark speedup for TTS generation.

Check the selected implementation without downloading model weights:

```bash
python -m vyvotts.dacvae --backend auto
```

## Prepare a dataset

For a Hugging Face dataset with `audio` and `text` columns:

```bash
python -m vyvotts.dataset.prepare_dataset \
  --source hf \
  --dataset owner/dataset \
  --output data/prepared
```

To prepare voice-cloning data, the source must also contain a speaker-ID
column with at least two utterances per retained speaker:

```bash
vyvo-prepare \
  --source hf \
  --dataset owner/multispeaker-dataset \
  --speaker-id-column speaker_id \
  --output data/prepared-with-references
```

The preparer deterministically selects different utterances from the same
speaker, never the target utterance itself, and drops rows without a usable
peer. This avoids leaking target content into the voice reference.

For local files:

```bash
python -m vyvotts.dataset.prepare_dataset \
  --source local \
  --input_dir data/audio \
  --transcript_file transcripts.txt \
  --output data/prepared
```

`transcripts.txt` uses one `filename|text` pair per line. Add
`--dacvae-backend fast` to either command to use the optional backend.

Prepared samples contain:

| Field | Shape | Description |
| --- | --- | --- |
| `latents` | `[D, T]` | DACVAE audio latents |
| `conditioning_ids` | `[L]` | Tokenized text and TTS control tokens |
| `speaker_latents` | `[D, T_ref]` | Optional speaker-reference latents |

## Training

Update dataset paths and model settings in
`vyvotts/configs/echodit_config.yaml`, then run:

```bash
python -m vyvotts.train
```

Speaker conditioning is disabled in the packaged configs by default. Enable
`use_speaker_conditioning` only for a dataset whose every row contains valid
`speaker_latents`; training now validates this before constructing the
Trainer. A from-scratch speaker encoder must not be frozen.

For distributed training:

```bash
torchrun --nproc_per_node=8 -m vyvotts.train
```

Set `dacvae_backend: "fast"` in the YAML file when the optional backend should
be used for validation decoding.

## Fine-tuning

Prepare a Hugging Face dataset:

```bash
python -m vyvotts.dataset.finetune_prepare \
  --dataset owner/dataset \
  --speaker-id-column speaker_id \
  --output_dir finetune_data
```

Update `vyvotts/configs/finetune_config.yaml`, then run:

```bash
python -m vyvotts.finetune
```

Both commands can also be launched with `torchrun`.

When adding speaker conditioning to a text-only checkpoint, set
`use_speaker_conditioning: true`, `initialize_speaker_conditioning: true`, and
`freeze_speaker_encoder: false`. New speaker-capable checkpoints record format
versions so legacy checkpoints trained with the old, incorrect patch layout
are rejected instead of being silently misinterpreted. The checkpoint also
records its speaker patch size so inference cannot construct an incompatible
encoder silently.

## Emotion tags

Dataset preparation and inference share one tokenizer implementation. Supported
tags include `<laugh>`, `<sigh>`, `<gasp>`, `<cry>`, `<whisper>`, `<shout>`,
`<pause>`, `<music>` and `<noise>`.

```python
audio = tts.synthesize("That was funny <laugh> Let me continue.")
```

The checkpoint must have been trained with tagged examples for these controls
to affect the generated audio. The published checkpoint has only the base
100,287-token vocabulary, so optional tags are encoded as literal text rather
than indexing nonexistent embedding rows.

## Current limitations

- This repository does not include an EchoDiT checkpoint.
- `Vyvo/echo-ft` is fixed-voice; voice cloning requires a separately trained,
  speaker-conditioned checkpoint.
- The model is non-streaming. TTFT is an internal latent-step metric and TTFA is
  when the complete waveform is available.
- Realtime SCM caching requires the separate `cache-dit` package; caching is
  disabled by default.
- `torch.compile` is experimental for this architecture; eager FP32/TF32 is the
  validated path.
- `fast-dacvae` and its CUDA dependencies are optional and Linux/NVIDIA focused.

## License

MIT. See [LICENSE](https://github.com/Vyvo-Labs/Vyvo-Turbo/blob/main/LICENSE).
