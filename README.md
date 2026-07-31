# Vyvo Turbo

![Vyvo Turbo neural speech synthesis](docs/assets/vyvo-turbo-hero.png)

Vyvo Turbo is an experimental Python library for text-to-speech generation with
EchoDiT, flow matching, and DACVAE audio latents. The default checkpoint is
`Vyvo/echo-ft`.

## Quick start

Requirements: Python 3.10+ and PyTorch. An NVIDIA CUDA GPU is recommended for
inference and required for training.

```bash
git clone https://github.com/Vyvo-Labs/Vyvo-Turbo.git
cd Vyvo-Turbo
python -m pip install -e .
```

```python
from vyvotts import FlowMatchingTTSInference

tts = FlowMatchingTTSInference(device="cuda", dacvae_backend="auto")
audio = tts.synthesize_with_config(
    "The quick brown fox jumps over the lazy dog.",
    tts.generation_profile("quality"),
)
tts.save_audio(audio, "output.wav")
```

Private Hugging Face repositories require `HF_TOKEN` or `hf auth login`. The
project exposes a Python API only; it does not install CLI commands.

### Generation profiles

| Profile | Solver | Steps | Cache |
| --- | --- | ---: | --- |
| `quality` | Heun | 50 | None |
| `balanced` | Euler | 32 | None |
| `fast` | Euler | 16 | None |
| `turbo` | Euler | 16 | Cache-DiT |

## Fast NVIDIA GPU inference

Install the accelerated decoder:

```bash
python -m pip install -e ".[fast-dacvae]"
```

The fastest measured compiled path uses the turbo numerical profile without
runtime caching. Full compilation was faster than Cache-DiT on the tested RTX
4090. Install `.[turbo]` only when using `cache_mode="cache_dit"`.

```python
from vyvotts import RealtimeTTSInference

tts = RealtimeTTSInference(
    device="cuda",
    dacvae_backend="fast",
    cache_mode="none",
    compile_model=True,
    compile_mode="reduce-overhead",
)
try:
    audio = tts.synthesize_fast(
        "The quick brown fox jumps over the lazy dog.",
        config=tts.generation_profile("turbo"),
        duration=10.0,
    )
finally:
    tts.close()
```

Compilation is lazy. Warm up each production text/duration shape before timing
it; a new fixed shape can take minutes to compile.

## Performance

RTX 4090, `Vyvo/echo-ft`, PyTorch 2.8, CUDA 12.8, fast DACVAE, 16 Euler steps,
and 10-second English output. Results are median/P95 over 10 runs after three
warmups.

| Runtime | TTFT | TTFA | Speedup |
| --- | ---: | ---: | ---: |
| Initial Cache-DiT eager | 96.72 / 115.79 ms | 1258.59 / 1297.74 ms | 1.00x |
| CPU-sync optimized eager | 62.97 / 65.36 ms | 961.60 / 993.64 ms | 1.31x |
| Compiled Cache-DiT + CUDA Graphs | 29.86 / 30.41 ms | 468.43 / 478.71 ms | 2.69x |
| Compiled fused CFG, no cache | 28.12 / 28.48 ms | 373.67 / 383.32 ms | 3.37x |
| + conditioning KV reuse | **28.02 / 28.13 ms** | **253.35 / 253.50 ms** | **4.97x** |

TTFT is the first completed ODE step. TTFA is the complete waveform on CPU;
generation is not streaming. The fastest path generates 10 seconds of audio in
0.253 seconds, or 39.47x faster than real time.

### Sampler comparison

Each sampler uses the same 16 neural function evaluations (NFE). WER is an
intelligibility check, not a perceptual quality score.

| Sampler | Steps / NFE | TTFT | TTFA | RTF | WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Euler | 16 / 16 | **28.02 / 28.13 ms** | **253.35 / 253.50 ms** | **0.0253** | 25.0% |
| Midpoint | 8 / 16 | 38.65 / 38.90 ms | 254.94 / 255.41 ms | 0.0255 | 25.0% |
| Heun | 8 / 16 | 37.78 / 38.67 ms | 253.43 / 254.91 ms | 0.0253 | 25.0% |
| RK4 | 4 / 16 | 57.00 / 58.10 ms | 255.21 / 256.37 ms | 0.0255 | 25.0% |

Euler provides the best measured latency with the same WER.

## DACVAE and voice cloning

| Backend | Behavior |
| --- | --- |
| `bundled` | Built-in default |
| `fast` | Optional CUDA-accelerated decoder |
| `auto` | Uses `fast` when installed, otherwise `bundled` |

Voice cloning requires a speaker-conditioned checkpoint. The published
`Vyvo/echo-ft` checkpoint is fixed-voice and cannot clone voices.

```python
from vyvotts import FlowMatchingTTSInference

tts = FlowMatchingTTSInference(
    flow_model_path="path/to/speaker-checkpoint",
    device="cuda",
)
audio = tts.synthesize_with_config(
    "Use the reference speaker.",
    tts.generation_profile("quality"),
    reference_audio="reference.wav",
)
```

Reference audio is limited to 30 seconds.

## Training and development

```bash
python -m pip install -e ".[train,dev]"
```

Training uses the packaged YAML configuration:

```python
from vyvotts.train import train

train("vyvotts/configs/echodit_config.yaml")
```

| Task | Command |
| --- | --- |
| Run tests | `python -m unittest discover -s tests -v` |
| Lint | `ruff check .` |
| Check formatting | `ruff format --check .` |
| Build package | `python -m build` |

Do not commit tokens, checkpoints, datasets, generated audio, or local paths.

## License

MIT. See [LICENSE](LICENSE).
