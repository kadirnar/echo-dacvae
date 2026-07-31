# Vyvo Turbo

![Vyvo Turbo neural speech synthesis](docs/assets/vyvo-turbo-hero.png)

Fast experimental text-to-speech generation with EchoDiT, flow matching, and
DACVAE. The default model is `Vyvo/echo-ft`.

## Install

Requires Python 3.10+, PyTorch, and an NVIDIA CUDA GPU for the fast path.

```bash
git clone https://github.com/Vyvo-Labs/Vyvo-Turbo.git
cd Vyvo-Turbo
python -m pip install -e ".[fast-dacvae]"
```

## Generate speech

```python
from vyvotts import RealtimeTTSInference

with RealtimeTTSInference(
    device="cuda", dacvae_backend="fast", cache_mode="none", compile_model=True
) as tts:
    audio = tts.synthesize_fast(
        "The quick brown fox jumps over the lazy dog.",
        config=tts.generation_profile("turbo"),
        duration=10.0,
    )
    tts.save_audio(audio, "output.wav")
```

`cache_mode="none"` is intentional: full compilation was faster than Cache-DiT
on the tested RTX 4090. Compilation is lazy, so warm up each production shape.

## Performance

RTX 4090, PyTorch 2.8, CUDA 12.8, fast DACVAE, 16 Euler steps, 10 runs after
three warmups, and fixed 10-second English output.

| Runtime | TTFT median / P95 | TTFA median / P95 | Speedup |
| --- | ---: | ---: | ---: |
| Initial Cache-DiT eager | 96.72 / 115.79 ms | 1258.59 / 1297.74 ms | 1.00x |
| CPU-sync optimized eager | 62.97 / 65.36 ms | 961.60 / 993.64 ms | 1.31x |
| Compiled Cache-DiT + CUDA Graphs | 29.86 / 30.41 ms | 468.43 / 478.71 ms | 2.69x |
| Compiled fused CFG, no cache | 28.12 / 28.48 ms | 373.67 / 383.32 ms | 3.37x |
| + conditioning KV reuse | **28.02 / 28.13 ms** | **253.35 / 253.50 ms** | **4.97x** |

The optimized path generates 10 seconds of audio in 0.253 seconds, or 39.47x
faster than real time. Generation is non-streaming; TTFA is the complete audio.

## Notes

- Available profiles: `quality`, `balanced`, `fast`, and `turbo`.
- Voice cloning requires a speaker-conditioned checkpoint and `reference_audio`.
  The default checkpoint cannot clone voices; references are limited to 30 seconds.
- Private Hugging Face models require `HF_TOKEN` or `hf auth login`.
- Vyvo Turbo provides a Python API only; it has no CLI commands.

## Development

```bash
python -m pip install -e ".[train,dev]"
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
```

## License

MIT. See [LICENSE](LICENSE).
