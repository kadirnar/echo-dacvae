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

Fast DACVAE, 16 Euler steps, three warmups, 10 measured runs, and fixed
10-second English output.

### RTX 4090

PyTorch 2.8 and CUDA 12.8.

| Optimization stage | TTFT | TTFA | Speedup |
| --- | ---: | ---: | ---: |
| Initial Cache-DiT eager | 96.72 ms | 1258.59 ms | 1.00x |
| CPU-sync optimized eager | 62.97 ms | 961.60 ms | 1.31x |
| Compiled Cache-DiT + CUDA Graphs | 29.86 ms | 468.43 ms | 2.69x |
| Compiled fused CFG, no cache | 28.12 ms | 373.67 ms | 3.37x |
| + conditioning KV reuse | 28.02 ms | 253.35 ms | 4.97x |

### RTX 5070 Ti

PyTorch 2.13 and CUDA 13.0.

| Optimization stage | TTFT | TTFA | Speedup |
| --- | ---: | ---: | ---: |
| Initial Cache-DiT eager | 47.03 ms | 758.48 ms | 1.00x |
| CPU-sync optimized eager | 44.94 ms | 730.21 ms | 1.04x |
| Compiled Cache-DiT + CUDA Graphs | 28.63 ms | 410.07 ms | 1.85x |
| Compiled fused CFG, no cache | 27.58 ms | 361.35 ms | 2.10x |
| + conditioning KV reuse | 28.26 ms | 329.42 ms | 2.30x |
| All optimizations, Cache-DiT retained | 29.03 ms | 339.29 ms | 2.24x |

Generation is non-streaming; TTFA is the complete audio.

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
