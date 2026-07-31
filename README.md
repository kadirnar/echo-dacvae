![Vyvo Turbo neural speech synthesis](docs/assets/vyvo-turbo-hero.png)

# Vyvo Turbo

Vyvo Turbo is an experimental Python library for text-to-speech generation with
EchoDiT, flow matching, and DACVAE audio latents.

## Install

Requirements: Python 3.10+, PyTorch, and an NVIDIA CUDA GPU for training.

```bash
git clone https://github.com/Vyvo-Labs/Vyvo-Turbo.git
cd Vyvo-Turbo
pip install -e .
```

Optional packages:

```bash
pip install -e ".[train]"        # dataset and training tools
pip install -e ".[fast-dacvae]" # accelerated DACVAE backend
pip install -e ".[turbo]"       # Cache-DiT acceleration
```

The `turbo` extra uses Cache-DiT 1.5 and requires PyTorch 2.7.1 or newer.
Vyvo Turbo is used through its Python API and does not install CLI commands.

## Generate speech

```python
from vyvotts import FlowMatchingTTSInference

tts = FlowMatchingTTSInference(
    device="cuda",
    dacvae_backend="auto",
)
config = tts.generation_profile("quality")
audio = tts.synthesize_with_config(
    "The quick brown fox jumps over the lazy dog.",
    config,
)
tts.save_audio(audio, "output.wav")
```

The default checkpoint is `Vyvo/echo-ft`. Private Hugging Face repositories
require `HF_TOKEN` or `hf auth login`.

Available profiles:

| Profile | Solver | Steps | Optimization |
| --- | --- | ---: | --- |
| `quality` | Heun | 50 | None |
| `balanced` | Euler | 32 | None |
| `fast` | Euler | 16 | None |
| `turbo` | Euler | 16 | Cache-DiT DBCache + DMD |

`turbo` keeps the same 16 Euler steps as `fast`. Cache-DiT DBCache and DMD reduce
scheduled middle-block computations; actual latency depends on the GPU and input.

For the lowest measured steady-state NVIDIA GPU latency, combine the turbo
profile's numerical settings with full-backbone compilation, fused CFG, CUDA
Graphs, and the fast decoder. Set `cache_mode="none"` explicitly: on the RTX
4090 benchmark below, Cache-DiT helped eager execution but added overhead after
full compilation.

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

Compilation is lazy. The first request for a new text/duration shape can take
substantially longer; warm up with production shapes before measuring latency.

### RTX 4090 latency benchmark

The following results use `Vyvo/echo-ft`, PyTorch 2.8, CUDA 12.8, the fast
DACVAE backend, 16 Euler steps, and a fixed 10-second English output. Values are
calculated from 10 measured runs after three warmups.

| Runtime | TTFT median / P95 | TTFA median / P95 | TTFA speedup |
| --- | ---: | ---: | ---: |
| Initial Cache-DiT eager | 96.72 / 115.79 ms | 1258.59 / 1297.74 ms | 1.00x |
| CPU-sync optimized eager | 62.97 / 65.36 ms | 961.60 / 993.64 ms | 1.31x |
| Compiled Cache-DiT + CUDA Graphs | 29.86 / 30.41 ms | 468.43 / 478.71 ms | 2.69x |
| Compiled fused CFG, no cache | 28.12 / 28.48 ms | 373.67 / 383.32 ms | 3.37x |
| + invariant conditioning KV reuse | **28.02 / 28.13 ms** | **253.35 / 253.50 ms** | **4.97x** |

The fastest runtime produces 10 seconds of audio in 0.253 seconds, or about
39.47x faster than real time. TTFT is the first completed ODE integration step;
because generation is non-streaming, TTFA is when the complete waveform is on CPU.
The final row computes invariant text/speaker KV caches once per request instead
of repeating their encoders at every ODE evaluation.
A new fixed shape can take minutes to compile, so warm it up before serving traffic.

### ODE sampler comparison

Sampler cost is compared at the same 16 neural function evaluations (NFE), not
at the same step count. All rows use the compiled, fused-CFG, no-cache runtime,
three warmups, 10 measurements, the same 10-second text, and fixed seed sequence.
WER is measured on the final output with `WAV2VEC2_ASR_BASE_960H`.

| Sampler | Steps / NFE | TTFT median / P95 | TTFA median / P95 | RTF | WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Euler | 16 / 16 | **28.02 / 28.13 ms** | **253.35 / 253.50 ms** | **0.0253** | 25.0% |
| Midpoint | 8 / 16 | 38.65 / 38.90 ms | 254.94 / 255.41 ms | 0.0255 | 25.0% |
| Heun | 8 / 16 | 37.78 / 38.67 ms | 253.43 / 254.91 ms | 0.0253 | 25.0% |
| RK4 | 4 / 16 | 57.00 / 58.10 ms | 255.21 / 256.37 ms | 0.0255 | 25.0% |

Euler is the measured latency/quality winner: the alternatives do not improve
WER and all have slower TTFT and TTFA. Euler is also compatible with the eager
Cache-DiT path. WER is an intelligibility check, not a perceptual MOS.

## Voice cloning

Voice cloning requires a speaker-conditioned checkpoint:

```python
from vyvotts import FlowMatchingTTSInference

tts = FlowMatchingTTSInference(
    flow_model_path="path/to/speaker-conditioned-checkpoint",
    device="cuda",
)
audio = tts.synthesize_with_config(
    "This will use the reference speaker.",
    tts.generation_profile("quality"),
    reference_audio="reference.wav",
)
tts.save_audio(audio, "cloned.wav")
```

The published `Vyvo/echo-ft` checkpoint is fixed-voice and cannot clone voices.
Reference audio is limited to 30 seconds.

## DACVAE backends

- `bundled`: built-in implementation and default
- `fast`: optional [fast-dacvae](https://github.com/kadirnar/fast-dacvae) implementation
- `auto`: uses `fast` when available, otherwise `bundled`

Select a backend when creating the inference or dataset-preparation object:

```python
tts = FlowMatchingTTSInference(dacvae_backend="fast", device="cuda")
```

The fast loader builds the architecture from checkpoint metadata and validates
weights strictly. The official model uses 48 kHz audio, hop length 1920, and
128-channel latents. The fixed-shape `optimize_dacvae()` path is not used because
TTS decoding has variable lengths.

## Data and training

Prepare a Hugging Face dataset containing `audio` and `text` columns:

```python
from vyvotts.dataset.prepare_dataset import prepare_from_hf_dataset

prepare_from_hf_dataset(
    dataset_name="owner/dataset",
    output_dir="data/prepared",
    dacvae_backend="auto",
)
```

For voice-cloning data, pass `speaker_id_column="speaker_id"`. Each retained
speaker needs at least two usable utterances.

Training and fine-tuning use YAML configuration files:

```python
from vyvotts.finetune import finetune
from vyvotts.train import train

train("vyvotts/configs/echodit_config.yaml")
finetune("vyvotts/configs/finetune_config.yaml")
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Notes

- Generation is non-streaming; TTFA is measured when the full waveform exists.
- Compiled turbo mode uses fixed-shape CUDA Graphs; changing shapes can trigger recompilation.
- `fast-dacvae` targets Linux systems with NVIDIA CUDA.

## License

MIT. See [LICENSE](LICENSE).
