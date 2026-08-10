# Echo DACVAE

![Echo DACVAE neural speech synthesis](docs/assets/echo-dacvae-hero.png)

Echo DACVAE is an experimental Python library for text-to-speech generation with EchoDiT,
flow matching, and a DACVAE waveform codec.

The default `Vyvo/echo-ft` checkpoint supports English text-to-speech only. It has no versioned
speaker or language-conditioning weights, so it cannot clone voices or synthesize multilingual or
cross-lingual speech. The current model also completes global ODE integration and DACVAE decoding
before audio is available: it is not streaming, and this project does not claim 50 concurrent users
or sub-100 ms first audio.

## Install

Python 3.10 or newer is required. An NVIDIA CUDA GPU is recommended for fast inference.

```bash
git clone https://github.com/kadirnar/echo-dacvae.git
cd echo-dacvae
python -m pip install -e ".[fast-dacvae]"
```

## Quick start

```python
from vyvotts import RealtimeTTSInference

with RealtimeTTSInference(
    device="cuda",
    dacvae_backend="fast",
    cache_mode="none",
    compile_model=True,
) as tts:
    audio = tts.synthesize_fast(
        "The quick brown fox jumps over the lazy dog.",
        config=tts.generation_profile("turbo"),
        duration=10.0,
    )
    tts.save_audio(audio, "output.wav")
```

Available generation profiles are `quality`, `balanced`, `fast`, and `turbo`. Compilation is lazy,
so production workloads should warm up every expected input shape.

## Checkpoint capabilities

Capabilities come from strictly versioned checkpoint metadata and matching trained tensors. Runtime
options cannot add capabilities to older weights.

| Checkpoint | Supported use |
| --- | --- |
| Default or legacy | English text-to-speech |
| Versioned language conditioning | Declared target languages |
| Versioned speaker conditioning | Voice cloning within declared coverage |
| Language + speaker + reference-language metadata | Declared target/reference pairs |

Target-text language and reference-audio language are independent. For example, this call requires
a checkpoint trained and versioned for Spanish targets and English references:

```python
from vyvotts import FlowMatchingTTSInference

tts = FlowMatchingTTSInference(flow_model_path="path/to/multilingual-speaker-checkpoint.pt")
audio = tts.synthesize(
    "Hola, esta voz se conserva entre idiomas.",
    language="es",
    reference_audio="english-speaker.wav",
    reference_language="en",
)
tts.save_audio(audio, "spanish.wav")
```

Invalid, incomplete, or inconsistent capability metadata is rejected rather than guessed.

## Training

Install the training dependencies, copy a packaged configuration, and launch the Python API:

```bash
python -m pip install -e ".[train]"
cp vyvotts/configs/echodit_config.yaml training.yaml
```

```python
# train_job.py
from vyvotts.train import train

if __name__ == "__main__":
    train("training.yaml")
```

```bash
python train_job.py
# Multi-GPU:
torchrun --standalone --nproc-per-node=8 train_job.py
```

Review `training.yaml` before launching. A model preset describes architecture shapes; it does not
provide trained quality or convert an existing checkpoint. Multilingual, speaker, cross-lingual,
and learned-duration features must be enabled in training and saved with matching version metadata.

## Benchmarking and serving

`vyvotts.benchmark.run_benchmark` records complete-waveform inference timing as JSON. Its TTFA is
the time until the complete audio is available, not a streaming first packet.

`vyvotts.serving` provides dependency-free request metadata, shape buckets, deadline scheduling,
stage timing, and deterministic synthetic load tests:

```python
from vyvotts.serving import run_synthetic_load_suite, write_json_result

report = run_synthetic_load_suite(target_language="tr", reference_language="es")
write_json_result(report, "synthetic-serving-report.json")
```

Synthetic results exercise scheduling and serialization only. They are network-free and GPU-free
and are not evidence of model throughput, streaming, or a serving SLA.

## Documentation

- [Serving contracts and synthetic load reports](docs/serving.md)
- [Inference optimization and the streaming research plan](docs/inference_optimization.md)
- [Post-pretraining and evaluation](docs/post_pretraining.md)

Private Hugging Face models require `HF_TOKEN` or `hf auth login`. Echo DACVAE exposes a Python API
and has no command-line interface.

## Development

```bash
python -m pip install -e ".[train,dev]"
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
python -m build
```

The bounded development workflow is recorded in [agent.md](agent.md), [loop.md](loop.md), and
[goal.md](goal.md).

## License

MIT. See [LICENSE](LICENSE).
