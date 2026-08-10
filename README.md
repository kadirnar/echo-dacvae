# Echo DACVAE

![Echo DACVAE neural speech synthesis](docs/assets/echo-dacvae-hero.png)

Fast experimental text-to-speech generation with EchoDiT, flow matching, and
DACVAE. The default `Vyvo/echo-ft` checkpoint is English-only and does not
contain speaker or language-conditioning weights.

The library currently provides scratch training, DDP data/training paths,
multiple model sizes, quality/speed inference profiles, and reproducible TTFA
benchmarks. The current EchoDiT sampler is **not a streaming model**: global ODE
integration finishes before DACVAE decode. Consequently, the repository does
not yet claim 50 concurrent users or sub-100 ms first audio on one GPU.

## Install

Requires Python 3.10+, PyTorch, and an NVIDIA CUDA GPU for the fast path.

```bash
git clone https://github.com/kadirnar/echo-dacvae.git
cd echo-dacvae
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

## Model sizes

Five packaged EchoDiT architecture families are available. Names describe
tensor shapes, not trained quality or measured speed:

| Preset | EchoDiT width | DiT layers | Main attention heads |
| --- | ---: | ---: | ---: |
| `tiny` | 256 | 8 | 8 |
| `small` | 384 | 12 | 8 |
| `medium` | 512 | 16 | 8 |
| `large` | 768 | 20 | 12 |
| `xlarge` | 1024 | 24 | 16 |

Use the factory when a checkpoint was trained with a named preset:

```python
from vyvotts import RealtimeTTSInference, list_model_presets

print(list_model_presets())
tts = RealtimeTTSInference.from_preset(
    "small",
    flow_model_path="checkpoints/small/final/flow_model/pytorch_model.bin",
    device="cuda",
)
```

Checkpoint tensor shapes must match the selected preset. A name does not
convert existing `xlarge` weights into a smaller model. Custom configurations
remain supported by specifying every architecture field explicitly.

### Architecture review and next experiments

The current model predicts the complete utterance as 128-dimensional continuous
DACVAE latents with global bidirectional attention. The official DACVAE default
uses a 44.1 kHz sample rate and a 512-sample hop (about 86 latent frames per
second), and its encoder samples from the VAE posterior. Legacy checkpoints use
the bounded character-count heuristic unless the caller supplies a duration.

EchoDiT v2 adds an optional token-sum duration head. It predicts a non-negative
frame contribution for every valid encoded text token, optionally conditions
those contributions on the speaker state, and trains against
`log1p(valid_DACVAE_frames)` with Huber loss. At inference, a strictly versioned
v2 checkpoint uses the learned frame count automatically; an explicit
`duration=` still wins. The target-language embedding is part of the encoded
text state, while reference audio remains an independent optional speaker
input. No released or legacy weight gains this behavior from the library update.

These are training-design choices, not just inference settings. Current systems
provide useful experiment directions: [Irodori-TTS](https://github.com/Aratako/Irodori-TTS)
uses smaller deterministic codec latents and a learned duration predictor;
[LongCat-AudioDiT](https://arxiv.org/abs/2603.29339) reports that codec
reconstruction quality alone does not select the best downstream TTS latent;
[F5-TTS](https://arxiv.org/abs/2410.06885) trains an explicit text/speech
alignment path; and streaming systems such as
[CosyVoice 2](https://arxiv.org/abs/2412.10117) use causal or chunk-aware
generation. Echo DACVAE should compare those choices with newly trained, versioned
checkpoints. Existing weights must retain their original codec distribution,
duration behavior, and non-streaming capability declaration.

## Multilingual checkpoints

Echo DACVAE has a stable language registry and carries language IDs through
dataset preparation, collation, training, checkpoint loading, CFG, inference,
benchmarking, and transcript evaluation. A checkpoint must actually be trained
with `use_language_conditioning: true`; passing a language code cannot make the
default English checkpoint multilingual.

```python
from vyvotts import FlowMatchingTTSInference

# The checkpoint metadata determines the allowed language set.
tts = FlowMatchingTTSInference(flow_model_path="path/to/multilingual-checkpoint.pt")
audio = tts.synthesize("Merhaba dünya", language="tr")
tts.save_audio(audio, "turkish.wav")
```

Language values accept canonical codes and registered aliases, then normalize
to stable BCP 47-style codes. The current registry covers `en`, `ar`, `cs`,
`de`, `es`, `fr`, `hi`, `hu`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `ru`, `tr`,
`zh-Hans`, and `zh-Hant`. The library does not guess the language from text.

For multilingual training, prepared rows need `language` or `language_id`, and
the training configuration must list exactly the languages represented by the
checkpoint:

```yaml
use_language_conditioning: true
supported_languages: [en, es, tr]
freeze_language_embedding: false

# Use this only when adding language conditioning to existing monolingual weights.
initialize_language_conditioning: true
```

For a new model trained from scratch, leave every `initialize_*` option false.
Those options authorize adding new state to a pretrained checkpoint; they are
not declarations that the old weights already know the new capability. The
trainer checks that the observed prepared-data languages exactly equal
`supported_languages` before saving capability metadata.

Prepare multilingual, speaker-conditioned Hugging Face data with explicit
columns for the utterance language and speaker identity:

```python
from vyvotts.dataset import prepare_finetune_dataset

prepare_finetune_dataset(
    "owner/multilingual-speech",
    output_dir="finetune_data",
    audio_column="audio",
    language_column="language",
    speaker_id_column="speaker_id",
    session_id_column="session_id",
    require_cross_session_references=True,
)
```

Each prepared row keeps the target transcript/audio language in `language` and
the independently selected same-speaker reference language in
`speaker_language`. Reference selection is deterministic for a fixed
`reference_seed` and never reuses the target utterance.

## Scratch and multi-GPU training

`vyvotts.train.train` constructs EchoDiT from scratch when no pretrained
checkpoint is configured. Speech is trained against latents produced by the
configured DACVAE codec. Set a model family in YAML:

```yaml
model_preset: small
pretrained_checkpoint: null
dacvae_model: facebook/dacvae-watermarked
dacvae_backend: bundled
dacvae_latent_dim: 128

use_language_conditioning: true
supported_languages: [en, es, tr]
use_speaker_conditioning: true
supported_reference_languages: [en, es, tr]

# EchoDiT v2 state must be learned by this run.
use_duration_predictor: true
duration_predictor_hidden_size: 256
duration_predictor_num_layers: 2
duration_predictor_use_speaker: true
duration_loss_weight: 0.1
duration_huber_delta: 1.0
```

If explicit architecture fields appear beside `model_preset`, they must match
it exactly. This prevents a run from being labeled `small` while saving
different checkpoint shapes.

Echo DACVAE remains a Python library, so create a small launch file rather than
using a package CLI:

```python
# train_job.py
from vyvotts.train import train

if __name__ == "__main__":
    train("training.yaml")
```

Run it on one GPU with `python train_job.py`, or use one torchrun process per
GPU:

```bash
torchrun --standalone --nproc-per-node=8 train_job.py
```

The scratch and fine-tuning paths read `LOCAL_RANK`, `RANK`, and `WORLD_SIZE`,
select the local CUDA device before allocating EchoDiT, EMA, or validation
DACVAE state, and then use DDP through Transformers Trainer. The packaged
`accelerate_config.yaml` and `multi_node.yaml` files describe DDP rather than
FSDP.

Dataset preparation supports the same torchrun launch pattern. Standard and
fine-tuning preparation use deterministic strided shards, while Emilia's
streaming dataset applies a global `max_samples` limit before rank ownership.
Only global rank zero downloads/merges shared artifacts. For example:

```python
# prepare_job.py
from vyvotts.dataset import prepare_dataset

if __name__ == "__main__":
    prepare_dataset(
        dataset_name="owner/multilingual-speech",
        output_dir="prepared",
        split="train",
        dacvae_model="facebook/dacvae-watermarked",
        max_samples=0,
        push_to_hub="",
        use_speaker_id=True,
        language_column="language",
        reference_seed=1234,
    )
```

```bash
torchrun --standalone --nproc-per-node=8 prepare_job.py
```

An actual multi-GPU CUDA smoke run is still required on the intended training
machine; the default test suite validates rank, device, sharding, and
configuration contracts without requiring GPUs.

## Cross-lingual voice cloning

Target text language and reference-audio language are independent:

```python
tts = FlowMatchingTTSInference(flow_model_path="path/to/multilingual-speaker-checkpoint.pt")
audio = tts.synthesize(
    "Hola, esta voz se conserva entre idiomas.",
    language="es",
    reference_audio="english-speaker.wav",
    reference_language="en",
)
```

This requires one checkpoint with versioned language and speaker conditioning,
plus separate metadata naming the source-reference languages actually present
during training. Merely combining a language embedding with a speaker encoder
does not prove cross-lingual training. The API fails before synthesis when the
target or reference language is outside the checkpoint's exact declared set.

The corresponding training settings are:

```yaml
use_language_conditioning: true
supported_languages: [en, es, tr]           # target speech/text coverage
use_speaker_conditioning: true
supported_reference_languages: [en, es]     # reference-audio coverage

# Set these only when adding the states to an older pretrained checkpoint.
initialize_language_conditioning: true
initialize_speaker_conditioning: true
initialize_cross_lingual_capability: true
```

The same independent language pair is accepted by real-time inference:

```python
from vyvotts import RealtimeTTSInference

with RealtimeTTSInference(
    flow_model_path="path/to/multilingual-speaker-checkpoint.pt",
    device="cuda",
) as tts:
    audio = tts.synthesize_fast(
        "Merhaba, bu ses diller arasında korunuyor.",
        language="tr",
        reference_audio="spanish-speaker.wav",
        reference_language="es",
    )
```

These boundaries follow the useful separation demonstrated by multilingual
zero-shot TTS systems such as [YourTTS](https://arxiv.org/abs/2112.02418) and
[VALL-E X](https://arxiv.org/abs/2303.03926): a source-language acoustic prompt
provides speaker information while an explicit target-language signal controls
the synthesized speech. Actual intelligibility and speaker preservation still
need to be measured for every trained checkpoint and language pair.

### Post-pretraining for WER and voice quality

Post-pretraining is population-level continuation of the shared model, not adaptation to a user or
evaluation voice. Release speakers remain absent from training, replay, synthetic, and preference
data; they provide only reference audio at evaluation or inference time.

The staged recipe covers a speaker-disjoint dataset contract, high-quality multilingual
continuation, cross-session and cross-lingual reference training, hard-text intelligibility
training, and separate WER/CER, speaker-similarity, and human-listening promotion gates. See
[Post-Pretraining for Intelligibility and Zero-Shot Voice Cloning](docs/post_pretraining.md).

### Checkpoint compatibility

| Checkpoint state | Supported behavior |
| --- | --- |
| Legacy/default, no versioned conditioning | English text-to-speech only |
| Versioned speaker conditioning only | English same-language voice cloning |
| Versioned target-language conditioning only | Declared target languages, no voice cloning |
| Language + speaker, no reference-language metadata | Same-language cloning only |
| Language + speaker + reference-language metadata | Declared target/reference pairs only |
| EchoDiT v2 duration tensors + complete version metadata | Automatic learned frame count |

Partial, unversioned, shape-inconsistent, or semantically mismatched metadata is
rejected. Loading options cannot disable capabilities present in a checkpoint,
relabel same-shaped language embeddings with a different language set, or make
a legacy checkpoint claim learned duration. To add a new duration head during
fine-tuning, set `initialize_duration_predictor: true` and keep a positive
`duration_loss_weight`; the loader then permits exactly the new v2 tensors and
no other missing state.

### Evaluation and benchmarking

For reproducible evaluation, `vyvotts.quality.cross_lingual_quality_report`
combines target-language WER/CER with cosine similarity from fixed external
speaker-verification embeddings. Record both model identities. Echo DACVAE does
not label its internal conditioning latents as an independent verification
score and does not provide unmeasured global pass/fail thresholds.

```python
from vyvotts.quality import cross_lingual_quality_report

report = cross_lingual_quality_report(
    reference_text="Hola, esta voz se conserva entre idiomas.",
    hypothesis_text=asr_transcript,
    reference_speaker_embedding=reference_embedding,
    synthesized_speaker_embedding=synthesized_embedding,
    target_language="es",
    reference_language="en",
    asr_model="org/fixed-multilingual-asr@revision",
    speaker_verification_model="org/fixed-speaker-model@revision",
    # Set these only after establishing per-language-pair baselines.
    maximum_error_rate=chosen_error_threshold,
    minimum_speaker_similarity=chosen_similarity_threshold,
)
```

Performance runs preserve the same pair and checkpoint capabilities in their
JSON record:

```python
from vyvotts.benchmark import run_benchmark

result = run_benchmark(
    checkpoint="path/to/multilingual-speaker-checkpoint.pt",
    text="Hola, esta voz se conserva entre idiomas.",
    language="es",
    reference_audio="english-speaker.wav",
    reference_language="en",
    output="cross-lingual-benchmark.json",
)
```

Benchmark timing is not a quality claim. A checkpoint must be evaluated on a
held-out target/reference language matrix before its learned multilingual or
cross-lingual capability is reported.

### Streaming and 50-user serving target

`RealtimeTTSInference` optimizes complete-utterance latency but does not emit an
independently playable packet before the full latent sequence is sampled.
Splitting its completed waveform would only be transport chunking, not model
streaming. Genuine streaming flow matching requires a trained blockwise or
incremental receptive field plus continuity and quality evaluation.

The existing TTFA benchmark measures one request and records complete-audio
availability. A 50-user claim additionally requires a concurrency-aware
scheduler or dynamic batcher and a load report containing queue delay,
throughput, failures, first-audio median/p95/p99, and peak GPU memory. The
sub-100 ms target must be demonstrated for a named GPU, checkpoint, text and
duration distribution, language pair, precision, warmups, and batch-delay
policy; it is not established by the current RTX single-request tables.

The dependency-free `vyvotts.serving` package now defines the measurement and
scheduling boundary for that future integration. It provides immutable request
metadata, exact shape keys, admission and deadline state, deterministic
first-block/continuation scheduling, stage timing, and a clock-injected
synthetic load suite:

```python
from vyvotts.serving import run_synthetic_load_suite, write_json_result

report = run_synthetic_load_suite(
    target_language="tr",
    reference_language="es",
)
write_json_result(report, "synthetic-serving-report.json")
```

The suite covers synchronized bursts and steady streams at 1, 8, 16, 32, and
50 clients without sleeping, loading a checkpoint, using a network, or using a
GPU. Every output is marked `synthetic=true`, `model_streaming=false`, and
`named_gpu_streaming_evidence=false`. It tests scheduler and serialization
semantics only; its made-up service times are not throughput or TTFA evidence.
Existing benchmark JSON keeps its legacy timing names and values, adds a stage
view, and is explicitly marked as a complete-waveform, non-streaming result.

See [`docs/serving.md`](docs/serving.md) for the exact key, priority, timing,
and report contracts.

The primary-source research, compatible optimization matrix, proposed blockwise/causal
architecture, scheduler design, and reproducible 50-client release gate are documented in
[`docs/inference_optimization.md`](docs/inference_optimization.md).

## Notes

- Available profiles: `quality`, `balanced`, `fast`, and `turbo`.
- Voice cloning requires a speaker-conditioned checkpoint and `reference_audio`.
  The default checkpoint cannot clone voices; references are limited to 30 seconds.
- Multilingual and cross-lingual calls require versioned checkpoint metadata;
  legacy checkpoints are intentionally treated as English-only, and source
  reference coverage is never inferred from a speaker encoder.
- Private Hugging Face models require `HF_TOKEN` or `hf auth login`.
- Echo DACVAE provides a Python API only; it has no CLI commands.

## Development

```bash
python -m pip install -e ".[train,dev]"
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
python -m build
```

The repository's bounded improvement protocol is documented in
[`agent.md`](agent.md), [`loop.md`](loop.md), and [`goal.md`](goal.md). It records
research and verification evidence but never publishes autonomous changes or
unverified model-quality claims.

## License

MIT. See [LICENSE](LICENSE).
