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

Install the optional
[`fast-dacvae`](https://github.com/kadirnar/fast-dacvae) backend with:

```bash
pip install -e ".[fast-dacvae]"
```

The default `bundled` backend works without this extra.

To download a Hugging Face checkpoint:

```bash
hf auth login
python hf_down.py --repo-id Vyvo/echo-ft --local-dir checkpoints
```

Public repositories do not require a login.

## Inference

```bash
python -m vyvotts.inference \
  --checkpoint checkpoints/model.bin \
  --text "Hello, world!" \
  --output output.wav
```

Select the external DACVAE implementation with
`--dacvae-backend fast`:

```bash
python -m vyvotts.inference \
  --checkpoint checkpoints/model.bin \
  --text "Hello, world!" \
  --output output.wav \
  --dacvae-backend fast
```

Python API:

```python
from vyvotts import FlowMatchingTTSInference

tts = FlowMatchingTTSInference(
    flow_model_path="checkpoints/model.bin",
    dacvae_backend="bundled",  # "bundled", "fast", or "auto"
    device="cuda",
)
audio = tts.synthesize("Hello, world!", num_steps=64)
tts.save_audio(audio, "output.wav")
```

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
  --output_dir finetune_data
```

Update `vyvotts/configs/finetune_config.yaml`, then run:

```bash
python -m vyvotts.finetune
```

Both commands can also be launched with `torchrun`.

## Emotion tags

Dataset preparation and inference share one tokenizer implementation. Supported
tags include `<laugh>`, `<sigh>`, `<gasp>`, `<cry>`, `<whisper>`, `<shout>`,
`<pause>`, `<music>` and `<noise>`.

```python
audio = tts.synthesize("That was funny <laugh> Let me continue.")
```

The checkpoint must have been trained with tagged examples for these controls
to affect the generated audio.

## Current limitations

- This repository does not include an EchoDiT checkpoint.
- Speaker-reference latents are supported by the training data path, but the
  public inference API does not yet accept a speaker reference.
- Realtime SCM caching requires the separate `cache-dit` package; caching is
  disabled by default.
- `fast-dacvae` and its CUDA dependencies are optional and Linux/NVIDIA focused.

## License

MIT. See [LICENSE](LICENSE).
