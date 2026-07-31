# Vyvo Turbo

Vyvo Turbo is an experimental text-to-speech toolkit built with EchoDiT,
flow matching and DACVAE audio latents.

> The repository does not include an EchoDiT checkpoint. The checkpoint and
> model configuration must use matching dimensions.

## Install

Requirements: Python 3.10+ and PyTorch. Training requires an NVIDIA CUDA GPU.

```bash
git clone https://github.com/Vyvo-Labs/Vyvo-Turbo.git
cd Vyvo-Turbo
pip install -e .
```

Optional packages:

```bash
pip install -e ".[train]"        # training and dataset tools
pip install -e ".[fast-dacvae]" # optional CUDA DACVAE backend
```

## Quick start

Download the published checkpoint:

```bash
vyvo-download --local-dir checkpoints/Vyvo--echo-ft
```

Private Hugging Face repositories require `HF_TOKEN` or `hf auth login`.

Generate speech:

```bash
vyvo-infer \
  --checkpoint checkpoints/Vyvo--echo-ft \
  --profile quality \
  --text "The quick brown fox jumps over the lazy dog." \
  --output output.wav
```

`--checkpoint` also accepts a checkpoint file or Hugging Face model ID.
Generation profiles are:

- `quality`: Heun, 50 steps
- `balanced`: Euler, 32 steps
- `fast`: Euler, 16 steps

Validate generated audio with an independent ASR and signal-quality check:

```bash
vyvo-evaluate \
  --audio output.wav \
  --text "The quick brown fox jumps over the lazy dog."
```

Run a repeatable performance benchmark:

```bash
vyvo-benchmark \
  --checkpoint checkpoints/Vyvo--echo-ft \
  --profile fast \
  --runs 10 \
  --output benchmark_results.json
```

The validated RTX 4090 fast-profile run generated 3.52 seconds of audio in
about 2.05 seconds median TTFA with 0% WER.

## Voice cloning

Voice cloning requires a speaker-conditioned checkpoint:

```bash
vyvo-infer \
  --checkpoint path/to/speaker-conditioned-checkpoint \
  --reference-audio reference.wav \
  --text "This will use the reference speaker." \
  --output cloned.wav
```

The published `Vyvo/echo-ft` model is fixed-voice and does not support voice
cloning. Reference audio is limited to 30 seconds.

## DACVAE backends

- `bundled`: built-in implementation and the default
- `fast`: optional `fast-dacvae` implementation
- `auto`: uses `fast` when installed, otherwise `bundled`

Add `--dacvae-backend fast` to inference or data-preparation commands to use
the optional backend.

The fast loader uses checkpoint metadata and strict weight validation. The
official DACVAE model uses 48 kHz audio, hop length 1920 and 128-channel
latents. Vyvo Turbo uses compatible eager encode/decode calls and does not use
the fixed-shape upstream `optimize_dacvae()` path for variable-length TTS.

## Data and training

Prepare a Hugging Face dataset containing `audio` and `text` columns:

```bash
vyvo-prepare \
  --source hf \
  --dataset owner/dataset \
  --output data/prepared
```

For voice-cloning data, add `--speaker-id-column speaker_id`. Each retained
speaker must have at least two usable utterances.

Update `vyvotts/configs/echodit_config.yaml`, then train:

```bash
vyvo-train
```

Fine-tuning uses `vyvotts/configs/finetune_config.yaml`:

```bash
vyvo-finetune
```

Run any command with `--help` for its complete options.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Notes

- The model is non-streaming; TTFA is the time until the full waveform exists.
- `torch.compile` is experimental; eager FP32/TF32 is the validated path.
- `fast-dacvae` is optional and intended for Linux/NVIDIA CUDA environments.

## License

MIT. See [LICENSE](LICENSE).
