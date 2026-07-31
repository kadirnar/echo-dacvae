# Vyvo Turbo

Vyvo Turbo is an experimental text-to-speech toolkit built with EchoDiT,
flow matching and DACVAE audio latents.

## Quick start

Requirements: Python 3.10+ and PyTorch. Training and the optional fast DACVAE
backend require an NVIDIA CUDA GPU.

```bash
git clone https://github.com/Vyvo-Labs/Vyvo-Turbo.git
cd Vyvo-Turbo
pip install -e .
```

Install the optional
[`fast-dacvae`](https://github.com/kadirnar/fast-dacvae) backend:

```bash
pip install -e ".[fast-dacvae]"
```

Download a checkpoint:

```bash
python hf_down.py --repo-id Vyvo/echo-ft --local-dir checkpoints
```

Private Hugging Face repositories require `hf auth login` or `HF_TOKEN`.

## Inference

```bash
python -m vyvotts.inference \
  --checkpoint checkpoints/model.bin \
  --text "Hello, world!" \
  --output output.wav
```

Add `--dacvae-backend fast` to use the optional backend.

Available backends:

- `bundled`: built-in implementation and the default
- `fast`: optional `fast-dacvae` implementation
- `auto`: uses `fast` when installed, otherwise `bundled`

The fast backend loads checkpoint metadata and weights strictly. The official
model uses 48 kHz audio, hop length 1920 and 128-channel latents. Vyvo Turbo
uses eager encode/decode and does not call the fixed-shape `optimize_dacvae()`
path, which is incompatible with variable-length TTS latents.

## Data and training

Prepare a Hugging Face dataset containing `audio` and `text` fields:

```bash
python -m vyvotts.dataset.prepare_dataset \
  --source hf \
  --dataset owner/dataset \
  --output data/prepared
```

Update the paths in `vyvotts/configs/echodit_config.yaml`, then train:

```bash
python -m vyvotts.train
```

For other data sources, fine-tuning and distributed options, run the relevant
module with `--help`.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Notes

- This repository does not include an EchoDiT checkpoint.
- Model dimensions must match the checkpoint used for inference.
- `fast-dacvae` is optional and intended for Linux/NVIDIA CUDA environments.

## License

MIT. See [LICENSE](LICENSE).
