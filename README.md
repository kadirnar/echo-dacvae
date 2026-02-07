# VyvoTTS

Text-to-speech system using EchoDiT architecture with flow matching and DACVAE audio codec.

## Installation

```bash
pip install -e .
```

## Training with Speaker-ID (EchoTTS Style)

VyvoTTS supports speaker-ID based training following the EchoTTS architecture. Training uses tuples of (speaker_reference_audio, target_text, target_audio).

### Step 1: Prepare Dataset

Your HuggingFace dataset must have:
- `audio` column: `{"array": [...], "sampling_rate": int}`
- `text` column (or `transcript`, `sentence`)
- `speaker_id` column: Speaker identifier for grouping

```bash
# Edit configuration in vyvotts/dataset/prepare.py
DATASET_NAME = "username/dataset-name"
OUTPUT_DIR = "/path/to/output"
USE_SPEAKER_ID = True  # Enable speaker-ID training
SPEAKER_ID_COLUMN = "speaker_id"  # Column name for speaker ID
MAX_SPEAKER_REF_SECONDS = 120  # Max 2 minutes reference

# Run preparation (Single GPU)
python -m vyvotts.dataset.prepare

# Multi-GPU
torchrun --nproc_per_node=8 -m vyvotts.dataset.prepare

```

The prepared dataset will contain:
- `latents`: DACVAE encoded target audio
- `conditioning_ids`: Tokenized text with special tokens
- `speaker_latents`: DACVAE encoded speaker reference (up to 2 minutes)

### Step 2: Train

```bash
# Edit configuration in vyvotts/configs/echodit_config.yaml
# Set TTS_dataset_local to your prepared dataset path
# Key speaker-ID settings:
#   use_speaker_conditioning: true
#   cfg_dropout_text: 0.1      # 10% text dropout (independent)
#   cfg_dropout_speaker: 0.1   # 10% speaker dropout (independent)

# Single GPU
python -m vyvotts.train

# Multi-GPU
torchrun --nproc_per_node=8 -m vyvotts.train
```

## Training without Speaker-ID

For datasets without speaker information:

```bash
# Edit configuration in vyvotts/dataset/prepare.py
USE_SPEAKER_ID = False

# Prepare and train as above
python -m vyvotts.dataset.prepare
python -m vyvotts.train
```

## Fine-tuning with HuggingFace Dataset

### Step 1: Prepare Dataset

```bash
# Single GPU
python -m vyvotts.dataset.finetune_prepare \
    --dataset "username/dataset-name" \
    --output_dir "finetune_data"

# Multi-GPU
torchrun --nproc_per_node=8 -m vyvotts.dataset.finetune_prepare \
    --dataset "username/dataset-name" \
    --output_dir "finetune_data"
```

### Step 2: Fine-tune

```bash
# Edit configuration in vyvotts/configs/finetune_config.yaml
# Set dataset path and pretrained model path

# Single GPU
python -m vyvotts.finetune

# Multi-GPU
torchrun --nproc_per_node=8 -m vyvotts.finetune
```

## Inference

```bash
python -m vyvotts.inference
```

```python
from vyvotts import FlowMatchingTTSInference

tts = FlowMatchingTTSInference(
    flow_model_path="checkpoints/model.bin",
    device="cuda"
)

audio = tts.synthesize(text="Hello, world!", num_steps=64)
tts.save_audio(audio, "output.wav")
```

## Emilia Dataset

For Emilia dataset (json/mp3 format):

```bash
# Edit configuration in vyvotts/dataset/emilia_prepare.py
OUTPUT_DIR = "/path/to/output"
LANGUAGE = "EN"  # EN, ZH, DE, FR, JA, KO

# Run preparation
python -m vyvotts.dataset.emilia_prepare

# Multi-GPU
torchrun --nproc_per_node=8 -m vyvotts.dataset.emilia_prepare
```

## Emotion Tags (Expressive TTS)

VyvoTTS supports emotion/expression tags for expressive speech synthesis. During fine-tuning, the model learns to map these tags to corresponding sounds.

**Supported Tags:**

| Category | Tags |
|----------|------|
| Laughter | `<laugh>`, `<chuckle>` |
| Breathing | `<sigh>`, `<gasp>`, `<breath>`, `<exhale>`, `<inhale>`, `<yawn>` |
| Sounds | `<cough>`, `<clear_throat>`, `<sniffle>`, `<groan>` |
| Emotions | `<cry>`, `<sob>`, `<scream>` |
| Speech Style | `<whisper>`, `<shout>`, `<mumble>`, `<hum>`, `<sing>` |
| Pauses | `<pause>`, `<silence>` |
| Background | `<applause>`, `<music>`, `<noise>` |

**Usage:**

```python
# Text with emotion tags
text = "Hello <laugh> that was funny! <sigh> Anyway, let me continue."

# The model will produce laughter and sigh sounds at the tagged positions
audio = tts.synthesize(text=text, num_steps=64)
```

**Fine-tuning for Emotion Tags:**

1. Prepare a dataset where audio contains expressive elements (laughter, sighs, etc.)
2. Annotate text with corresponding emotion tags at the right positions
3. Fine-tune the pretrained model on this dataset

## Architecture

VyvoTTS follows the EchoTTS architecture:
- **Text Encoder**: Transformer encoder for text conditioning
- **Speaker Reference Encoder**: Processes reference audio latents with patching
- **DiT Decoder**: Flow matching decoder with joint attention to text and speaker

Independent CFG dropout is applied during training:
- 10% text dropout (independent)
- 10% speaker dropout (independent)

## License

MIT License
