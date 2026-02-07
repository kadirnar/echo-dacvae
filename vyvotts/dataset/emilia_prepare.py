import os
import warnings
import gc
import shutil
import json
import io

import torch
import torch.distributed as dist
import numpy as np
import tiktoken
import torchaudio
import torchaudio.transforms as T
from datasets import load_dataset, Dataset, concatenate_datasets, load_from_disk
from tqdm import tqdm

from vyvotts.dacvae import DACVAE

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", category=FutureWarning)


# =============================================================================
# Configuration - Modify these parameters as needed
# =============================================================================
OUTPUT_DIR = "/scratch/huggingface/emilia-dacvae_tokenized"
LANGUAGE = "EN"  # EN, ZH, DE, FR, JA, KO
DATASET_TYPE = "Emilia"  # Emilia or Emilia-YODAS
DACVAE_MODEL = "facebook/dacvae-watermarked"
BATCH_SIZE = 1000
MAX_SAMPLES = None  # Set to a number to limit samples, None for all
# =============================================================================


# Tokenization constants
TOKENIZER_LENGTH = 100277  # tiktoken cl100k_base vocab size
START_OF_TEXT = TOKENIZER_LENGTH + 1
END_OF_TEXT = TOKENIZER_LENGTH + 2
START_OF_SPEECH = TOKENIZER_LENGTH + 3
END_OF_SPEECH = TOKENIZER_LENGTH + 4
START_OF_HUMAN = TOKENIZER_LENGTH + 5
END_OF_HUMAN = TOKENIZER_LENGTH + 6
START_OF_AI = TOKENIZER_LENGTH + 7
END_OF_AI = TOKENIZER_LENGTH + 8
PAD_TOKEN = TOKENIZER_LENGTH + 9

# Emotion/Expression Tags (for fine-tuning expressive TTS)
EMOTION_TAGS = {
    "<laugh>": TOKENIZER_LENGTH + 10,
    "<chuckle>": TOKENIZER_LENGTH + 11,
    "<sigh>": TOKENIZER_LENGTH + 12,
    "<gasp>": TOKENIZER_LENGTH + 13,
    "<cough>": TOKENIZER_LENGTH + 14,
    "<clear_throat>": TOKENIZER_LENGTH + 15,
    "<sniffle>": TOKENIZER_LENGTH + 16,
    "<groan>": TOKENIZER_LENGTH + 17,
    "<yawn>": TOKENIZER_LENGTH + 18,
    "<cry>": TOKENIZER_LENGTH + 19,
    "<sob>": TOKENIZER_LENGTH + 20,
    "<scream>": TOKENIZER_LENGTH + 21,
    "<whisper>": TOKENIZER_LENGTH + 22,
    "<shout>": TOKENIZER_LENGTH + 23,
    "<mumble>": TOKENIZER_LENGTH + 24,
    "<hum>": TOKENIZER_LENGTH + 25,
    "<sing>": TOKENIZER_LENGTH + 26,
    "<breath>": TOKENIZER_LENGTH + 27,
    "<exhale>": TOKENIZER_LENGTH + 28,
    "<inhale>": TOKENIZER_LENGTH + 29,
    "<pause>": TOKENIZER_LENGTH + 30,
    "<silence>": TOKENIZER_LENGTH + 31,
    "<applause>": TOKENIZER_LENGTH + 32,
    "<music>": TOKENIZER_LENGTH + 33,
    "<noise>": TOKENIZER_LENGTH + 34,
}

# Total vocab size including all special tokens
TOTAL_VOCAB_SIZE = TOKENIZER_LENGTH + 35  # Base + 10 special + 25 emotion tags


def setup_distributed():
    """Setup distributed training if available."""
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ.get("WORLD_SIZE", 1))

        os.environ.setdefault("NCCL_TIMEOUT", "7200")

        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            timeout=torch.distributed.timedelta(hours=2)
        )

        return local_rank, world_size, True
    return 0, 1, False


def cleanup_distributed():
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


class EmiliaPreparer:
    """Prepares Emilia dataset for VyvoTTS training."""

    def __init__(self, dacvae_model: str, device: str):
        self.device = device

        print(f"Loading DACVAE: {dacvae_model}")
        self.dacvae = DACVAE.load(dacvae_model)
        self.dacvae = self.dacvae.to(device)
        self.dacvae.eval()
        self.sample_rate = self.dacvae.sample_rate

        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    @torch.no_grad()
    def extract_latents(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract DACVAE latents from audio."""
        waveform = torch.from_numpy(np.array(audio)).float()

        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.dim() == 2 and waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sr != self.sample_rate:
            resampler = T.Resample(orig_freq=sr, new_freq=self.sample_rate)
            waveform = resampler(waveform)

        waveform = waveform.unsqueeze(0).to(self.device)
        latents = self.dacvae.encode(waveform)

        return latents.squeeze(0).cpu().numpy()

    def tokenize_text(self, text: str) -> list:
        """
        Tokenize text with special tokens and emotion tags.

        Emotion tags like <laugh>, <sigh>, <cry> are converted to special tokens
        instead of being encoded as regular text.
        """
        import re

        # Build regex pattern for all emotion tags
        emotion_pattern = '|'.join(re.escape(tag) for tag in EMOTION_TAGS.keys())
        pattern = f'({emotion_pattern})'

        # Split text by emotion tags, keeping the tags
        parts = re.split(pattern, text)

        token_ids = []
        for part in parts:
            if not part:
                continue
            if part in EMOTION_TAGS:
                # Add emotion tag as special token
                token_ids.append(EMOTION_TAGS[part])
            else:
                # Encode regular text
                encoded = self.tokenizer.encode(part)
                token_ids.extend(encoded)

        conditioning_ids = (
            [START_OF_HUMAN]
            + token_ids
            + [END_OF_HUMAN]
            + [START_OF_AI]
            + [START_OF_SPEECH]
        )
        return conditioning_ids

    def process_sample(self, sample: dict) -> dict:
        """
        Process a single Emilia sample.

        Emilia format:
        - sample["mp3"] = {"array": ndarray, "sampling_rate": int}
        - sample["json"] = {"text": str, ...}
        """
        try:
            audio_data = sample.get("mp3")
            if audio_data is None:
                return None

            if isinstance(audio_data, dict):
                if "array" in audio_data:
                    audio = np.array(audio_data["array"])
                    sr = audio_data.get("sampling_rate", self.sample_rate)
                elif "bytes" in audio_data:
                    audio_io = io.BytesIO(audio_data["bytes"])
                    waveform, sr = torchaudio.load(audio_io)
                    audio = waveform.numpy().flatten()
                else:
                    return None
            else:
                return None

            if len(audio) == 0:
                return None

            json_data = sample.get("json")
            if json_data is None:
                return None

            if isinstance(json_data, dict):
                text = json_data.get("text", "")
            elif isinstance(json_data, str):
                parsed = json.loads(json_data)
                text = parsed.get("text", "")
            elif isinstance(json_data, bytes):
                parsed = json.loads(json_data.decode("utf-8"))
                text = parsed.get("text", "")
            else:
                return None

            if not text:
                return None

            latents = self.extract_latents(audio, sr)
            conditioning_ids = self.tokenize_text(text)

            return {
                "latents": latents,
                "conditioning_ids": conditioning_ids,
            }
        except Exception:
            return None

    def process_batch(self, batch_data: list) -> dict:
        """Process a batch of samples."""
        processed = {
            "latents": [],
            "conditioning_ids": [],
        }

        for sample in batch_data:
            result = self.process_sample(sample)
            if result is not None:
                processed["latents"].append(result["latents"])
                processed["conditioning_ids"].append(result["conditioning_ids"])

        return processed


def merge_parts(input_dir: str, output_dir: str, batch_size: int = 500):
    """Merge multiple dataset parts into a single dataset."""
    part_dirs = sorted([
        os.path.join(input_dir, d)
        for d in os.listdir(input_dir)
        if d.startswith("part_")
    ])

    if not part_dirs:
        print("No parts found to merge")
        return None

    print(f"Found {len(part_dirs)} parts to merge")

    merged_datasets = []

    for i in tqdm(range(0, len(part_dirs), batch_size), desc="Loading batches"):
        batch_dirs = part_dirs[i:i + batch_size]
        batch_datasets = []

        for part_dir in tqdm(batch_dirs, desc=f"Batch {i//batch_size}", leave=False):
            try:
                ds = load_from_disk(part_dir)
                batch_datasets.append(ds)
            except Exception as e:
                print(f"Error loading {part_dir}: {e}")
                continue

        if batch_datasets:
            batch_merged = concatenate_datasets(batch_datasets)
            merged_datasets.append(batch_merged)
            print(f"Batch {i//batch_size}: {len(batch_merged)} samples")

    print("Final merge...")
    final_dataset = concatenate_datasets(merged_datasets)

    print(f"\nTotal samples: {len(final_dataset)}")
    print(f"Columns: {final_dataset.column_names}")

    print(f"Saving to {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    final_dataset.save_to_disk(output_dir)

    print(f"\nDone! Merged dataset saved to: {output_dir}")

    return final_dataset


def prepare_emilia_dataset(
    output_dir: str,
    language: str,
    dataset_type: str,
    dacvae_model: str,
    batch_size: int,
    max_samples: int,
):
    """Prepare Emilia dataset with distributed processing support."""
    local_rank, world_size, is_distributed = setup_distributed()
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    is_main = local_rank == 0

    if is_main:
        print("=" * 80)
        print("Emilia Dataset Preparation")
        print("=" * 80)
        print(f"Dataset: {dataset_type}/{language}")
        print(f"Output: {output_dir}")
        print(f"Device: {device}")
        print(f"World size: {world_size}")
        print("=" * 80)
        os.makedirs(output_dir, exist_ok=True)

    if is_distributed:
        dist.barrier()

    path = f"{dataset_type}/{language}/**/*.tar"
    dataset = load_dataset(
        "amphion/Emilia-Dataset",
        data_files={"train": path},
        split="train",
        streaming=True
    )

    if is_main:
        print("Dataset loaded in streaming mode")

    preparer = EmiliaPreparer(dacvae_model=dacvae_model, device=device)

    if is_main:
        print(f"DACVAE sample rate: {preparer.sample_rate}")

    batch_data = []
    sample_count = 0
    part_idx = local_rank

    dataset_iter = iter(dataset)

    try:
        for i, sample in enumerate(tqdm(dataset_iter, desc=f"GPU {local_rank}", disable=not is_main)):
            if is_distributed and i % world_size != local_rank:
                continue

            if max_samples and sample_count >= max_samples:
                break

            batch_data.append(sample)
            sample_count += 1

            if len(batch_data) >= batch_size:
                processed = preparer.process_batch(batch_data)

                if len(processed["latents"]) > 0:
                    ds = Dataset.from_dict(processed)
                    part_dir = os.path.join(output_dir, f"part_{part_idx:05d}")
                    ds.save_to_disk(part_dir)

                    if is_main:
                        print(f"Saved part {part_idx} with {len(ds)} samples")

                    part_idx += world_size if is_distributed else 1

                batch_data = []
                gc.collect()
                torch.cuda.empty_cache()

    except KeyboardInterrupt:
        if is_main:
            print("Interrupted! Saving remaining data...")

    if batch_data:
        processed = preparer.process_batch(batch_data)
        if len(processed["latents"]) > 0:
            ds = Dataset.from_dict(processed)
            part_dir = os.path.join(output_dir, f"part_{part_idx:05d}")
            ds.save_to_disk(part_dir)

    if is_distributed:
        dist.barrier()

    if is_main:
        print(f"\nGPU {local_rank}: {sample_count} samples processed")

        merged_dir = output_dir + "_merged"
        final_dataset = merge_parts(output_dir, merged_dir)

        if final_dataset is not None:
            for d in os.listdir(output_dir):
                if d.startswith("part_"):
                    shutil.rmtree(os.path.join(output_dir, d), ignore_errors=True)

            if os.path.exists(merged_dir):
                for f in os.listdir(merged_dir):
                    shutil.move(os.path.join(merged_dir, f), output_dir)
                shutil.rmtree(merged_dir, ignore_errors=True)

            print(f"\nDataset columns (for training):")
            print(f"  - latents: DACVAE encoded audio")
            print(f"  - conditioning_ids: Tokenized text with special tokens")
            print(f"\nTokenizer info:")
            print(f"  Tokenizer: tiktoken cl100k_base")
            print(f"  Vocab size: {TOKENIZER_LENGTH}")
            print(f"  Special tokens: {START_OF_TEXT} to {PAD_TOKEN}")

    cleanup_distributed()


if __name__ == "__main__":
    prepare_emilia_dataset(
        output_dir=OUTPUT_DIR,
        language=LANGUAGE,
        dataset_type=DATASET_TYPE,
        dacvae_model=DACVAE_MODEL,
        batch_size=BATCH_SIZE,
        max_samples=MAX_SAMPLES,
    )
