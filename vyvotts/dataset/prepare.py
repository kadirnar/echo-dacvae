import os
import warnings
import shutil
import random
from collections import defaultdict

import torch
import torch.distributed as dist
import numpy as np
import tiktoken
import torchaudio.transforms as T
from datasets import load_dataset, Dataset, concatenate_datasets, load_from_disk
from tqdm import tqdm
from huggingface_hub import snapshot_download

from vyvotts.dacvae import DACVAE

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", category=FutureWarning)


# =============================================================================
# Configuration - Modify these parameters as needed
# =============================================================================
DATASET_NAME = "username/dataset-name"  # HuggingFace dataset name
OUTPUT_DIR = "/scratch/huggingface/dataset-dacvae_tokenized"
SPLIT = "train"
DACVAE_MODEL = "facebook/dacvae-watermarked"
MAX_SAMPLES = None  # Set to a number to limit samples, None for all
PUSH_TO_HUB = None  # Set to "username/repo-name" to push, None to skip

# Speaker-ID settings
USE_SPEAKER_ID = True  # Enable speaker-ID based training
SPEAKER_ID_COLUMN = "speaker_id"  # Column name for speaker ID
MAX_SPEAKER_REF_SECONDS = 120  # Max speaker reference duration (2 minutes)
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


class DatasetPreparer:
    """Prepares standard text/audio datasets for VyvoTTS training."""

    def __init__(self, dacvae_model: str, device: str, max_speaker_ref_seconds: int = 120):
        self.device = device
        self.max_speaker_ref_seconds = max_speaker_ref_seconds

        print(f"Loading DACVAE: {dacvae_model}")
        self.dacvae = DACVAE.load(dacvae_model)
        self.dacvae = self.dacvae.to(device)
        self.dacvae.eval()
        self.sample_rate = self.dacvae.sample_rate
        self.max_speaker_ref_samples = max_speaker_ref_seconds * self.sample_rate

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

    @torch.no_grad()
    def extract_speaker_latents(self, audio_list: list) -> np.ndarray:
        """
        Extract speaker reference latents from multiple audio samples.

        Concatenates audio samples up to max_speaker_ref_seconds and extracts latents.

        Args:
            audio_list: List of (audio_array, sample_rate) tuples

        Returns:
            Speaker reference latents [D, T_speaker]
        """
        concatenated_audio = []
        total_samples = 0

        for audio, sr in audio_list:
            waveform = torch.from_numpy(np.array(audio)).float()

            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
            elif waveform.dim() == 2 and waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)

            if sr != self.sample_rate:
                resampler = T.Resample(orig_freq=sr, new_freq=self.sample_rate)
                waveform = resampler(waveform)

            # Check if adding this would exceed max duration
            remaining = self.max_speaker_ref_samples - total_samples
            if remaining <= 0:
                break

            if waveform.shape[1] > remaining:
                waveform = waveform[:, :remaining]

            concatenated_audio.append(waveform)
            total_samples += waveform.shape[1]

        if not concatenated_audio:
            return None

        # Concatenate all audio
        speaker_audio = torch.cat(concatenated_audio, dim=1)
        speaker_audio = speaker_audio.unsqueeze(0).to(self.device)

        latents = self.dacvae.encode(speaker_audio)
        return latents.squeeze(0).cpu().numpy()

    def tokenize_text(self, text: str) -> list:
        """
        Tokenize text with special tokens and emotion tags.

        Emotion tags like <laugh>, <sigh>, <cry> are converted to special tokens
        instead of being encoded as regular text. This allows the model to learn
        to produce the corresponding sounds during fine-tuning.

        Example:
            "Hello <laugh> how are you?" ->
            [START_OF_HUMAN, ..hello tokens.., LAUGH_TOKEN, ..how are you tokens.., END_OF_HUMAN, START_OF_AI, START_OF_SPEECH]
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

    def process_sample(self, sample: dict, speaker_ref_audio: list = None) -> dict:
        """
        Process a single sample with standard text/audio format.

        Expected format:
        - sample["audio"] = {"array": ndarray, "sampling_rate": int}
        - sample["text"] or sample["transcript"] or sample["sentence"] = str

        Args:
            sample: Dataset sample
            speaker_ref_audio: List of (audio_array, sample_rate) tuples for speaker reference
        """
        try:
            audio_data = sample.get("audio")
            if audio_data is None or not isinstance(audio_data, dict):
                return None

            if "array" not in audio_data:
                return None

            audio = np.array(audio_data["array"])
            sr = audio_data.get("sampling_rate", self.sample_rate)

            if len(audio) == 0:
                return None

            text = (
                sample.get("text") or
                sample.get("transcript") or
                sample.get("sentence") or
                ""
            )

            if not text:
                return None

            latents = self.extract_latents(audio, sr)
            conditioning_ids = self.tokenize_text(text)

            result = {
                "latents": latents,
                "conditioning_ids": conditioning_ids,
            }

            # Extract speaker reference latents if provided
            if speaker_ref_audio:
                speaker_latents = self.extract_speaker_latents(speaker_ref_audio)
                if speaker_latents is not None:
                    result["speaker_latents"] = speaker_latents

            return result
        except Exception:
            return None


def prepare_dataset(
    dataset_name: str,
    output_dir: str,
    split: str,
    dacvae_model: str,
    max_samples: int,
    push_to_hub: str,
    use_speaker_id: bool = False,
    speaker_id_column: str = "speaker_id",
    max_speaker_ref_seconds: int = 120,
):
    """Prepare a HuggingFace dataset with distributed processing support."""
    local_rank, world_size, is_distributed = setup_distributed()
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    is_main = local_rank == 0

    if is_main:
        print("=" * 80)
        print("VyvoTTS Dataset Preparation")
        print("=" * 80)
        print(f"Dataset: {dataset_name}")
        print(f"Output: {output_dir}")
        print(f"Device: {device}")
        print(f"World size: {world_size}")
        print(f"Speaker-ID training: {use_speaker_id}")
        print("=" * 80)

        snapshot_download(
            repo_id=dataset_name,
            repo_type="dataset",
            revision="main",
            max_workers=64,
        )

    if is_distributed:
        dist.barrier()

    ds = load_dataset(dataset_name, split=split)

    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    if is_main:
        print(f"Dataset size: {len(ds)} samples")

    preparer = DatasetPreparer(
        dacvae_model=dacvae_model,
        device=device,
        max_speaker_ref_seconds=max_speaker_ref_seconds,
    )

    if is_main:
        print(f"DACVAE sample rate: {preparer.sample_rate}")

    # Build speaker index if using speaker-ID training
    speaker_to_indices = None
    if use_speaker_id:
        if is_main:
            print(f"\nBuilding speaker index from '{speaker_id_column}' column...")

        speaker_to_indices = defaultdict(list)
        for idx in range(len(ds)):
            speaker_id = ds[idx].get(speaker_id_column)
            if speaker_id is not None:
                speaker_to_indices[speaker_id].append(idx)

        if is_main:
            print(f"Found {len(speaker_to_indices)} unique speakers")
            speaker_counts = [len(v) for v in speaker_to_indices.values()]
            print(f"Samples per speaker: min={min(speaker_counts)}, max={max(speaker_counts)}, avg={np.mean(speaker_counts):.1f}")

    if is_distributed:
        indices = list(range(local_rank, len(ds), world_size))
        ds_shard = ds.select(indices)
        # Map original indices for speaker reference lookup
        shard_to_original = {i: indices[i] for i in range(len(indices))}
    else:
        ds_shard = ds
        shard_to_original = {i: i for i in range(len(ds))}

    processed_examples = []
    skipped_count = 0

    iterator = tqdm(range(len(ds_shard)), desc=f"GPU {local_rank}", disable=not is_main)
    for i in iterator:
        try:
            example = ds_shard[i]
            original_idx = shard_to_original[i]

            # Get speaker reference audio if using speaker-ID training
            speaker_ref_audio = None
            if use_speaker_id and speaker_to_indices is not None:
                speaker_id = example.get(speaker_id_column)
                if speaker_id is not None and speaker_id in speaker_to_indices:
                    # Get other samples from same speaker (excluding current)
                    same_speaker_indices = [
                        idx for idx in speaker_to_indices[speaker_id]
                        if idx != original_idx
                    ]

                    if same_speaker_indices:
                        # Randomly select reference samples
                        num_refs = min(5, len(same_speaker_indices))
                        ref_indices = random.sample(same_speaker_indices, num_refs)

                        speaker_ref_audio = []
                        for ref_idx in ref_indices:
                            ref_sample = ds[ref_idx]
                            ref_audio_data = ref_sample.get("audio")
                            if ref_audio_data and "array" in ref_audio_data:
                                ref_audio = np.array(ref_audio_data["array"])
                                ref_sr = ref_audio_data.get("sampling_rate", preparer.sample_rate)
                                speaker_ref_audio.append((ref_audio, ref_sr))

            result = preparer.process_sample(example, speaker_ref_audio)
            if result is not None:
                processed_examples.append(result)
            else:
                skipped_count += 1
        except Exception:
            skipped_count += 1
            continue

    print(f"[GPU {local_rank}] Processed {len(processed_examples)}, skipped {skipped_count}")

    if is_distributed:
        shard_path = f"{output_dir}_shard_{local_rank}"
        shard_ds = Dataset.from_list(processed_examples)
        shard_ds.save_to_disk(shard_path)

        dist.barrier()

        if is_main:
            print("\nCombining shards from all GPUs...")
            all_datasets = []
            for rank in range(world_size):
                shard_path = f"{output_dir}_shard_{rank}"
                shard_ds = load_from_disk(shard_path)
                all_datasets.append(shard_ds)

            final_ds = concatenate_datasets(all_datasets)
            print(f"Total samples: {len(final_ds)}")

            os.makedirs(output_dir, exist_ok=True)
            final_ds.save_to_disk(output_dir)

            for rank in range(world_size):
                shutil.rmtree(f"{output_dir}_shard_{rank}", ignore_errors=True)

            if push_to_hub:
                print(f"Pushing to {push_to_hub}...")
                final_ds.push_to_hub(push_to_hub, private=True)
    else:
        final_ds = Dataset.from_list(processed_examples)
        print(f"Total samples: {len(final_ds)}")

        os.makedirs(output_dir, exist_ok=True)
        final_ds.save_to_disk(output_dir)

        if push_to_hub:
            print(f"Pushing to {push_to_hub}...")
            final_ds.push_to_hub(push_to_hub, private=True)

    if is_main:
        print(f"\nDataset saved to: {output_dir}")
        print(f"\nDataset columns:")
        print(f"  - latents: DACVAE encoded audio")
        print(f"  - conditioning_ids: Tokenized text with special tokens")
        if use_speaker_id:
            print(f"  - speaker_latents: DACVAE encoded speaker reference (up to {max_speaker_ref_seconds}s)")
        print(f"\nTokenizer info:")
        print(f"  Tokenizer: tiktoken cl100k_base")
        print(f"  Vocab size: {TOKENIZER_LENGTH}")
        print(f"  Special tokens: {START_OF_TEXT} to {PAD_TOKEN}")

    cleanup_distributed()


if __name__ == "__main__":
    prepare_dataset(
        dataset_name=DATASET_NAME,
        output_dir=OUTPUT_DIR,
        split=SPLIT,
        dacvae_model=DACVAE_MODEL,
        max_samples=MAX_SAMPLES,
        push_to_hub=PUSH_TO_HUB,
        use_speaker_id=USE_SPEAKER_ID,
        speaker_id_column=SPEAKER_ID_COLUMN,
        max_speaker_ref_seconds=MAX_SPEAKER_REF_SECONDS,
    )
