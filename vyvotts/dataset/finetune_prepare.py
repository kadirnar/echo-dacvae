import os
import shutil
import warnings

import numpy as np
import tiktoken
import torch
import torch.distributed as dist
import torchaudio
from datasets import Dataset, concatenate_datasets, load_dataset, load_from_disk
from tqdm import tqdm

from vyvotts.dacvae import load_dacvae
from vyvotts.dataset.speaker_references import (
    build_speaker_index,
    collect_reference_audio_with_language,
    select_reference_indices,
)
from vyvotts.distributed import (
    cleanup_distributed as cleanup_process_group,
)
from vyvotts.distributed import initialize_distributed, shard_indices
from vyvotts.languages import DEFAULT_LANGUAGE, normalize_language
from vyvotts.tokenization import encode_tts_text

# Suppress audio decoding warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", category=FutureWarning)


def setup_distributed():
    """Select this torchrun process's GPU before loading DACVAE."""
    process = initialize_distributed()
    return process.local_rank, process.world_size, process.is_distributed


def cleanup_distributed():
    """Release the data workers' process group after shard merging."""
    cleanup_process_group(barrier=False)


class DataPreparer:
    """Prepares dataset for EchoDiT fine-tuning."""

    def __init__(
        self,
        dacvae_model: str = "facebook/dacvae-watermarked",
        device: str = "cuda",
        dacvae_backend: str = "bundled",
        max_reference_seconds: float = 30.0,
        language: str = DEFAULT_LANGUAGE,
    ):
        self.device = device
        if max_reference_seconds <= 0:
            raise ValueError("max_reference_seconds must be positive")

        self.dacvae = load_dacvae(
            dacvae_model,
            backend=dacvae_backend,
            device=device,
        )

        self.sample_rate = self.dacvae.sample_rate  # 48000
        self.max_reference_samples = int(max_reference_seconds * self.sample_rate)
        self.language = normalize_language(language)

        # Setup tiktoken tokenizer
        print("Setting up tiktoken tokenizer...")
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    @torch.no_grad()
    def extract_latents(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract DACVAE latents from audio."""
        # Convert to tensor
        waveform = torch.from_numpy(audio).float()

        # Ensure mono
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.dim() == 2 and waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample if needed
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)

        # Add batch dimension and move to device
        waveform = waveform.unsqueeze(0).to(self.device)  # [1, 1, T]

        # Encode with DACVAE
        latents = self.dacvae.encode(waveform)  # [1, D, T_latent]

        return latents.squeeze(0).cpu().numpy()  # [D, T_latent]

    def tokenize_text(self, text: str, language: str | None = None) -> list:
        """Tokenize text and add special tokens for TTS."""
        return encode_tts_text(text, self.tokenizer, language=language or self.language)

    @torch.no_grad()
    def extract_speaker_latents(
        self,
        references: list[tuple[np.ndarray, int]],
    ) -> np.ndarray | None:
        """Encode bounded same-speaker utterances as the voice reference."""
        waveforms = []
        remaining = self.max_reference_samples
        for audio, sample_rate in references:
            waveform = torch.as_tensor(np.asarray(audio)).float()
            if waveform.ndim == 1:
                waveform = waveform.unsqueeze(0)
            elif waveform.ndim == 2 and waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            if waveform.ndim != 2 or waveform.shape[-1] == 0 or sample_rate <= 0:
                continue
            if sample_rate != self.sample_rate:
                waveform = torchaudio.functional.resample(
                    waveform,
                    sample_rate,
                    self.sample_rate,
                )
            waveform = waveform[..., :remaining]
            if waveform.shape[-1]:
                waveforms.append(waveform)
                remaining -= waveform.shape[-1]
            if remaining <= 0:
                break
        if not waveforms:
            return None
        waveform = torch.cat(waveforms, dim=-1).unsqueeze(0).to(self.device)
        return self.dacvae.encode(waveform).squeeze(0).cpu().numpy()

    def process_example(
        self,
        example: dict,
        speaker_references: list[tuple[np.ndarray, int]] | None = None,
        audio_column: str = "audio",
        language: str | None = None,
        speaker_language: str | None = None,
    ) -> dict:
        """Process a single example."""
        target_language = normalize_language(language or self.language)
        reference_language = normalize_language(speaker_language or target_language)
        try:
            # Get audio
            audio_data = example.get(audio_column, {})
            if isinstance(audio_data, dict):
                audio = np.array(audio_data.get("array", []))
                sr = audio_data.get("sampling_rate", self.sample_rate)
            else:
                return None

            if len(audio) == 0:
                return None

            # Get text
            text = (
                example.get("text", "")
                or example.get("transcript", "")
                or example.get("sentence", "")
            )
            if not text:
                return None

            # Extract latents
            latents = self.extract_latents(audio, sr)

            # Tokenize text
            conditioning_ids = self.tokenize_text(text, target_language)

            result = {
                "latents": latents,
                "conditioning_ids": conditioning_ids,
                "text": text,
                "language": target_language,
            }
            if speaker_references is not None:
                speaker_latents = self.extract_speaker_latents(speaker_references)
                if speaker_latents is None:
                    return None
                result["speaker_latents"] = speaker_latents
                result["speaker_language"] = reference_language
            return result
        except Exception as e:
            print(f"Error processing example: {e}")
            return None


def prepare_finetune_dataset(
    dataset_name: str,
    output_dir: str = "finetune_data",
    *,
    split: str = "train",
    max_samples: int | None = None,
    dacvae_model: str = "facebook/dacvae-watermarked",
    dacvae_backend: str = "bundled",
    speaker_id_column: str | None = None,
    audio_column: str = "audio",
    max_reference_seconds: float = 30.0,
    max_reference_utterances: int = 3,
    reference_seed: int = 1234,
    language: str = DEFAULT_LANGUAGE,
    language_column: str | None = None,
    session_id_column: str | None = None,
    require_cross_session_references: bool = False,
) -> None:
    """Prepare a Hugging Face dataset for EchoDiT fine-tuning.

    Distributed execution is enabled automatically when ``LOCAL_RANK`` is set.
    Speaker-conditioned rows use a different utterance from the same speaker.
    """

    # Setup distributed
    local_rank, world_size, is_distributed = setup_distributed()
    rank = dist.get_rank() if is_distributed else 0
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"

    is_main = rank == 0

    if is_main:
        print("=" * 80)
        print("EchoDiT Fine-tuning Data Preparation")
        print("=" * 80)
        print(f"Dataset: {dataset_name}")
        print(f"Output: {output_dir}")
        print(f"Device: {device}")
        print(f"World size: {world_size}")
        print("=" * 80)

    # Load dataset
    if is_main:
        print(f"\nLoading dataset: {dataset_name}")

    ds = load_dataset(dataset_name, split=split)

    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    if is_main:
        print(f"Dataset size: {len(ds)} samples")

    # Initialize preparer
    preparer = DataPreparer(
        dacvae_model=dacvae_model,
        dacvae_backend=dacvae_backend,
        device=device,
        max_reference_seconds=max_reference_seconds,
        language=language,
    )

    speaker_index = (
        build_speaker_index(ds, speaker_id_column) if speaker_id_column is not None else None
    )
    if require_cross_session_references and speaker_index is None:
        raise ValueError("Cross-session references require speaker_id_column.")
    if require_cross_session_references and session_id_column is None:
        raise ValueError("Cross-session references require session_id_column.")
    session_ids = None
    if session_id_column is not None:
        if session_id_column not in ds.column_names:
            raise ValueError(f"Session ID column not found: {session_id_column!r}")
        session_ids = ds[session_id_column]
        if require_cross_session_references and any(value in (None, "") for value in session_ids):
            raise ValueError("Cross-session references require a session ID in every row.")

    # Split dataset for distributed processing
    if is_distributed:
        indices = list(shard_indices(len(ds), rank=rank, world_size=world_size))
        ds_shard = ds.select(indices)
        shard_to_original = {local: original for local, original in enumerate(indices)}
        if is_main:
            print(f"Processing {len(ds_shard)} samples on each GPU")
    else:
        ds_shard = ds
        shard_to_original = {index: index for index in range(len(ds))}

    # Process examples
    processed_examples = []
    skipped_count = 0

    # Use index-based iteration to handle corrupted audio files
    iterator = tqdm(range(len(ds_shard)), desc=f"Rank {rank}", disable=not is_main)
    for i in iterator:
        try:
            example = ds_shard[i]
            original_index = shard_to_original[i]
            speaker_references = None
            target_language = normalize_language(
                example.get(language_column, language) if language_column else language
            )
            speaker_language = None
            if speaker_index is not None:
                reference_indices = select_reference_indices(
                    speaker_index,
                    speaker_id=example.get(speaker_id_column),
                    target_index=original_index,
                    maximum_utterances=max_reference_utterances,
                    seed=reference_seed,
                    session_ids=session_ids,
                    target_session_id=(
                        example.get(session_id_column) if session_id_column else None
                    ),
                    require_different_session=require_cross_session_references,
                )
                speaker_references, speaker_language = collect_reference_audio_with_language(
                    ds,
                    reference_indices,
                    audio_column=audio_column,
                    language_column=language_column,
                    fallback_language=target_language,
                )
                if not speaker_references:
                    skipped_count += 1
                    continue
            result = preparer.process_example(
                example,
                speaker_references,
                audio_column=audio_column,
                language=target_language,
                speaker_language=speaker_language,
            )
            if result is not None:
                processed_examples.append(result)
            else:
                skipped_count += 1
        except Exception as e:
            # Skip corrupted/unreadable audio files
            skipped_count += 1
            if skipped_count <= 10:  # Only print first 10 errors
                print(f"\n[Rank {rank}] Skipping sample {i}: {type(e).__name__}: {str(e)[:100]}")
            elif skipped_count == 11:
                print(f"\n[GPU {local_rank}] Suppressing further error messages...")
            continue

    if is_main:
        print(f"\nSkipped {skipped_count} corrupted/invalid samples")

    print(f"\n[Rank {rank}] Processed {len(processed_examples)} examples, skipped {skipped_count}")

    # Gather results from all GPUs
    if is_distributed:
        # Save shard to temp file
        shard_path = f"{output_dir}_shard_{rank}"
        shard_ds = Dataset.from_list(processed_examples)
        shard_ds.save_to_disk(shard_path)

        dist.barrier()

        # Main process combines all shards
        if is_main:
            print("\nCombining shards from all GPUs...")
            all_datasets = []
            for rank in range(world_size):
                shard_path = f"{output_dir}_shard_{rank}"
                shard_ds = load_from_disk(shard_path)
                all_datasets.append(shard_ds)
                print(f"  Loaded shard {rank}: {len(shard_ds)} samples")

            # Concatenate
            final_ds = concatenate_datasets(all_datasets)
            print(f"\nTotal samples: {len(final_ds)}")

            # Save final dataset
            print(f"Saving to {output_dir}...")
            final_ds.save_to_disk(output_dir)

            # Cleanup temp files
            for rank in range(world_size):
                shard_path = f"{output_dir}_shard_{rank}"
                if os.path.exists(shard_path):
                    shutil.rmtree(shard_path)

            print(f"\nDataset saved to: {output_dir}")
    else:
        # Single GPU - save directly
        final_ds = Dataset.from_list(processed_examples)
        print(f"\nTotal samples: {len(final_ds)}")
        print(f"Saving to {output_dir}...")
        final_ds.save_to_disk(output_dir)
        print(f"Dataset saved to: {output_dir}")

    # Cleanup
    cleanup_distributed()

    if is_main:
        print("\n" + "=" * 80)
        print("Data preparation complete!")
        print("=" * 80)
        print("\nThe dataset is ready for EchoDiTFineTuner.")
