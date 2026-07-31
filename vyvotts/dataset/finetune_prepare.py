import argparse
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

from vyvotts.dacvae import DACVAE_BACKENDS, load_dacvae
from vyvotts.dataset.speaker_references import (
    build_speaker_index,
    collect_reference_audio,
    select_reference_indices,
)
from vyvotts.tokenization import encode_tts_text

# Suppress audio decoding warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", category=FutureWarning)


def setup_distributed():
    """Setup distributed training if available."""
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ.get("WORLD_SIZE", 1))

        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")

        return local_rank, world_size, True
    return 0, 1, False


def cleanup_distributed():
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


class DataPreparer:
    """Prepares dataset for EchoDiT fine-tuning."""

    def __init__(
        self,
        dacvae_model: str = "facebook/dacvae-watermarked",
        device: str = "cuda",
        dacvae_backend: str = "bundled",
        max_reference_seconds: float = 30.0,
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

    def tokenize_text(self, text: str) -> list:
        """Tokenize text and add special tokens for TTS."""
        return encode_tts_text(text, self.tokenizer)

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
    ) -> dict:
        """Process a single example."""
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
            conditioning_ids = self.tokenize_text(text)

            result = {
                "latents": latents,
                "conditioning_ids": conditioning_ids,
                "text": text,
            }
            if speaker_references is not None:
                speaker_latents = self.extract_speaker_latents(speaker_references)
                if speaker_latents is None:
                    return None
                result["speaker_latents"] = speaker_latents
            return result
        except Exception as e:
            print(f"Error processing example: {e}")
            return None


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset for EchoDiT fine-tuning")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="HuggingFace dataset name (e.g., 'Vyvo/ElevenLabs-EN-iP95p4xoKVk53GoZ742B')",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="finetune_data",
        help="Output directory for prepared dataset",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to use",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to process (for testing)",
    )
    parser.add_argument(
        "--dacvae_model",
        type=str,
        default="facebook/dacvae-watermarked",
        help="DACVAE model to use",
    )
    parser.add_argument(
        "--dacvae_backend",
        choices=DACVAE_BACKENDS,
        default="bundled",
        help="DACVAE implementation to use (default: bundled)",
    )
    parser.add_argument(
        "--speaker-id-column",
        help=(
            "Speaker-ID column. A different same-speaker utterance is encoded "
            "as speaker_latents for every retained row."
        ),
    )
    parser.add_argument("--audio-column", default="audio")
    parser.add_argument("--max-reference-seconds", type=float, default=30.0)
    parser.add_argument("--max-reference-utterances", type=int, default=3)
    parser.add_argument("--reference-seed", type=int, default=1234)
    args = parser.parse_args()

    # Setup distributed
    local_rank, world_size, is_distributed = setup_distributed()
    rank = dist.get_rank() if is_distributed else 0
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"

    is_main = rank == 0

    if is_main:
        print("=" * 80)
        print("EchoDiT Fine-tuning Data Preparation")
        print("=" * 80)
        print(f"Dataset: {args.dataset}")
        print(f"Output: {args.output_dir}")
        print(f"Device: {device}")
        print(f"World size: {world_size}")
        print("=" * 80)

    # Load dataset
    if is_main:
        print(f"\nLoading dataset: {args.dataset}")

    ds = load_dataset(args.dataset, split=args.split)

    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    if is_main:
        print(f"Dataset size: {len(ds)} samples")

    # Initialize preparer
    preparer = DataPreparer(
        dacvae_model=args.dacvae_model,
        dacvae_backend=args.dacvae_backend,
        device=device,
        max_reference_seconds=args.max_reference_seconds,
    )

    speaker_index = (
        build_speaker_index(ds, args.speaker_id_column)
        if args.speaker_id_column is not None
        else None
    )

    # Split dataset for distributed processing
    if is_distributed:
        indices = list(range(rank, len(ds), world_size))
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
            if speaker_index is not None:
                reference_indices = select_reference_indices(
                    speaker_index,
                    speaker_id=example.get(args.speaker_id_column),
                    target_index=original_index,
                    maximum_utterances=args.max_reference_utterances,
                    seed=args.reference_seed,
                )
                speaker_references = collect_reference_audio(
                    ds,
                    reference_indices,
                    audio_column=args.audio_column,
                )
                if not speaker_references:
                    skipped_count += 1
                    continue
            result = preparer.process_example(
                example,
                speaker_references,
                audio_column=args.audio_column,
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
        shard_path = f"{args.output_dir}_shard_{rank}"
        shard_ds = Dataset.from_list(processed_examples)
        shard_ds.save_to_disk(shard_path)

        dist.barrier()

        # Main process combines all shards
        if is_main:
            print("\nCombining shards from all GPUs...")
            all_datasets = []
            for rank in range(world_size):
                shard_path = f"{args.output_dir}_shard_{rank}"
                shard_ds = load_from_disk(shard_path)
                all_datasets.append(shard_ds)
                print(f"  Loaded shard {rank}: {len(shard_ds)} samples")

            # Concatenate
            final_ds = concatenate_datasets(all_datasets)
            print(f"\nTotal samples: {len(final_ds)}")

            # Save final dataset
            print(f"Saving to {args.output_dir}...")
            final_ds.save_to_disk(args.output_dir)

            # Cleanup temp files
            for rank in range(world_size):
                shard_path = f"{args.output_dir}_shard_{rank}"
                if os.path.exists(shard_path):
                    shutil.rmtree(shard_path)

            print(f"\nDataset saved to: {args.output_dir}")
    else:
        # Single GPU - save directly
        final_ds = Dataset.from_list(processed_examples)
        print(f"\nTotal samples: {len(final_ds)}")
        print(f"Saving to {args.output_dir}...")
        final_ds.save_to_disk(args.output_dir)
        print(f"Dataset saved to: {args.output_dir}")

    # Cleanup
    cleanup_distributed()

    if is_main:
        print("\n" + "=" * 80)
        print("Data preparation complete!")
        print("=" * 80)
        print("\nNext step: Run fine-tuning with:")
        print("  python -m vyvotts.finetune")


if __name__ == "__main__":
    main()
