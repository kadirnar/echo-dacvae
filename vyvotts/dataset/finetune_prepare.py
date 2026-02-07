import os
import argparse
import warnings
import torch
import torch.distributed as dist
import numpy as np
import tiktoken
from datasets import load_dataset, Dataset, concatenate_datasets
from tqdm import tqdm
import torchaudio
from vyvotts.dacvae import DACVAE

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
    ):
        self.device = device

        # Load DACVAE
        print(f"Loading DACVAE: {dacvae_model}")
        self.dacvae = DACVAE.load(dacvae_model)
        self.dacvae = self.dacvae.to(device)
        self.dacvae.eval()

        self.sample_rate = self.dacvae.sample_rate  # 48000

        # Setup tiktoken tokenizer
        print("Setting up tiktoken tokenizer...")
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

        # Special tokens (must match training config)
        self.tokeniser_length = 100277
        self.start_of_human = 100282
        self.end_of_human = 100283
        self.start_of_ai = 100284
        self.start_of_speech = 100280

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
        # Tokenize with tiktoken
        text_tokens = self.tokenizer.encode(text)

        # Add special tokens: <human>text</human><ai><speech>
        conditioning_ids = (
            [self.start_of_human]
            + text_tokens
            + [self.end_of_human]
            + [self.start_of_ai]
            + [self.start_of_speech]
        )

        return conditioning_ids

    def process_example(self, example: dict) -> dict:
        """Process a single example."""
        try:
            # Get audio
            audio_data = example.get("audio", {})
            if isinstance(audio_data, dict):
                audio = np.array(audio_data.get("array", []))
                sr = audio_data.get("sampling_rate", self.sample_rate)
            else:
                return None

            if len(audio) == 0:
                return None

            # Get text
            text = example.get("text", "") or example.get("transcript", "") or example.get("sentence", "")
            if not text:
                return None

            # Extract latents
            latents = self.extract_latents(audio, sr)

            # Tokenize text
            conditioning_ids = self.tokenize_text(text)

            return {
                "latents": latents,
                "conditioning_ids": conditioning_ids,
                "text": text,
            }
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
    args = parser.parse_args()

    # Setup distributed
    local_rank, world_size, is_distributed = setup_distributed()
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"

    is_main = local_rank == 0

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
    preparer = DataPreparer(dacvae_model=args.dacvae_model, device=device)

    # Split dataset for distributed processing
    if is_distributed:
        indices = list(range(local_rank, len(ds), world_size))
        ds_shard = ds.select(indices)
        if is_main:
            print(f"Processing {len(ds_shard)} samples on each GPU")
    else:
        ds_shard = ds

    # Process examples
    processed_examples = []
    skipped_count = 0

    # Use index-based iteration to handle corrupted audio files
    iterator = tqdm(range(len(ds_shard)), desc=f"GPU {local_rank}", disable=not is_main)
    for i in iterator:
        try:
            example = ds_shard[i]
            result = preparer.process_example(example)
            if result is not None:
                processed_examples.append(result)
            else:
                skipped_count += 1
        except Exception as e:
            # Skip corrupted/unreadable audio files
            skipped_count += 1
            if skipped_count <= 10:  # Only print first 10 errors
                print(f"\n[GPU {local_rank}] Skipping sample {i}: {type(e).__name__}: {str(e)[:100]}")
            elif skipped_count == 11:
                print(f"\n[GPU {local_rank}] Suppressing further error messages...")
            continue

    if is_main:
        print(f"\nSkipped {skipped_count} corrupted/invalid samples")

    print(f"\n[GPU {local_rank}] Processed {len(processed_examples)} examples, skipped {skipped_count}")

    # Gather results from all GPUs
    if is_distributed:
        # Save shard to temp file
        shard_path = f"{args.output_dir}_shard_{local_rank}"
        shard_ds = Dataset.from_list(processed_examples)
        shard_ds.save_to_disk(shard_path)

        dist.barrier()

        # Main process combines all shards
        if is_main:
            print("\nCombining shards from all GPUs...")
            all_datasets = []
            for rank in range(world_size):
                shard_path = f"{args.output_dir}_shard_{rank}"
                shard_ds = Dataset.load_from_disk(shard_path)
                all_datasets.append(shard_ds)
                print(f"  Loaded shard {rank}: {len(shard_ds)} samples")

            # Concatenate
            final_ds = concatenate_datasets(all_datasets)
            print(f"\nTotal samples: {len(final_ds)}")

            # Save final dataset
            print(f"Saving to {args.output_dir}...")
            final_ds.save_to_disk(args.output_dir)

            # Cleanup temp files
            import shutil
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
        print(f"\nNext step: Run fine-tuning with:")
        print(f"  python -m vyvotts.finetune")


if __name__ == "__main__":
    main()
