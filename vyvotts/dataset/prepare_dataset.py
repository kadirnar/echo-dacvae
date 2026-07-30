import argparse
import csv
import os
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import torchaudio
from datasets import Audio, Dataset, load_dataset
from tqdm import tqdm

from vyvotts.dacvae import DACVAE_BACKENDS, load_dacvae
from vyvotts.tokenization import encode_tts_text


class DatasetPreparer:
    """
    Prepares TTS dataset for EchoDiT training.

    Converts audio to DACVAE latents and text to token IDs.
    """

    def __init__(
        self,
        dacvae_model: str = "facebook/dacvae-watermarked",
        dacvae_backend: str = "bundled",
        device: str = "cuda",
        target_sample_rate: int | None = None,
        max_duration: float = 30.0,  # Max audio duration in seconds
        min_duration: float = 0.5,  # Min audio duration in seconds
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.max_duration = max_duration
        self.min_duration = min_duration

        self.dacvae = load_dacvae(
            dacvae_model,
            backend=dacvae_backend,
            device=self.device,
        )
        self.target_sample_rate = target_sample_rate or self.dacvae.sample_rate

        # Load tokenizer
        print("Loading tokenizer: tiktoken cl100k_base")
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

        print(f"Ready on {self.device}")

    @torch.no_grad()
    def encode_audio(self, audio_path: str) -> np.ndarray | None:
        """
        Encode audio file to DACVAE latents.

        Args:
            audio_path: Path to audio file

        Returns:
            Latent array [128, T] or None if failed
        """
        try:
            # Load audio
            waveform, sample_rate = torchaudio.load(audio_path)

            # Convert to mono if stereo
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)

            # Resample if needed
            if sample_rate != self.target_sample_rate:
                resampler = torchaudio.transforms.Resample(
                    orig_freq=sample_rate, new_freq=self.target_sample_rate
                )
                waveform = resampler(waveform)

            # Check duration
            duration = waveform.shape[1] / self.target_sample_rate
            if duration < self.min_duration:
                print(f"Skipping {audio_path}: too short ({duration:.2f}s)")
                return None
            if duration > self.max_duration:
                # Truncate
                max_samples = int(self.max_duration * self.target_sample_rate)
                waveform = waveform[:, :max_samples]

            # Encode with DACVAE
            waveform = waveform.unsqueeze(0).to(self.device)  # [1, 1, samples]
            latents = self.dacvae.encode(waveform)  # [1, 128, T]

            return latents.squeeze(0).cpu().numpy()  # [128, T]

        except Exception as e:
            print(f"Error encoding {audio_path}: {e}")
            return None

    @torch.no_grad()
    def encode_audio_array(
        self,
        audio_array: np.ndarray,
        sample_rate: int,
    ) -> np.ndarray | None:
        """
        Encode audio array to DACVAE latents.

        Args:
            audio_array: Audio samples as numpy array
            sample_rate: Sample rate of audio

        Returns:
            Latent array [128, T] or None if failed
        """
        try:
            # Convert to tensor
            if audio_array.ndim == 1:
                waveform = torch.from_numpy(audio_array).float().unsqueeze(0)
            else:
                waveform = torch.from_numpy(audio_array).float()
                if waveform.shape[0] > 1:
                    waveform = waveform.mean(dim=0, keepdim=True)

            # Resample if needed
            if sample_rate != self.target_sample_rate:
                resampler = torchaudio.transforms.Resample(
                    orig_freq=sample_rate, new_freq=self.target_sample_rate
                )
                waveform = resampler(waveform)

            # Check duration
            duration = waveform.shape[1] / self.target_sample_rate
            if duration < self.min_duration or duration > self.max_duration:
                return None

            # Encode
            waveform = waveform.unsqueeze(0).to(self.device)
            latents = self.dacvae.encode(waveform)

            return latents.squeeze(0).cpu().numpy()

        except Exception as e:
            print(f"Error encoding audio array: {e}")
            return None

    def tokenize_text(self, text: str) -> list[int]:
        """
        Tokenize text with special tokens for TTS.

        Args:
            text: Input text

        Returns:
            List of token IDs
        """
        return encode_tts_text(text.strip(), self.tokenizer)

    def process_sample(
        self,
        audio_path: str | None = None,
        audio_array: np.ndarray | None = None,
        sample_rate: int | None = None,
        text: str = "",
    ) -> dict[str, Any] | None:
        """
        Process a single sample.

        Args:
            audio_path: Path to audio file (use this OR audio_array)
            audio_array: Audio samples as numpy array
            sample_rate: Sample rate (required if using audio_array)
            text: Transcript text

        Returns:
            Dictionary with 'latents' and 'conditioning_ids' or None
        """
        # Encode audio
        if audio_path is not None:
            latents = self.encode_audio(audio_path)
        elif audio_array is not None and sample_rate is not None:
            latents = self.encode_audio_array(audio_array, sample_rate)
        else:
            return None

        if latents is None:
            return None

        # Tokenize text
        conditioning_ids = self.tokenize_text(text)

        return {
            "latents": latents,
            "conditioning_ids": conditioning_ids,
        }


def prepare_from_hf_dataset(
    dataset_name: str,
    output_dir: str,
    audio_column: str = "audio",
    text_column: str = "text",
    split: str = "train",
    max_samples: int | None = None,
    device: str = "cuda",
    dacvae_model: str = "facebook/dacvae-watermarked",
    dacvae_backend: str = "bundled",
):
    """
    Prepare dataset from HuggingFace.

    Args:
        dataset_name: HuggingFace dataset name
        output_dir: Output directory
        audio_column: Name of audio column
        text_column: Name of text column
        split: Dataset split
        max_samples: Maximum samples to process
        device: Device to use
    """
    print(f"\nLoading dataset: {dataset_name}")
    ds = load_dataset(dataset_name, split=split)

    preparer = DatasetPreparer(
        dacvae_model=dacvae_model,
        dacvae_backend=dacvae_backend,
        device=device,
    )

    # Cast audio column
    if audio_column in ds.column_names:
        ds = ds.cast_column(
            audio_column,
            Audio(sampling_rate=preparer.target_sample_rate),
        )

    processed_samples = []
    total = min(len(ds), max_samples) if max_samples else len(ds)

    print(f"\nProcessing {total} samples...")
    for i, sample in enumerate(tqdm(ds, total=total)):
        if max_samples and i >= max_samples:
            break

        audio_data = sample[audio_column]
        text = sample[text_column]

        result = preparer.process_sample(
            audio_array=audio_data["array"],
            sample_rate=audio_data["sampling_rate"],
            text=text,
        )

        if result is not None:
            processed_samples.append(result)

    print(f"\nProcessed {len(processed_samples)} / {total} samples successfully")

    # Save dataset
    save_dataset(processed_samples, output_dir)


def prepare_from_local_folder(
    input_dir: str,
    output_dir: str,
    transcript_file: str = "transcripts.txt",
    audio_extensions: list[str] | None = None,
    device: str = "cuda",
    dacvae_model: str = "facebook/dacvae-watermarked",
    dacvae_backend: str = "bundled",
):
    """
    Prepare dataset from local folder.

    Expected structure:
        input_dir/
            audio1.wav
            audio2.wav
            transcripts.txt  (format: "audio1.wav|transcript text")

    Args:
        input_dir: Input directory with audio files
        output_dir: Output directory
        transcript_file: Name of transcript file
        audio_extensions: Supported audio extensions
        device: Device to use
    """
    input_path = Path(input_dir)
    transcript_path = input_path / transcript_file
    audio_extensions = audio_extensions or [".wav", ".mp3", ".flac", ".ogg"]

    # Load transcripts
    transcripts = {}
    if transcript_path.exists():
        with open(transcript_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if "|" in line:
                    filename, text = line.split("|", 1)
                    transcripts[filename.strip()] = text.strip()
    else:
        print(f"Warning: {transcript_file} not found, looking for .txt files")
        # Try to find individual .txt files
        for audio_file in input_path.iterdir():
            if audio_file.suffix.lower() in audio_extensions:
                txt_file = audio_file.with_suffix(".txt")
                if txt_file.exists():
                    with open(txt_file, encoding="utf-8") as f:
                        transcripts[audio_file.name] = f.read().strip()

    if not transcripts:
        raise ValueError("No transcripts found!")

    print(f"Found {len(transcripts)} transcripts")

    preparer = DatasetPreparer(
        dacvae_model=dacvae_model,
        dacvae_backend=dacvae_backend,
        device=device,
    )

    processed_samples = []
    for filename, text in tqdm(transcripts.items()):
        audio_path = input_path / filename

        if not audio_path.exists():
            # Try different extensions
            found = False
            for ext in audio_extensions:
                alt_path = audio_path.with_suffix(ext)
                if alt_path.exists():
                    audio_path = alt_path
                    found = True
                    break
            if not found:
                print(f"Audio not found: {filename}")
                continue

        result = preparer.process_sample(audio_path=str(audio_path), text=text)
        if result is not None:
            processed_samples.append(result)

    print(f"\nProcessed {len(processed_samples)} samples successfully")
    save_dataset(processed_samples, output_dir)


def prepare_from_csv(
    input_file: str,
    output_dir: str,
    audio_column: str = "audio_path",
    text_column: str = "text",
    base_dir: str | None = None,
    device: str = "cuda",
    dacvae_model: str = "facebook/dacvae-watermarked",
    dacvae_backend: str = "bundled",
):
    """
    Prepare dataset from CSV file.

    CSV format:
        audio_path,text
        /path/to/audio1.wav,"transcript text"

    Args:
        input_file: Path to CSV file
        output_dir: Output directory
        audio_column: Name of audio path column
        text_column: Name of text column
        base_dir: Base directory for relative paths
        device: Device to use
    """
    samples = []
    with open(input_file, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append(
                {
                    "audio_path": row[audio_column],
                    "text": row[text_column],
                }
            )

    print(f"Found {len(samples)} samples in CSV")

    preparer = DatasetPreparer(
        dacvae_model=dacvae_model,
        dacvae_backend=dacvae_backend,
        device=device,
    )

    processed_samples = []
    for sample in tqdm(samples):
        audio_path = sample["audio_path"]
        if base_dir and not os.path.isabs(audio_path):
            audio_path = os.path.join(base_dir, audio_path)

        result = preparer.process_sample(
            audio_path=audio_path,
            text=sample["text"],
        )
        if result is not None:
            processed_samples.append(result)

    print(f"\nProcessed {len(processed_samples)} samples successfully")
    save_dataset(processed_samples, output_dir)


def save_dataset(samples: list[dict[str, Any]], output_dir: str):
    """Save processed samples as HuggingFace dataset."""
    os.makedirs(output_dir, exist_ok=True)

    # Convert to dataset format
    dataset_dict = {
        "latents": [s["latents"] for s in samples],
        "conditioning_ids": [s["conditioning_ids"] for s in samples],
    }

    ds = Dataset.from_dict(dataset_dict)
    ds.save_to_disk(output_dir)

    print(f"\nDataset saved to: {output_dir}")
    print(f"Total samples: {len(ds)}")


def main():
    parser = argparse.ArgumentParser(description="Prepare TTS dataset for EchoDiT")
    parser.add_argument(
        "--source",
        type=str,
        choices=["hf", "local", "csv"],
        required=True,
        help="Data source type",
    )
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument(
        "--dacvae-model",
        default="facebook/dacvae-watermarked",
        help="DACVAE checkpoint path or Hugging Face repository ID",
    )
    parser.add_argument(
        "--dacvae-backend",
        choices=DACVAE_BACKENDS,
        default="bundled",
        help="DACVAE implementation to use (default: bundled)",
    )

    # HuggingFace options
    parser.add_argument("--dataset", type=str, help="HuggingFace dataset name")
    parser.add_argument("--split", type=str, default="train", help="Dataset split")
    parser.add_argument("--audio_column", type=str, default="audio", help="Audio column name")
    parser.add_argument("--text_column", type=str, default="text", help="Text column name")
    parser.add_argument("--max_samples", type=int, help="Max samples to process")

    # Local folder options
    parser.add_argument("--input_dir", type=str, help="Input directory")
    parser.add_argument("--transcript_file", type=str, default="transcripts.txt")

    # CSV options
    parser.add_argument("--input_file", type=str, help="Input CSV file")
    parser.add_argument("--base_dir", type=str, help="Base dir for relative paths")

    args = parser.parse_args()

    if args.source == "hf":
        if not args.dataset:
            raise ValueError("--dataset required for HuggingFace source")
        prepare_from_hf_dataset(
            dataset_name=args.dataset,
            output_dir=args.output,
            audio_column=args.audio_column,
            text_column=args.text_column,
            split=args.split,
            max_samples=args.max_samples,
            device=args.device,
            dacvae_model=args.dacvae_model,
            dacvae_backend=args.dacvae_backend,
        )
    elif args.source == "local":
        if not args.input_dir:
            raise ValueError("--input_dir required for local source")
        prepare_from_local_folder(
            input_dir=args.input_dir,
            output_dir=args.output,
            transcript_file=args.transcript_file,
            device=args.device,
            dacvae_model=args.dacvae_model,
            dacvae_backend=args.dacvae_backend,
        )
    elif args.source == "csv":
        if not args.input_file:
            raise ValueError("--input_file required for CSV source")
        prepare_from_csv(
            input_file=args.input_file,
            output_dir=args.output,
            audio_column=args.audio_column,
            text_column=args.text_column,
            base_dir=args.base_dir,
            device=args.device,
            dacvae_model=args.dacvae_model,
            dacvae_backend=args.dacvae_backend,
        )


if __name__ == "__main__":
    main()
