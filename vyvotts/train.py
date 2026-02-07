import torch
import torch.nn as nn
from datasets import load_dataset, load_from_disk
from transformers import Trainer, TrainingArguments
import numpy as np
from torch.distributed.fsdp.fully_sharded_data_parallel import FullStateDictConfig
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP, FullStateDictConfig, StateDictType)
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
import yaml
import wandb
from huggingface_hub import HfApi, snapshot_download
import math
import os

# EchoDiT flow matching imports
from vyvotts.models.flow_matching import create_flow_matching_echodit
from vyvotts.losses.flow_matching_loss import FlowMatchingLoss
from vyvotts.dataset.data_collator import FlowMatchingDataCollator
from vyvotts.dacvae import DACVAE
from vyvotts.solvers.ode_solver import ODESolver

# Configuration
config_file = os.path.join(
    os.path.dirname(__file__),
    "configs/echodit_config.yaml"
)

with open(config_file, "r") as file:
    config = yaml.safe_load(file)


def freeze_layers(model: nn.Module, config: dict) -> dict:
    """
    Freeze model layers based on config.

    Args:
        model: The model to freeze layers in
        config: Configuration dict with freezing options:
            - freeze_text_encoder: Whether to freeze text encoder (default: False)
            - freeze_speaker_encoder: Whether to freeze speaker encoder (default: True)
            - freeze_first_n_layers: Number of first DiT layers to freeze (default: 0)

    Returns:
        Dict with frozen/trainable parameter counts.
    """
    freeze_text = config.get("freeze_text_encoder", False)
    freeze_speaker = config.get("freeze_speaker_encoder", True)
    freeze_first_n = config.get("freeze_first_n_layers", 0)

    frozen_params = 0
    trainable_params = 0

    for name, param in model.named_parameters():
        should_freeze = False

        # Freeze text encoder
        if freeze_text and "text_encoder" in name:
            should_freeze = True

        # Freeze speaker encoder
        if freeze_speaker and "speaker_encoder" in name:
            should_freeze = True

        # Freeze first N DiT layers
        if freeze_first_n > 0 and "layers." in name:
            # Extract layer index from name like "layers.0.attn..."
            try:
                layer_idx = int(name.split("layers.")[1].split(".")[0])
                if layer_idx < freeze_first_n:
                    should_freeze = True
            except (IndexError, ValueError):
                pass

        if should_freeze:
            param.requires_grad = False
            frozen_params += param.numel()
        else:
            param.requires_grad = True
            trainable_params += param.numel()

    return {
        "frozen_params": frozen_params,
        "trainable_params": trainable_params,
        "frozen_ratio": frozen_params / (frozen_params + trainable_params) if (frozen_params + trainable_params) > 0 else 0,
    }


# Extract configuration
tts_dataset_name = config["TTS_dataset"]

run_name = config["run_name"]
project_name = config["project_name"]
save_folder = config["save_folder"]

epochs = config["epochs"]
batch_size = config["batch_size"]
save_steps = config["save_steps"]
pad_token = config["pad_token"]
number_processes = config["number_processes"]
learning_rate = config["learning_rate"]


class EchoDiTTrainer(Trainer):
    """
    Trainer for EchoDiT flow matching TTS.

    Handles:
    - TTS training with flow matching loss
    - FSDP distributed training
    - Gradient checkpointing for memory efficiency
    """

    def __init__(
        self,
        dacvae=None,       # For validation (optional)
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.flow_model = self.model  # Get model from parent Trainer
        self.dacvae = dacvae

        # Flow matching loss with stratified logit-normal timestep distribution
        self.flow_loss_fn = FlowMatchingLoss(
            sigma_min=config.get("flow_sigma_min", 1e-4),
            velocity_weighted=config.get("flow_velocity_weighted", False),
            timestep_distribution=config.get("timestep_distribution", "stratified_logit_normal"),
            logit_normal_loc=config.get("logit_normal_loc", 0.0),
            logit_normal_scale=config.get("logit_normal_scale", 1.0),
            num_strata=config.get("num_strata", 10),
        )

        # HuggingFace API for model saving
        self.repo_id = save_folder
        self.api = HfApi()

    def get_train_dataloader(self):
        """Create dataloader for TTS training."""
        import torch.distributed as dist

        # Check if running in distributed mode
        if dist.is_available() and dist.is_initialized():
            sampler = DistributedSampler(
                self.train_dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=True,
            )
        else:
            sampler = None  # Use default sampler for single process

        return DataLoader(
            self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            sampler=sampler,
            shuffle=(sampler is None),  # Shuffle only if not using DistributedSampler
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute flow matching loss for TTS.

        Args:
            model: The model (unused, we use self.flow_model)
            inputs: Batch inputs
            return_outputs: Whether to return outputs
            num_items_in_batch: Number of items in batch (for loss scaling)
        """
        # Flow matching loss
        latents = inputs["latents"]
        conditioning_ids = inputs["conditioning_ids"]
        conditioning_mask = inputs.get("conditioning_mask", None)
        latent_mask = inputs.get("latent_mask", None)
        speaker_latent = inputs.get("speaker_latents", None)

        loss = self.flow_loss_fn(
            self.flow_model,
            latents,
            conditioning_ids,
            conditioning_mask,
            latent_mask,
            speaker_latent,
        )

        # Log flow loss to wandb (only if wandb is initialized by Trainer)
        if self.state.global_step % self.args.logging_steps == 0:
            if wandb.run is not None:
                wandb.log({
                    "flow_loss": loss.item(),
                    "global_step": self.state.global_step,
                })

        return (loss, None) if return_outputs else loss

    def save_model(self, output_dir=None, _internal_call=False):
        """Save EchoDiT flow model."""
        if output_dir is None:
            output_dir = self.args.output_dir

        import torch.distributed as dist

        # Save flow model
        flow_model_dir = os.path.join(output_dir, "flow_model")
        os.makedirs(flow_model_dir, exist_ok=True)

        # For DDP, only save on rank 0
        if not dist.is_initialized() or dist.get_rank() == 0:
            # Get the underlying model (unwrap DDP if needed)
            model_to_save = self.flow_model.module if hasattr(self.flow_model, 'module') else self.flow_model
            cpu_state_dict = model_to_save.state_dict()
            torch.save(cpu_state_dict, os.path.join(flow_model_dir, "pytorch_model.bin"))
            print(f"Model saved to {flow_model_dir}")


def main():
    """Main training function."""

    print("=" * 80)
    print("EchoDiT Flow Matching TTS Training")
    print("=" * 80)

    # Note: wandb initialization is handled by Trainer with report_to="wandb"
    # Note: Distributed training is handled by Trainer when launched with torchrun

    import torch.distributed as dist

    # Get device and world size
    if dist.is_available() and dist.is_initialized():
        device = torch.device(f"cuda:{dist.get_rank()}")
        world_size = dist.get_world_size()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        world_size = 1

    print(f"Device: {device}")
    print(f"World size: {world_size}")

    # Initialize EchoDiT flow matching model for TTS
    print("Loading EchoDiT flow matching model...")
    use_speaker_conditioning = config.get("use_speaker_conditioning", True)
    flow_model = create_flow_matching_echodit(
        latent_size=config["dacvae_latent_dim"],
        model_size=config["model_size"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        intermediate_size=config["intermediate_size"],
        text_vocab_size=config["text_vocab_size"],
        text_model_size=config["text_model_size"],
        text_num_layers=config["text_num_layers"],
        text_num_heads=config["text_num_heads"],
        text_intermediate_size=config["text_intermediate_size"],
        speaker_patch_size=config.get("speaker_patch_size", 8),
        speaker_model_size=config.get("speaker_model_size", 512),
        speaker_num_layers=config.get("speaker_num_layers", 4),
        speaker_num_heads=config.get("speaker_num_heads", 8),
        speaker_intermediate_size=config.get("speaker_intermediate_size", 2048),
        timestep_embed_size=config.get("timestep_embed_size", 256),
        adaln_rank=config.get("adaln_rank", 128),
        norm_eps=config.get("norm_eps", 1e-6),
        cfg_dropout=config["cfg_dropout"],
        cfg_dropout_text=config.get("cfg_dropout_text", 0.1),
        cfg_dropout_speaker=config.get("cfg_dropout_speaker", 0.1),
        use_speaker_conditioning=use_speaker_conditioning,
    )
    print(f"Speaker conditioning: {'ENABLED' if use_speaker_conditioning else 'DISABLED'}")
    # Note: Do NOT move model to device manually - Trainer handles this

    # Print model info
    params_flow = flow_model.get_num_params()
    print(f"\nEchoDiT model parameters:")
    for k, v in params_flow.items():
        print(f"  {k}: {v/1e6:.2f}M")

    # Apply layer freezing based on config
    # By default: freeze_text_encoder=False (text encoder IS trained)
    #             freeze_speaker_encoder=True (speaker encoder is NOT trained)
    print("\nApplying layer freezing configuration...")
    freeze_info = freeze_layers(flow_model, config)
    print(f"  Text encoder training: {'DISABLED' if config.get('freeze_text_encoder', False) else 'ENABLED'}")
    print(f"  Speaker encoder training: {'DISABLED' if config.get('freeze_speaker_encoder', True) else 'ENABLED'}")
    print(f"  Frozen parameters: {freeze_info['frozen_params'] / 1e6:.2f}M")
    print(f"  Trainable parameters: {freeze_info['trainable_params'] / 1e6:.2f}M")
    print(f"  Frozen ratio: {freeze_info['frozen_ratio']:.1%}")

    # Load DACVAE for validation (optional, frozen)
    dacvae = None
    if config.get("do_validation", False):
        print("Loading DACVAE for validation...")
        dacvae = DACVAE.load(config["dacvae_model"])
        dacvae = dacvae.to(device)
        dacvae.eval()
        for param in dacvae.parameters():
            param.requires_grad = False

    # Check if running in distributed mode
    is_distributed = dist.is_available() and dist.is_initialized()

    # Load TTS dataset (local or from HuggingFace)
    tts_dataset_local = config.get("TTS_dataset_local")

    if tts_dataset_local and os.path.exists(tts_dataset_local):
        # Use local dataset
        print(f"Loading TTS dataset from local path: {tts_dataset_local}")
        ds_tts = load_from_disk(tts_dataset_local)
    else:
        # Download from HuggingFace
        is_main_process = not is_distributed or dist.get_rank() == 0
        if is_main_process:
            print(f"Downloading TTS dataset with snapshot_download...")
            snapshot_download(
                repo_id=tts_dataset_name,
                repo_type="dataset",
                revision="main",
                max_workers=64,
            )

        if is_distributed:
            dist.barrier()

        print(f"Loading TTS dataset from HuggingFace: {tts_dataset_name}")
        ds_tts = load_dataset(tts_dataset_name, split="train")

    print(f"TTS dataset: {len(ds_tts)} samples")

    # Data collator
    data_collator = FlowMatchingDataCollator(pad_token=pad_token)

    # Check if FSDP is enabled in config
    use_fsdp = config.get("use_fsdp", False) and is_distributed

    # Set wandb environment variables for Trainer
    os.environ["WANDB_PROJECT"] = project_name
    os.environ["WANDB_RUN_NAME"] = run_name

    # Training arguments
    training_args = TrainingArguments(
        output_dir=save_folder,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 2),
        learning_rate=learning_rate,
        weight_decay=config.get("weight_decay", 0.01),
        warmup_steps=config.get("warmup_steps", 2000),
        max_grad_norm=config.get("max_grad_norm", 1.0),
        logging_steps=config.get("logging_steps", 10),
        save_steps=save_steps,
        bf16=True,
        fsdp=None,  # FSDP disabled - auto_wrap breaks embedding layers
        report_to="wandb",
        remove_unused_columns=False,
        lr_scheduler_type=config.get("lr_scheduler_type", "cosine"),
        dataloader_num_workers=config.get("dataloader_num_workers", 0),
        dataloader_pin_memory=config.get("dataloader_pin_memory", True),
        dataloader_drop_last=config.get("dataloader_drop_last", True),
        gradient_checkpointing=config.get("gradient_checkpointing", False),  # Read from config
        save_total_limit=config.get("save_total_limit", 3),
    )

    # Initialize trainer
    trainer = EchoDiTTrainer(
        model=flow_model,  # Pass as 'model' for Trainer class
        dacvae=dacvae,
        args=training_args,
        train_dataset=ds_tts,
        data_collator=data_collator,
    )

    # Train
    print("=" * 80)
    print("Starting EchoDiT training...")
    print("=" * 80)
    trainer.train()

    # Save final model
    print("Saving final model...")
    trainer.save_model(os.path.join(save_folder, "final"))

    print("Training complete!")


if __name__ == "__main__":
    main()
