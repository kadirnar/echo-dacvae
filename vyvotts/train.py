import argparse
import os
from collections.abc import Sequence

import torch
from huggingface_hub import HfApi, snapshot_download

from vyvotts.dacvae import load_dacvae
from vyvotts.dataset.data_collator import FlowMatchingDataCollator
from vyvotts.losses.flow_matching_loss import FlowMatchingLoss
from vyvotts.models.flow_matching import create_flow_matching_echodit
from vyvotts.training_utils import (
    freeze_layers,
    resolve_speaker_training_options,
    validate_tts_dataset,
)

_TRAINING_IMPORT_ERROR: Exception | None = None
try:
    import wandb
    import yaml
    from datasets import load_dataset, load_from_disk
    from transformers import Trainer, TrainingArguments
except (ImportError, RuntimeError) as exc:
    # Keep ``python -m vyvotts.train --help`` usable in the lightweight
    # inference install. Actual training still fails early with a useful hint.
    _TRAINING_IMPORT_ERROR = exc
    wandb = None
    yaml = None
    load_dataset = None
    load_from_disk = None
    TrainingArguments = None
    Trainer = object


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
        dacvae=None,  # For validation (optional)
        training_config: dict | None = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if training_config is None:
            raise ValueError("training_config is required")

        self.flow_model = self.model  # Get model from parent Trainer
        self.dacvae = dacvae
        self.training_config = training_config

        # Flow matching loss with stratified logit-normal timestep distribution
        self.flow_loss_fn = FlowMatchingLoss(
            sigma_min=training_config.get("flow_sigma_min", 1e-4),
            velocity_weighted=training_config.get("flow_velocity_weighted", False),
            timestep_distribution=training_config.get(
                "timestep_distribution",
                "stratified_logit_normal",
            ),
            logit_normal_loc=training_config.get("logit_normal_loc", 0.0),
            logit_normal_scale=training_config.get("logit_normal_scale", 1.0),
            num_strata=training_config.get("num_strata", 10),
        )

        # HuggingFace API for model saving
        self.repo_id = training_config["save_folder"]
        self.api = HfApi()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute flow matching loss for TTS.

        Args:
            model: Model passed by Trainer, including any distributed wrapper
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
        speaker_mask = inputs.get("speaker_mask", None)

        loss = self.flow_loss_fn(
            model=model,
            latents=latents,
            conditioning_ids=conditioning_ids,
            conditioning_mask=conditioning_mask,
            latent_mask=latent_mask,
            speaker_latent=speaker_latent,
            speaker_mask=speaker_mask,
        )

        # Log flow loss to wandb (only if wandb is initialized by Trainer)
        if self.state.global_step % self.args.logging_steps == 0:
            if wandb.run is not None:
                wandb.log(
                    {
                        "flow_loss": loss.item(),
                        "global_step": self.state.global_step,
                    }
                )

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
            model_to_save = (
                self.flow_model.module if hasattr(self.flow_model, "module") else self.flow_model
            )
            cpu_state_dict = model_to_save.state_dict()
            torch.save(cpu_state_dict, os.path.join(flow_model_dir, "pytorch_model.bin"))
            print(f"Model saved to {flow_model_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train EchoDiT with flow matching")
    parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "configs/echodit_config.yaml"),
        help="Path to the EchoDiT YAML training config",
    )
    return parser


def main(argv: Sequence[str] | None = None):
    """Main training function."""
    args = build_parser().parse_args(argv)
    if _TRAINING_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Training dependencies are unavailable. Install the bounded training "
            "stack with `pip install 'vyvotts[train]'`."
        ) from _TRAINING_IMPORT_ERROR
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    tts_dataset_name = config["TTS_dataset"]
    run_name = config["run_name"]
    project_name = config["project_name"]
    save_folder = config["save_folder"]
    epochs = config["epochs"]
    batch_size = config["batch_size"]
    save_steps = config["save_steps"]
    pad_token = config["pad_token"]
    learning_rate = config["learning_rate"]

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
    use_speaker_conditioning, _, speaker_patch_size = resolve_speaker_training_options(config)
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
        speaker_patch_size=speaker_patch_size,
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
    print("\nEchoDiT model parameters:")
    for k, v in params_flow.items():
        print(f"  {k}: {v / 1e6:.2f}M")

    # Apply layer freezing based on config
    # By default both encoders remain trainable.
    print("\nApplying layer freezing configuration...")
    freeze_info = freeze_layers(flow_model, config)
    print(
        f"  Text encoder training: {'DISABLED' if config.get('freeze_text_encoder', False) else 'ENABLED'}"
    )
    print(
        f"  Speaker encoder training: {'DISABLED' if config.get('freeze_speaker_encoder', False) else 'ENABLED'}"
    )
    print(f"  Frozen parameters: {freeze_info['frozen_params'] / 1e6:.2f}M")
    print(f"  Trainable parameters: {freeze_info['trainable_params'] / 1e6:.2f}M")
    print(f"  Frozen ratio: {freeze_info['frozen_ratio']:.1%}")

    # Load DACVAE for validation (optional, frozen)
    dacvae = None
    if config.get("do_validation", False):
        dacvae = load_dacvae(
            config["dacvae_model"],
            backend=config.get("dacvae_backend", "bundled"),
            device=device,
            freeze=True,
            expected_latent_size=config["dacvae_latent_dim"],
        )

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
            print("Downloading TTS dataset with snapshot_download...")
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
    validate_tts_dataset(
        ds_tts,
        latent_size=config["dacvae_latent_dim"],
        use_speaker_conditioning=use_speaker_conditioning,
    )

    # Data collator
    data_collator = FlowMatchingDataCollator(
        pad_token=pad_token,
        speaker_patch_size=speaker_patch_size,
    )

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
        training_config=config,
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
