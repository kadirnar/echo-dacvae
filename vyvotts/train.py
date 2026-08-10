import os

import torch
import torch.distributed as dist
from huggingface_hub import HfApi, snapshot_download

from vyvotts.dacvae import load_dacvae
from vyvotts.dataset.data_collator import FlowMatchingDataCollator
from vyvotts.distributed import cleanup_distributed, initialize_distributed
from vyvotts.losses.flow_matching_loss import FlowMatchingLoss
from vyvotts.model_presets import resolve_model_architecture
from vyvotts.models.flow_matching import create_flow_matching_echodit
from vyvotts.training_utils import (
    freeze_layers,
    resolve_duration_training_options,
    resolve_language_training_options,
    resolve_reference_language_training_options,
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
    # Keep the module importable in the lightweight inference install. Calling
    # the training API still fails early with a useful dependency hint.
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
    - DDP distributed training through torchrun/Transformers Trainer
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
            duration_loss_weight=training_config.get("duration_loss_weight", 0.0),
            duration_huber_delta=training_config.get("duration_huber_delta", 1.0),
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
        language_ids = inputs.get("language_ids", None)

        loss = self.flow_loss_fn(
            model=model,
            latents=latents,
            conditioning_ids=conditioning_ids,
            conditioning_mask=conditioning_mask,
            latent_mask=latent_mask,
            speaker_latent=speaker_latent,
            speaker_mask=speaker_mask,
            language_ids=language_ids,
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

        # Save flow model
        flow_model_dir = os.path.join(output_dir, "flow_model")
        os.makedirs(flow_model_dir, exist_ok=True)

        # For DDP, only save on rank 0
        if self.is_world_process_zero():
            # Get the underlying model (unwrap DDP if needed)
            model_to_save = (
                self.flow_model.module if hasattr(self.flow_model, "module") else self.flow_model
            )
            cpu_state_dict = model_to_save.state_dict()
            torch.save(cpu_state_dict, os.path.join(flow_model_dir, "pytorch_model.bin"))
            print(f"Model saved to {flow_model_dir}")


DEFAULT_TRAIN_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__),
    "configs/echodit_config.yaml",
)


def train(
    config_path: str | os.PathLike[str] = DEFAULT_TRAIN_CONFIG_PATH,
) -> None:
    """Train EchoDiT with the settings in a YAML configuration file."""
    if _TRAINING_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Training dependencies are unavailable. Install the bounded training "
            "stack with `pip install 'vyvotts[train]'`."
        ) from _TRAINING_IMPORT_ERROR
    with open(config_path, encoding="utf-8") as file:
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

    # torchrun sets LOCAL_RANK/RANK/WORLD_SIZE. Select the local device before
    # allocating a model or validation DACVAE, then let Trainer wrap the model.
    process = initialize_distributed()
    device = process.device()

    if process.is_main_process:
        print(f"Device: {device}")
        print(f"World size: {process.world_size}")

    # Initialize EchoDiT flow matching model for TTS
    print("Loading EchoDiT flow matching model...")
    use_speaker_conditioning, _, speaker_patch_size = resolve_speaker_training_options(config)
    duration_options = resolve_duration_training_options(
        config,
        use_speaker_conditioning=use_speaker_conditioning,
    )
    use_language_conditioning, _, supported_languages = resolve_language_training_options(config)
    supported_reference_languages, _ = resolve_reference_language_training_options(
        config,
        use_speaker_conditioning=use_speaker_conditioning,
        use_language_conditioning=use_language_conditioning,
    )
    architecture = resolve_model_architecture(config)
    flow_model = create_flow_matching_echodit(
        latent_size=config["dacvae_latent_dim"],
        text_vocab_size=config["text_vocab_size"],
        speaker_patch_size=speaker_patch_size,
        **architecture.model_kwargs(),
        norm_eps=config.get("norm_eps", 1e-6),
        cfg_dropout=config["cfg_dropout"],
        cfg_dropout_text=config.get("cfg_dropout_text", 0.1),
        cfg_dropout_speaker=config.get("cfg_dropout_speaker", 0.1),
        use_speaker_conditioning=use_speaker_conditioning,
        use_language_conditioning=use_language_conditioning,
        supported_languages=supported_languages,
        supported_reference_languages=supported_reference_languages,
        use_duration_predictor=duration_options.enabled,
        duration_predictor_hidden_size=duration_options.hidden_size,
        duration_predictor_num_layers=duration_options.num_layers,
        duration_predictor_use_speaker=duration_options.uses_speaker,
    )
    print(f"Speaker conditioning: {'ENABLED' if use_speaker_conditioning else 'DISABLED'}")
    print(
        "Language conditioning: "
        f"{'ENABLED' if use_language_conditioning else 'DISABLED'} "
        f"({', '.join(supported_languages)})"
    )
    print(f"Learned duration: {'ENABLED' if duration_options.enabled else 'DISABLED'}")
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

    # Load TTS dataset (local or from HuggingFace)
    tts_dataset_local = config.get("TTS_dataset_local")

    if tts_dataset_local and os.path.exists(tts_dataset_local):
        # Use local dataset
        print(f"Loading TTS dataset from local path: {tts_dataset_local}")
        ds_tts = load_from_disk(tts_dataset_local)
    else:
        # Download from HuggingFace
        if process.is_main_process:
            print("Downloading TTS dataset with snapshot_download...")
            snapshot_download(
                repo_id=tts_dataset_name,
                repo_type="dataset",
                revision="main",
                max_workers=64,
            )

        if process.is_distributed:
            dist.barrier()

        print(f"Loading TTS dataset from HuggingFace: {tts_dataset_name}")
        ds_tts = load_dataset(tts_dataset_name, split="train")

    print(f"TTS dataset: {len(ds_tts)} samples")
    validate_tts_dataset(
        ds_tts,
        latent_size=config["dacvae_latent_dim"],
        use_speaker_conditioning=use_speaker_conditioning,
        use_language_conditioning=use_language_conditioning,
        supported_languages=supported_languages,
        supported_reference_languages=supported_reference_languages,
        require_language_coverage=True,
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
        bf16=config.get("mixed_precision", "bf16") == "bf16",
        report_to="wandb",
        remove_unused_columns=False,
        lr_scheduler_type=config.get("lr_scheduler_type", "cosine"),
        dataloader_num_workers=config.get("dataloader_num_workers", 0),
        dataloader_pin_memory=config.get("dataloader_pin_memory", True),
        dataloader_drop_last=config.get("dataloader_drop_last", True),
        gradient_checkpointing=config.get("gradient_checkpointing", False),  # Read from config
        save_total_limit=config.get("save_total_limit", 3),
        ddp_find_unused_parameters=False,
        ddp_bucket_cap_mb=config.get("ddp_bucket_cap_mb", 25),
        local_rank=process.trainer_local_rank,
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
    if process.is_distributed:
        cleanup_distributed()
