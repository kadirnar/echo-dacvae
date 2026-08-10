import os

import torch
import torch.nn as nn
from huggingface_hub import HfApi

from vyvotts.checkpoint import load_pretrained_checkpoint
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
    from datasets import load_from_disk
    from transformers import Trainer, TrainingArguments
except (ImportError, RuntimeError) as exc:
    # Keep the module importable without the optional training stack. Calling
    # the fine-tuning API still fails early with a useful dependency hint.
    _TRAINING_IMPORT_ERROR = exc
    wandb = None
    yaml = None
    load_from_disk = None
    TrainingArguments = None
    Trainer = object


class EMAModel:
    """
    Exponential Moving Average of model parameters.

    Maintains a shadow copy of model parameters that are updated
    with exponential moving average during training.

    Each GPU maintains its own EMA copy for parallel training.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999, device: str = "cuda"):
        self.decay = decay
        self.device = device
        self.shadow = {}
        self.backup = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().to(device)

    @torch.no_grad()
    def update(self, model: nn.Module):
        """Update shadow parameters with EMA on same device as param."""
        for name, param in model.named_parameters():
            if name in self.shadow:
                # Keep shadow on same device as param for efficiency
                if self.shadow[name].device != param.device:
                    self.shadow[name] = self.shadow[name].to(param.device)
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)

    def apply_shadow(self, model: nn.Module):
        """Apply shadow parameters to model (for inference)."""
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name].to(param.device)

    def restore(self, model: nn.Module):
        """Restore original parameters from backup."""
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}

    def state_dict(self):
        return {"shadow": self.shadow, "decay": self.decay}

    def load_state_dict(self, state_dict):
        self.shadow = state_dict["shadow"]
        self.decay = state_dict["decay"]


class EchoDiTFineTuner(Trainer):
    """
    Trainer for fine-tuning EchoDiT flow matching TTS.

    Features:
    - Pretrained model loading
    - Layer freezing
    - EMA support
    - Validation with audio generation
    """

    def __init__(self, config: dict, dacvae=None, ema_model=None, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.config = config
        self.flow_model = self.model
        self.dacvae = dacvae
        self.ema_model = ema_model
        self.ema_update_every = config.get("ema_update_every", 10)

        # Flow matching loss with stratified logit-normal timestep distribution
        self.flow_loss_fn = FlowMatchingLoss(
            sigma_min=config.get("flow_sigma_min", 1e-4),
            velocity_weighted=config.get("flow_velocity_weighted", False),
            timestep_distribution=config.get("timestep_distribution", "stratified_logit_normal"),
            logit_normal_loc=config.get("logit_normal_loc", 0.0),
            logit_normal_scale=config.get("logit_normal_scale", 1.0),
            num_strata=config.get("num_strata", 10),
            duration_loss_weight=config.get("duration_loss_weight", 0.0),
            duration_huber_delta=config.get("duration_huber_delta", 1.0),
        )

        # HuggingFace API
        self.repo_id = config["save_folder"]
        self.api = HfApi()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Compute flow matching loss."""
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

        # Update EMA (on all GPUs for parallel training)
        if self.ema_model is not None and self.state.global_step % self.ema_update_every == 0:
            model_to_update = (
                self.flow_model.module if hasattr(self.flow_model, "module") else self.flow_model
            )
            self.ema_model.update(model_to_update)

        # Log to wandb
        if self.state.global_step % self.args.logging_steps == 0:
            if wandb.run is not None:
                log_dict = {
                    "flow_loss": loss.item(),
                    "global_step": self.state.global_step,
                    "learning_rate": self.get_learning_rate(),
                }

                # Count trainable parameters
                trainable_params = sum(
                    p.numel() for p in self.flow_model.parameters() if p.requires_grad
                )
                total_params = sum(p.numel() for p in self.flow_model.parameters())
                log_dict["trainable_ratio"] = trainable_params / total_params

                wandb.log(log_dict)

        return (loss, None) if return_outputs else loss

    def get_learning_rate(self):
        """Get current learning rate from optimizer."""
        if self.optimizer is None:
            return 0.0
        return self.optimizer.param_groups[0]["lr"]

    def save_model(self, output_dir=None, _internal_call=False):
        """Save fine-tuned model and EMA weights."""
        if output_dir is None:
            output_dir = self.args.output_dir

        flow_model_dir = os.path.join(output_dir, "flow_model")
        os.makedirs(flow_model_dir, exist_ok=True)

        if self.is_world_process_zero():
            # Get the underlying model
            model_to_save = (
                self.flow_model.module if hasattr(self.flow_model, "module") else self.flow_model
            )

            # Save main model
            cpu_state_dict = {k: v.cpu() for k, v in model_to_save.state_dict().items()}
            torch.save(cpu_state_dict, os.path.join(flow_model_dir, "pytorch_model.bin"))

            # Save EMA model if available
            if self.ema_model is not None:
                ema_state = self.ema_model.state_dict()
                torch.save(ema_state, os.path.join(flow_model_dir, "ema_model.bin"))

                # Also save EMA weights as a separate model for easy loading
                ema_weights = {k: v.cpu() for k, v in self.ema_model.shadow.items()}
                torch.save(ema_weights, os.path.join(flow_model_dir, "pytorch_model_ema.bin"))

            # Save config
            with open(os.path.join(flow_model_dir, "config.yaml"), "w") as f:
                yaml.dump(self.config, f)

            print(f"Model saved to {flow_model_dir}")


DEFAULT_FINETUNE_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__),
    "configs/finetune_config.yaml",
)


def finetune(
    config_path: str | os.PathLike[str] = DEFAULT_FINETUNE_CONFIG_PATH,
) -> None:
    """Fine-tune EchoDiT with the settings in a YAML configuration file."""
    if _TRAINING_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Fine-tuning dependencies are unavailable. Install the bounded training "
            "stack with `pip install 'vyvotts[train]'`."
        ) from _TRAINING_IMPORT_ERROR

    # Load config
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Select LOCAL_RANK before allocating the model, EMA, or validation codec.
    process = initialize_distributed()
    local_rank = process.local_rank
    device = process.device()
    is_main = process.is_main_process

    if is_main:
        print("=" * 80)
        print("EchoDiT Fine-tuning")
        print("=" * 80)
        print(f"World size: {process.world_size}")

    print(f"[Rank {local_rank}] Device: {device}")

    # Create model on correct device from the start
    if is_main:
        print("\nCreating EchoDiT model...")

    # Create model on CPU first, then move to correct GPU
    pretrained_path = config.get("pretrained_checkpoint")
    (
        use_speaker_conditioning,
        initialize_speaker_conditioning,
        speaker_patch_size,
    ) = resolve_speaker_training_options(
        config,
        pretrained_checkpoint=pretrained_path,
    )
    duration_options = resolve_duration_training_options(
        config,
        use_speaker_conditioning=use_speaker_conditioning,
        pretrained_checkpoint=pretrained_path,
    )
    (
        use_language_conditioning,
        initialize_language_conditioning,
        supported_languages,
    ) = resolve_language_training_options(
        config,
        pretrained_checkpoint=pretrained_path,
    )
    (
        supported_reference_languages,
        initialize_cross_lingual_capability,
    ) = resolve_reference_language_training_options(
        config,
        use_speaker_conditioning=use_speaker_conditioning,
        use_language_conditioning=use_language_conditioning,
        pretrained_checkpoint=pretrained_path,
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
    if is_main:
        print(f"Speaker conditioning: {'ENABLED' if use_speaker_conditioning else 'DISABLED'}")
        print(
            "Language conditioning: "
            f"{'ENABLED' if use_language_conditioning else 'DISABLED'} "
            f"({', '.join(supported_languages)})"
        )
        print(f"Learned duration: {'ENABLED' if duration_options.enabled else 'DISABLED'}")

    # Load pretrained checkpoint (on CPU to avoid GPU 0 memory spike)
    if pretrained_path:
        print(f"Loading pretrained checkpoint: {pretrained_path}")
        load_pretrained_checkpoint(
            flow_model,
            pretrained_path,
            strict=not initialize_speaker_conditioning,
            initialize_speaker_conditioning=initialize_speaker_conditioning,
            initialize_language_conditioning=initialize_language_conditioning,
            initialize_cross_lingual_capability=initialize_cross_lingual_capability,
            initialize_duration_predictor=duration_options.initialize,
        )
        if is_main:
            print("Pretrained checkpoint loaded successfully!")
    else:
        if is_main:
            print("Warning: No pretrained checkpoint specified, training from scratch!")

    # Move model to correct GPU AFTER loading checkpoint
    flow_model = flow_model.to(device)
    print(f"[Rank {local_rank}] Model moved to {device}")

    # Freeze layers
    if is_main:
        print("\nApplying layer freezing...")
    freeze_info = freeze_layers(flow_model, config)
    if is_main:
        print(f"  Frozen parameters: {freeze_info['frozen_params'] / 1e6:.2f}M")
        print(f"  Trainable parameters: {freeze_info['trainable_params'] / 1e6:.2f}M")
        print(f"  Frozen ratio: {freeze_info['frozen_ratio']:.1%}")

        # Print model info
        params_flow = flow_model.get_num_params()
        print("\nEchoDiT model parameters:")
        for k, v in params_flow.items():
            print(f"  {k}: {v / 1e6:.2f}M")

    # Initialize EMA if enabled (on each GPU for parallel training)
    ema_model = None
    if config.get("use_ema", False):
        if is_main:
            print("\nInitializing EMA on all GPUs...")
        ema_model = EMAModel(
            flow_model,
            decay=config.get("ema_decay", 0.9999),
            device=str(device),
        )
        if is_main:
            print(f"  EMA decay: {ema_model.decay}")

    # Load DACVAE for validation (on each GPU for parallel validation)
    dacvae = None
    if config.get("do_validation", False):
        if is_main:
            print("\nLoading DACVAE for validation...")
        dacvae = load_dacvae(
            config["dacvae_model"],
            backend=config.get("dacvae_backend", "bundled"),
            device=device,
            freeze=True,
            expected_latent_size=config["dacvae_latent_dim"],
        )

    # Load dataset (local prepared dataset only)
    tts_dataset_local = config.get("TTS_dataset_local")

    if not tts_dataset_local:
        raise ValueError("TTS_dataset_local must be specified in config")

    if not os.path.exists(tts_dataset_local):
        raise FileNotFoundError(
            f"Dataset not found: {tts_dataset_local}\n"
            "Create it with "
            "`vyvotts.dataset.prepare_dataset.prepare_from_local_folder("
            f"input_dir='path/to/audio', output_dir={tts_dataset_local!r})`."
        )

    if is_main:
        print(f"\nLoading prepared dataset from: {tts_dataset_local}")
    ds_tts = load_from_disk(tts_dataset_local)
    validate_tts_dataset(
        ds_tts,
        latent_size=config["dacvae_latent_dim"],
        use_speaker_conditioning=use_speaker_conditioning,
        use_language_conditioning=use_language_conditioning,
        supported_languages=supported_languages,
        supported_reference_languages=supported_reference_languages,
        require_language_coverage=True,
    )

    if is_main:
        print(f"Dataset size: {len(ds_tts)} samples")

    # Data collator
    data_collator = FlowMatchingDataCollator(
        pad_token=config["pad_token"],
        speaker_patch_size=speaker_patch_size,
    )

    # Set wandb env vars
    os.environ["WANDB_PROJECT"] = config["project_name"]
    os.environ["WANDB_RUN_NAME"] = config["run_name"]

    # Training arguments
    training_args = TrainingArguments(
        output_dir=config["save_folder"],
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 4),
        learning_rate=config["learning_rate"],
        weight_decay=config.get("weight_decay", 0.01),
        warmup_steps=config.get("warmup_steps", 500),
        warmup_ratio=config.get("warmup_ratio", 0.05),
        max_grad_norm=config.get("max_grad_norm", 0.5),
        logging_steps=config.get("logging_steps", 10),
        save_steps=config.get("save_steps", 1000),
        bf16=config.get("mixed_precision", "bf16") == "bf16",
        report_to="wandb",
        remove_unused_columns=False,
        lr_scheduler_type=config.get("lr_scheduler_type", "cosine"),
        dataloader_num_workers=config.get("dataloader_num_workers", 4),
        dataloader_pin_memory=config.get("dataloader_pin_memory", True),
        dataloader_drop_last=config.get("dataloader_drop_last", True),
        gradient_checkpointing=config.get("gradient_checkpointing", True),
        save_total_limit=config.get("save_total_limit", 3),
        resume_from_checkpoint=config.get("resume_from_checkpoint"),
        # DDP optimization
        ddp_find_unused_parameters=False,
        ddp_bucket_cap_mb=25,  # Smaller buckets for large models
        local_rank=process.trainer_local_rank,
    )

    # Initialize trainer
    trainer = EchoDiTFineTuner(
        config=config,
        model=flow_model,
        dacvae=dacvae,
        ema_model=ema_model,
        args=training_args,
        train_dataset=ds_tts,
        data_collator=data_collator,
    )

    # Train
    if is_main:
        print("\n" + "=" * 80)
        print("Starting fine-tuning...")
        print("=" * 80)

    trainer.train(resume_from_checkpoint=config.get("resume_from_checkpoint"))

    # Save final model
    if is_main:
        print("\nSaving final model...")
    trainer.save_model(os.path.join(config["save_folder"], "final"))

    if is_main:
        print("\n" + "=" * 80)
        print("Fine-tuning complete!")
        print("=" * 80)

    # Cleanup distributed
    if process.is_distributed:
        cleanup_distributed()
