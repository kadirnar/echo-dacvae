import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_logit_normal(
    batch_size: int,
    device: torch.device,
    loc: float = 0.0,
    scale: float = 1.0,
    eps: float = 1e-5,
) -> torch.Tensor:
    """
    Sample from logit-normal distribution.

    The logit-normal distribution is obtained by applying the logistic sigmoid
    to a normally distributed variable. This gives more samples near t=0 and t=1.

    Args:
        batch_size: Number of samples
        device: Device to create tensor on
        loc: Mean of the underlying normal distribution
        scale: Std of the underlying normal distribution
        eps: Small value for numerical stability

    Returns:
        Samples in (0, 1)
    """
    # Sample from normal distribution
    u = torch.randn(batch_size, device=device) * scale + loc
    # Apply sigmoid to get logit-normal
    t = torch.sigmoid(u)
    # Clamp for numerical stability
    t = t.clamp(eps, 1.0 - eps)
    return t


def sample_stratified_logit_normal(
    batch_size: int,
    device: torch.device,
    loc: float = 0.0,
    scale: float = 1.0,
    num_strata: int = 10,
    eps: float = 1e-5,
) -> torch.Tensor:
    """
    Sample from stratified logit-normal distribution.

    Stratification ensures better coverage of the timestep range by dividing
    [0, 1] into strata and sampling one point per stratum.

    Args:
        batch_size: Number of samples
        device: Device to create tensor on
        loc: Mean of the underlying normal distribution
        scale: Std of the underlying normal distribution
        num_strata: Number of strata for stratification
        eps: Small value for numerical stability

    Returns:
        Samples in (0, 1)
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_strata <= 0:
        raise ValueError("num_strata must be positive")
    if scale < 0:
        raise ValueError("scale must be non-negative")

    # Stratify the *CDF probabilities*, then map them through the inverse normal
    # CDF. Applying logit to the probabilities would collapse to a uniform
    # distribution when loc=0 and scale=1 instead of producing logit-normal
    # samples.
    effective_strata = min(batch_size, num_strata)
    stratum_ids = torch.arange(batch_size, device=device) % effective_strata
    probabilities = (stratum_ids + torch.rand(batch_size, device=device)) / effective_strata
    probabilities = probabilities.clamp(eps, 1.0 - eps)
    normal_samples = (2.0**0.5) * torch.erfinv(2.0 * probabilities - 1.0)
    t = torch.sigmoid(normal_samples * scale + loc).clamp(eps, 1.0 - eps)

    # Shuffle so batch position is independent of the selected stratum.
    perm = torch.randperm(t.shape[0], device=device)
    return t[perm]


class FlowMatchingLoss(nn.Module):
    """
    Flow matching loss for continuous data.

    Implements the conditional flow matching objective:
    - Sample timestep t ~ LogitNormal (stratified) or Uniform
    - Sample noise x_0 ~ N(0, I)
    - Interpolate: x_t = (1-t) * x_0 + t * x_1
    - Target velocity: v = x_1 - x_0
    - Loss: MSE(model(x_t, t, cond), v)

    Args:
        sigma_min: Legacy compatibility field; unused by the straight interpolation path
        velocity_weighted: Whether to weight loss by velocity magnitude
        timestep_distribution: "uniform", "logit_normal", or "stratified_logit_normal"
        logit_normal_loc: Mean for logit-normal distribution
        logit_normal_scale: Scale for logit-normal distribution
        num_strata: Number of strata for stratified sampling
        duration_loss_weight: Weight for EchoDiT v2 log-frame Huber loss; zero disables it
        duration_huber_delta: Huber transition point for log-frame regression
    """

    def __init__(
        self,
        sigma_min: float = 1e-4,
        velocity_weighted: bool = False,
        timestep_distribution: str = "stratified_logit_normal",
        logit_normal_loc: float = 0.0,
        logit_normal_scale: float = 1.0,
        num_strata: int = 10,
        duration_loss_weight: float = 0.0,
        duration_huber_delta: float = 1.0,
    ):
        super().__init__()
        if duration_loss_weight < 0:
            raise ValueError("duration_loss_weight must be non-negative")
        if duration_huber_delta <= 0:
            raise ValueError("duration_huber_delta must be positive")
        self.sigma_min = sigma_min
        self.velocity_weighted = velocity_weighted
        self.timestep_distribution = timestep_distribution
        self.logit_normal_loc = logit_normal_loc
        self.logit_normal_scale = logit_normal_scale
        self.num_strata = num_strata
        self.duration_loss_weight = duration_loss_weight
        self.duration_huber_delta = duration_huber_delta

    def forward(
        self,
        model: nn.Module,
        latents: torch.Tensor,  # [B, D, T] target latents
        conditioning_ids: torch.Tensor,  # [B, L] text token IDs
        conditioning_mask: torch.Tensor | None = None,  # [B, L]
        latent_mask: torch.Tensor | None = None,  # [B, T]
        speaker_latent: torch.Tensor | None = None,  # [B, D, T_speaker]
        speaker_mask: torch.Tensor | None = None,  # [B, T_speaker] or [B, L_speaker]
        language_ids: torch.Tensor | None = None,  # [B] target-language IDs
    ) -> torch.Tensor:
        """
        Compute flow matching loss.

        Args:
            model: Flow matching model
            latents: Target latents [B, D, T]
            conditioning_ids: Text conditioning [B, L]
            conditioning_mask: Mask for text [B, L]
            latent_mask: Mask for latents [B, T]
            speaker_latent: Speaker reference latents [B, D, T_speaker] (optional)
            speaker_mask: Valid speaker frames or patches (optional)
            language_ids: Stable target-language IDs (optional for legacy English)

        Returns:
            Loss scalar
        """
        B, D, T = latents.shape
        device = latents.device
        if latent_mask is not None:
            expected_shape = (B, T)
            if tuple(latent_mask.shape) != expected_shape:
                raise ValueError(
                    f"latent_mask must have shape {expected_shape}; got {tuple(latent_mask.shape)}."
                )
            latent_mask = latent_mask.to(device=device, dtype=torch.bool)

        # Sample timesteps based on distribution
        if self.timestep_distribution == "uniform":
            t = torch.rand(B, device=device)
        elif self.timestep_distribution == "logit_normal":
            t = sample_logit_normal(
                B,
                device,
                loc=self.logit_normal_loc,
                scale=self.logit_normal_scale,
            )
        elif self.timestep_distribution == "stratified_logit_normal":
            t = sample_stratified_logit_normal(
                B,
                device,
                loc=self.logit_normal_loc,
                scale=self.logit_normal_scale,
                num_strata=self.num_strata,
            )
        else:
            raise ValueError(f"Unknown timestep distribution: {self.timestep_distribution}")

        # Sample source noise
        x_0 = torch.randn_like(latents)
        x_1 = latents

        # Interpolate (conditional flow matching)
        x_t = (1 - t[:, None, None]) * x_0 + t[:, None, None] * x_1

        # Target velocity
        v_target = x_1 - x_0

        # Model prediction (use keyword arguments)
        model_kwargs = {
            "latents": x_t,
            "conditioning_ids": conditioning_ids,
            "timesteps": t,
            "attention_mask": conditioning_mask,
            "speaker_latent": speaker_latent,
            "speaker_mask": speaker_mask,
            "language_ids": language_ids,
            "use_cfg_dropout": True,
        }
        if latent_mask is not None:
            model_kwargs["latent_mask"] = latent_mask
        if self.duration_loss_weight > 0:
            model_kwargs["return_duration_prediction"] = True
        model_output = model(**model_kwargs)
        if self.duration_loss_weight > 0:
            if not isinstance(model_output, tuple) or len(model_output) != 2:
                raise RuntimeError(
                    "A positive duration_loss_weight requires an EchoDiT v2 model output."
                )
            v_pred, duration_prediction = model_output
            if tuple(duration_prediction.shape) != (B,):
                raise ValueError(
                    "Duration prediction must have shape "
                    f"{(B,)}; got {tuple(duration_prediction.shape)}."
                )
        else:
            if not isinstance(model_output, torch.Tensor):
                raise RuntimeError("Legacy flow loss expects a tensor velocity prediction.")
            v_pred = model_output

        # Compute MSE loss
        loss = F.mse_loss(v_pred, v_target, reduction="none")

        # Weight each latent position before reducing to a scalar.
        if self.velocity_weighted:
            velocity_norm = torch.linalg.vector_norm(
                v_target,
                dim=1,
                keepdim=True,
            )
            loss = loss * velocity_norm

        # Apply latent mask if provided
        if latent_mask is not None:
            # Expand mask to match latent dimensions [B, T] -> [B, D, T]
            mask = latent_mask[:, None, :].expand_as(loss)
            loss = loss * mask
            # Average only over valid positions
            loss = loss.sum() / mask.sum().clamp(min=1.0)
        else:
            loss = loss.mean()

        if self.duration_loss_weight > 0:
            if latent_mask is None:
                target_frames = torch.full((B,), T, device=device, dtype=torch.float32)
            else:
                target_frames = latent_mask.sum(dim=1, dtype=torch.float32)
                if not bool((target_frames > 0).all()):
                    raise ValueError("Every duration target must contain at least one valid frame.")
            duration_target = torch.log1p(target_frames)
            duration_loss = F.huber_loss(
                duration_prediction.float(),
                duration_target,
                delta=self.duration_huber_delta,
            )
            loss = loss + self.duration_loss_weight * duration_loss

        return loss
