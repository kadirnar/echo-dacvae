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
    # Determine how many samples per stratum
    samples_per_stratum = batch_size // num_strata
    remainder = batch_size % num_strata

    all_samples = []

    for i in range(num_strata):
        n_samples = samples_per_stratum + (1 if i < remainder else 0)
        if n_samples == 0:
            continue

        # Stratum boundaries in logit space
        low = i / num_strata
        high = (i + 1) / num_strata

        # Sample uniformly within stratum, then apply logit-normal transform
        u_uniform = torch.rand(n_samples, device=device) * (high - low) + low
        # Convert to normal space via inverse sigmoid (logit)
        u_normal = torch.logit(u_uniform.clamp(eps, 1.0 - eps))
        # Apply scale and loc
        u_scaled = u_normal * scale + loc
        # Back to [0, 1] via sigmoid
        t = torch.sigmoid(u_scaled)
        t = t.clamp(eps, 1.0 - eps)
        all_samples.append(t)

    # Concatenate and shuffle
    t = torch.cat(all_samples, dim=0)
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
        sigma_min: Minimum noise level for numerical stability
        velocity_weighted: Whether to weight loss by velocity magnitude
        timestep_distribution: "uniform", "logit_normal", or "stratified_logit_normal"
        logit_normal_loc: Mean for logit-normal distribution
        logit_normal_scale: Scale for logit-normal distribution
        num_strata: Number of strata for stratified sampling
    """

    def __init__(
        self,
        sigma_min: float = 1e-4,
        velocity_weighted: bool = False,
        timestep_distribution: str = "stratified_logit_normal",
        logit_normal_loc: float = 0.0,
        logit_normal_scale: float = 1.0,
        num_strata: int = 10,
    ):
        super().__init__()
        self.sigma_min = sigma_min
        self.velocity_weighted = velocity_weighted
        self.timestep_distribution = timestep_distribution
        self.logit_normal_loc = logit_normal_loc
        self.logit_normal_scale = logit_normal_scale
        self.num_strata = num_strata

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
        v_pred = model(
            latents=x_t,
            conditioning_ids=conditioning_ids,
            timesteps=t,
            attention_mask=conditioning_mask,
            speaker_latent=speaker_latent,
            speaker_mask=speaker_mask,
            language_ids=language_ids,
            use_cfg_dropout=True,
        )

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

        return loss
