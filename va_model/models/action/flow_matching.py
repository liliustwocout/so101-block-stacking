"""Conditional flow-matching action expert and Euler sampler."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ...config import FlowConfig
from ...types import PolicyLoss
from ..fusion import MoTContextCache, MoTStateCache, PrefixMoT


def sinusoidal_time_embedding(
    time: Tensor, dimension: int, min_period: float = 0.004, max_period: float = 4.0
) -> Tensor:
    """Encode scalar flow times `[B]` as sinusoidal vectors `[B,D]`."""

    if time.ndim != 1:
        raise ValueError(f"time must have shape [B], got {tuple(time.shape)}")
    if dimension < 2:
        raise ValueError("time embedding dimension must be at least two")
    half = dimension // 2
    periods = torch.logspace(
        math.log10(min_period),
        math.log10(max_period),
        half,
        device=time.device,
        dtype=torch.float32,
    )
    angles = time.float()[:, None] * (2.0 * math.pi / periods[None, :])
    embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
    if dimension % 2:
        embedding = torch.cat((embedding, torch.zeros_like(embedding[:, :1])), dim=-1)
    return embedding.to(time.dtype)


def flow_interpolate(actions: Tensor, noise: Tensor, time: Tensor) -> Tensor:
    """Return `x_t=(1-t)*actions+t*noise` for action chunks `[B,H,A]`."""

    if actions.shape != noise.shape or actions.ndim != 3:
        raise ValueError("actions and noise must have the same [B,H,A] shape")
    if time.shape != (actions.shape[0],):
        raise ValueError(f"time must have shape {(actions.shape[0],)}, got {tuple(time.shape)}")
    weight = time[:, None, None]
    return (1.0 - weight) * actions + weight * noise


def flow_target(actions: Tensor, noise: Tensor) -> Tensor:
    """Return the constant velocity target from data at `t=0` to noise at `t=1`."""

    if actions.shape != noise.shape:
        raise ValueError(f"actions and noise shapes must match, got {actions.shape} and {noise.shape}")
    return noise - actions


class FlowMatchingActionExpert(nn.Module):
    """Predict and integrate action velocity conditioned by state and cached context."""

    def __init__(
        self,
        d_model: int,
        action_dim: int,
        action_horizon: int,
        state_tokens: int,
        backbone: PrefixMoT,
        config: FlowConfig,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.state_tokens = int(state_tokens)
        self.backbone = backbone
        self.config = config
        self.action_projection = nn.Linear(self.action_dim, self.d_model)
        self.time_projection = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.action_position = nn.Parameter(torch.zeros(1, self.action_horizon, self.d_model))
        self.state_type = nn.Parameter(torch.zeros(1, self.state_tokens, self.d_model))
        self.input_norm = nn.LayerNorm(self.d_model)
        self.velocity_head = nn.Linear(self.d_model, self.action_dim)
        nn.init.trunc_normal_(self.action_position, std=0.02)
        nn.init.trunc_normal_(self.state_type, std=0.02)

    def sample_time(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Sample beta-distributed flow times in `[time_min, 1]`."""

        concentration1 = torch.full((batch_size,), self.config.time_beta_alpha, device=device, dtype=torch.float32)
        concentration0 = torch.full((batch_size,), self.config.time_beta_beta, device=device, dtype=torch.float32)
        time = torch.distributions.Beta(concentration1, concentration0).sample()
        return (self.config.time_min + (1.0 - self.config.time_min) * time).to(dtype)

    def predict_velocity(
        self,
        noisy_actions: Tensor,
        time: Tensor,
        state_tokens: Tensor | None,
        context: MoTContextCache,
        action_pad_mask: Tensor | None = None,
        state_cache: MoTStateCache | None = None,
    ) -> Tensor:
        """Predict velocity `[B,H,A]` from noisy action, time, and conditions."""

        self._validate_inputs(noisy_actions, time, state_tokens, action_pad_mask, state_cache)
        time = time.to(device=noisy_actions.device, dtype=noisy_actions.dtype)
        if state_tokens is not None and state_tokens.device != noisy_actions.device:
            raise ValueError("state_tokens and noisy_actions must be on the same device")
        if context.padding_mask.device != noisy_actions.device:
            raise ValueError("context and noisy_actions must be on the same device")
        if state_cache is not None and state_cache.padding_mask.device != noisy_actions.device:
            raise ValueError("state_cache and noisy_actions must be on the same device")
        if action_pad_mask is None:
            action_pad_mask = torch.zeros(
                noisy_actions.shape[:2], dtype=torch.bool, device=noisy_actions.device
            )
        else:
            action_pad_mask = action_pad_mask.to(device=noisy_actions.device, dtype=torch.bool)

        time_condition = self.time_projection(sinusoidal_time_embedding(time, self.d_model))
        action_tokens = self.action_projection(noisy_actions) + self.action_position
        if self.backbone.time_conditioning == "additive":
            action_tokens = action_tokens + time_condition[:, None, :]
        if self.state_tokens:
            assert state_tokens is not None
            state_tokens = state_tokens + self.state_type
            if self.backbone.time_conditioning == "additive":
                state_tokens = state_tokens + time_condition[:, None, :]
            tokens = self.input_norm(torch.cat((state_tokens, action_tokens), dim=1))
            padding_mask = torch.cat(
                (
                    torch.zeros(
                        (noisy_actions.shape[0], self.state_tokens),
                        dtype=torch.bool,
                        device=noisy_actions.device,
                    ),
                    action_pad_mask,
                ),
                dim=1,
            )
            decoded = self.backbone.decode_action(tokens, context, padding_mask)
            decoded_actions = decoded[:, self.state_tokens :]
        else:
            tokens = self.input_norm(action_tokens)
            decoded_actions = self.backbone.decode_action(
                tokens, context, action_pad_mask, state=state_cache,
                time_condition=time_condition if self.backbone.time_conditioning == "adaln_zero" else None,
            )
        velocity = self.velocity_head(decoded_actions)
        return velocity.masked_fill(action_pad_mask.unsqueeze(-1), 0.0)

    def training_loss(
        self,
        actions: Tensor,
        state_tokens: Tensor | None,
        context: MoTContextCache,
        action_pad_mask: Tensor | None = None,
        action_dim_mask: Tensor | None = None,
        noise: Tensor | None = None,
        time: Tensor | None = None,
        state_cache: MoTStateCache | None = None,
        source_mean: Tensor | None = None,
        align_loss_weight: float = 0.0,
        source_log_var: Tensor | None = None,
        nll_loss_weight: float = 0.0,
        align_temperature: float = 0.1,
        align_source_proj: nn.Module | None = None,
        align_action_proj: nn.Module | None = None,
        source_log_var_bounds: tuple[float, float] | None = None,
    ) -> PolicyLoss:
        """Compute flow loss and optional learned-prior objectives."""

        self._validate_action_shape(actions)
        batch_size = actions.shape[0]
        noise = torch.randn_like(actions) if noise is None else noise.to(device=actions.device, dtype=actions.dtype)
        if noise.shape != actions.shape:
            raise ValueError(f"noise must have shape {tuple(actions.shape)}, got {tuple(noise.shape)}")
        source = self._sample_source(noise, source_mean, source_log_var)
        if time is None:
            time = self.sample_time(batch_size, actions.device, actions.dtype)
        else:
            time = time.to(device=actions.device, dtype=actions.dtype)
        noisy_actions = flow_interpolate(actions, source, time)
        prediction = self.predict_velocity(
            noisy_actions, time, state_tokens, context, action_pad_mask, state_cache
        )
        target = flow_target(actions, source)
        valid = self._valid_action_mask(actions, action_pad_mask, action_dim_mask)
        element_loss = (prediction - target).abs() if self.config.loss == "l1" else (prediction - target).square()
        loss = element_loss.masked_select(valid).mean()
        loss_terms = {"flow": loss}
        metrics = {"flow_loss": loss.detach(), "mean_flow_time": time.detach().mean()}
        if source_mean is not None and source_log_var is not None:
            nll = self._gaussian_nll(actions, source_mean, source_log_var, valid)
            contrastive = self._contrastive_loss(
                source, actions, valid, align_source_proj, align_action_proj, align_temperature
            )
            loss = loss + nll_loss_weight * nll + align_loss_weight * contrastive
            loss_terms.update({"nll": nll_loss_weight * nll, "infonce": align_loss_weight * contrastive})
            metrics.update({
                "nll_loss": nll.detach(),
                "align_loss": contrastive.detach(),
                "weighted_nll_loss": (nll_loss_weight * nll).detach(),
                "weighted_align_loss": (align_loss_weight * contrastive).detach(),
                "source_to_action_l1": (source.float() - actions.float()).abs().masked_select(valid).mean().detach(),
                "source_mean_to_action_l1": (source_mean.float() - actions.float()).abs()
                .masked_select(valid).mean().detach(),
            })
            metrics.update(self._source_sigma_metrics(source_log_var, valid, source_log_var_bounds))
        elif source_mean is not None:
            alignment = (source_mean.float() - actions.float()).abs().masked_select(valid).mean()
            loss = loss + align_loss_weight * alignment
            loss_terms["center_l1"] = align_loss_weight * alignment
            metrics.update({
                "source_align_loss": alignment.detach(),
                "weighted_source_align_loss": (align_loss_weight * alignment).detach(),
                "source_to_action_l1": (source.float() - actions.float()).abs().masked_select(valid).mean().detach(),
            })
        return PolicyLoss(
            loss=loss,
            metrics=metrics,
            loss_terms=loss_terms,
        )

    @torch.no_grad()
    def sample(
        self,
        state_tokens: Tensor | None,
        context: MoTContextCache,
        noise: Tensor | None = None,
        num_steps: int | None = None,
        state_cache: MoTStateCache | None = None,
        source_mean: Tensor | None = None,
        source_log_var: Tensor | None = None,
    ) -> Tensor:
        """Integrate a Gaussian source at t=1 to actions at t=0."""

        if state_tokens is not None:
            batch_size = state_tokens.shape[0]
            device = state_tokens.device
        elif state_cache is not None:
            batch_size = state_cache.padding_mask.shape[0]
            device = state_cache.padding_mask.device
        else:
            raise ValueError("state_tokens or state_cache is required")
        steps = self.config.num_inference_steps if num_steps is None else int(num_steps)
        if steps < 1:
            raise ValueError("num_steps must be positive")
        if noise is None:
            noise = torch.randn(
                (batch_size, self.action_horizon, self.action_dim),
                device=device,
                dtype=next(self.parameters()).dtype,
            )
        else:
            noise = noise.to(device=device)
            self._validate_action_shape(noise)
            if noise.shape[0] != batch_size:
                raise ValueError("noise and state batch sizes must match")

        actions = self._sample_source(noise, source_mean, source_log_var)
        times = torch.linspace(1.0, 0.0, steps + 1, device=actions.device, dtype=actions.dtype)
        for current, following in zip(times[:-1], times[1:], strict=True):
            time = current.expand(batch_size)
            velocity = self.predict_velocity(actions, time, state_tokens, context, state_cache=state_cache)
            actions = actions + (following - current) * velocity
        return actions

    def _sample_source(
        self, noise: Tensor, source_mean: Tensor | None, source_log_var: Tensor | None = None
    ) -> Tensor:
        """Sample `mu + exp(0.5*log_var)*epsilon` with horizon-shaped parameters."""

        if source_mean is None:
            if source_log_var is not None:
                raise ValueError("source_log_var requires source_mean")
            return noise
        if source_mean.shape != noise.shape:
            raise ValueError(f"source_mean must have shape {tuple(noise.shape)}, got {tuple(source_mean.shape)}")
        if source_mean.device != noise.device:
            raise ValueError("source_mean and noise must be on the same device")
        if source_log_var is None:
            return source_mean.to(dtype=noise.dtype) + noise
        if source_log_var.shape != noise.shape:
            raise ValueError(f"source_log_var must have shape {tuple(noise.shape)}, got {tuple(source_log_var.shape)}")
        if source_log_var.device != noise.device:
            raise ValueError("source_log_var and noise must be on the same device")
        return source_mean.to(dtype=noise.dtype) + torch.exp(0.5 * source_log_var.to(dtype=noise.dtype)) * noise

    def _gaussian_nll(
        self, actions: Tensor, source_mean: Tensor, source_log_var: Tensor, valid: Tensor
    ) -> Tensor:
        """Return masked diagonal-Gaussian NLL of actions under the prior."""

        log_var = source_log_var.float()
        squared_error = (actions.float() - source_mean.float()).square()
        nll = 0.5 * (log_var + squared_error / log_var.exp() + math.log(2.0 * math.pi))
        return nll.masked_select(valid).mean()

    @staticmethod
    def _source_sigma_metrics(
        source_log_var: Tensor, valid: Tensor, bounds: tuple[float, float] | None,
    ) -> dict[str, Tensor]:
        """Summarize valid sigma values and per-step support without padding bias."""

        log_var = source_log_var.detach().float()
        sigma = (0.5 * log_var).exp()
        values = sigma.masked_select(valid)
        metrics = {
            "source_sigma_mean": values.mean(),
            "source_sigma_min": values.min(),
            "source_sigma_max": values.max(),
        }
        if bounds is None:
            return metrics
        # Clamp constants are rounded to the source dtype under AMP.
        lower_bound = source_log_var.new_tensor(bounds[0]).float()
        upper_bound = source_log_var.new_tensor(bounds[1]).float()
        metrics.update({
            "source_sigma_lower_bound_fraction": (log_var.masked_select(valid) <= lower_bound).float().mean(),
            "source_sigma_upper_bound_fraction": (log_var.masked_select(valid) >= upper_bound).float().mean(),
        })
        counts = valid.sum(dim=(0, 2))
        means = sigma.masked_fill(~valid, 0.0).sum(dim=(0, 2)) / counts.clamp_min(1)
        minima = sigma.masked_fill(~valid, float("inf")).amin(dim=(0, 2))
        maxima = sigma.masked_fill(~valid, float("-inf")).amax(dim=(0, 2))
        # Zero denotes an unsupported step; its count is always logged alongside it.
        minima = minima.masked_fill(counts == 0, 0.0)
        maxima = maxima.masked_fill(counts == 0, 0.0)
        for step in range(sigma.shape[1]):
            prefix = f"source_sigma_step_{step:02d}"
            metrics.update({
                f"{prefix}_count": counts[step],
                f"{prefix}_mean": means[step],
                f"{prefix}_min": minima[step],
                f"{prefix}_max": maxima[step],
            })
        return metrics

    def _contrastive_loss(
        self,
        source: Tensor,
        actions: Tensor,
        valid: Tensor,
        source_proj: nn.Module | None,
        action_proj: nn.Module | None,
        temperature: float,
    ) -> Tensor:
        """Return symmetric batch InfoNCE between paired source/action chunks."""

        if source_proj is None or action_proj is None:
            raise ValueError("LeaP alignment requires both projection heads")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("alignment temperature must be finite and positive")
        if not valid.flatten(1).any(dim=1).all():
            raise ValueError("LeaP alignment requires at least one valid action element per sample")
        source_embedding = source_proj(source.masked_fill(~valid, 0.0))
        action_embedding = action_proj(actions.masked_fill(~valid, 0.0))
        with torch.autocast(device_type=source.device.type, enabled=False):
            logits = source_embedding.float() @ action_embedding.float().transpose(0, 1) / temperature
            labels = torch.arange(source.shape[0], device=source.device)
            return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.transpose(0, 1), labels))

    def _validate_action_shape(self, actions: Tensor) -> None:
        expected_tail = (self.action_horizon, self.action_dim)
        if actions.ndim != 3 or actions.shape[1:] != expected_tail:
            raise ValueError(
                f"actions must have shape [B,{self.action_horizon},{self.action_dim}], "
                f"got {tuple(actions.shape)}"
            )

    def _validate_inputs(
        self,
        actions: Tensor,
        time: Tensor,
        state_tokens: Tensor | None,
        action_pad_mask: Tensor | None,
        state_cache: MoTStateCache | None,
    ) -> None:
        self._validate_action_shape(actions)
        if time.shape != (actions.shape[0],):
            raise ValueError(f"time must have shape {(actions.shape[0],)}, got {tuple(time.shape)}")
        if time.device != actions.device:
            raise ValueError("time and actions must be on the same device")
        if not time.is_floating_point() or not torch.isfinite(time).all() or ((time < 0) | (time > 1)).any():
            raise ValueError("time must contain finite floating-point values in [0,1]")
        if self.state_tokens:
            if state_tokens is None:
                raise ValueError("state_tokens are required for action-mode flow decoding")
            expected_state = (actions.shape[0], self.state_tokens, self.d_model)
            if state_tokens.shape != expected_state:
                raise ValueError(f"state_tokens must have shape {expected_state}, got {tuple(state_tokens.shape)}")
            if state_cache is not None:
                raise ValueError("state_cache is only valid for bridge or action_shared flow decoding")
        elif state_cache is None:
            raise ValueError("state_cache is required for bridge or action_shared flow decoding")
        if action_pad_mask is not None and action_pad_mask.shape != actions.shape[:2]:
            raise ValueError(
                f"action_pad_mask must have shape {tuple(actions.shape[:2])}, got {tuple(action_pad_mask.shape)}"
            )

    def _valid_action_mask(
        self,
        actions: Tensor,
        action_pad_mask: Tensor | None,
        action_dim_mask: Tensor | None,
    ) -> Tensor:
        batch_size = actions.shape[0]
        if action_pad_mask is None:
            step_valid = torch.ones(actions.shape[:2], dtype=torch.bool, device=actions.device)
        else:
            if action_pad_mask.shape != actions.shape[:2]:
                raise ValueError("action_pad_mask shape does not match actions")
            step_valid = ~action_pad_mask.to(device=actions.device, dtype=torch.bool)
        if action_dim_mask is None:
            dim_valid = torch.ones((batch_size, self.action_dim), dtype=torch.bool, device=actions.device)
        else:
            if action_dim_mask.shape != (batch_size, self.action_dim):
                raise ValueError("action_dim_mask shape does not match actions")
            dim_valid = action_dim_mask.to(device=actions.device, dtype=torch.bool)
        valid = step_valid.unsqueeze(-1) & dim_valid.unsqueeze(1)
        if not valid.any():
            raise ValueError("flow loss requires at least one valid action element")
        return valid
