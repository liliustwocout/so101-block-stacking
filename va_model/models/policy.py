"""Top-level task-conditioned vision-action policy."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..config import PolicyConfig
from ..registry import build_vision_expert
from ..types import PolicyBatch, PolicyLoss
from .action import FlowMatchingActionExpert
from .action.source_prior import (
    ChunkAlignmentProjection,
    GaussianActionSourcePrior,
    MeanActionSourcePrior,
    SharedGaussianActionSourcePrior,
    SharedMeanActionSourcePrior,
)
from .conditioning import StateConditioner, TaskConditioner
from .fusion import MoTContextCache, PrefixMoT


class VisionActionPolicy(nn.Module):
    """Combine visual context with a prefix-masked MoT flow action expert."""

    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.config = config
        self.vision_expert = build_vision_expert(config.vision, config.d_model)
        self.task_conditioner = (
            TaskConditioner(config.num_tasks, config.task_tokens, config.d_model)
            if config.prior_use_task_id or config.context_use_task_id else None
        )
        self.state_conditioner = StateConditioner(config.state_dim, config.state_tokens, config.d_model)
        if config.n_history > 1 and config.state_history_routing == "mot_and_prior":
            self.state_history_position = nn.Parameter(torch.zeros(1, config.n_history, 1, config.d_model))
            nn.init.trunc_normal_(self.state_history_position, std=0.02)
        else:
            self.register_parameter("state_history_position", None)
        if config.n_vision_history > 1:
            self.vision_history_position = nn.Parameter(
                torch.zeros(1, config.n_vision_history, 1, config.d_model)
            )
            nn.init.trunc_normal_(self.vision_history_position, std=0.02)
        else:
            self.register_parameter("vision_history_position", None)
        fusion = PrefixMoT(config.d_model, config.mot)
        uses_state_cache = config.mot.state_mode in {"bridge", "action_shared"}
        mot_history = config.n_history if config.state_history_routing == "mot_and_prior" else 1
        self.action_expert = FlowMatchingActionExpert(
            d_model=config.d_model,
            action_dim=config.action_dim,
            action_horizon=config.action_horizon,
            state_tokens=0 if uses_state_cache else config.state_tokens * mot_history,
            backbone=fusion,
            config=config.flow,
        )
        if config.source_prior.mode == "mean":
            self.source_prior = MeanActionSourcePrior(
                config.d_model, config.state_tokens * config.n_history,
                config.task_tokens if config.prior_use_task_id else 0,
                config.source_prior.hidden_dim, config.action_horizon, config.action_dim,
            )
        elif config.source_prior.mode == "shared_mean":
            self.source_prior = SharedMeanActionSourcePrior(
                config.d_model, config.state_tokens * config.n_history,
                config.task_tokens if config.prior_use_task_id else 0,
                config.source_prior.hidden_dim, config.action_dim,
            )
        elif config.source_prior.mode == "leap":
            self.source_prior = SharedGaussianActionSourcePrior(
                config.d_model, config.state_tokens * config.n_history,
                config.task_tokens if config.prior_use_task_id else 0,
                config.source_prior.hidden_dim, config.action_dim,
                config.source_prior.log_var_min, config.source_prior.log_var_max,
            )
        elif config.source_prior.mode == "leap_stepwise":
            self.source_prior = GaussianActionSourcePrior(
                config.d_model, config.state_tokens * config.n_history,
                config.task_tokens if config.prior_use_task_id else 0,
                config.source_prior.hidden_dim, config.action_horizon, config.action_dim,
                config.source_prior.log_var_min, config.source_prior.log_var_max,
            )
        else:
            self.source_prior = None
        if config.source_prior.mode in {"leap", "leap_stepwise"}:
            self.align_source_proj = ChunkAlignmentProjection(
                config.action_horizon, config.action_dim,
                config.source_prior.align_hidden_dim, config.source_prior.align_embedding_dim,
            )
            self.align_action_proj = ChunkAlignmentProjection(
                config.action_horizon, config.action_dim,
                config.source_prior.align_hidden_dim, config.source_prior.align_embedding_dim,
            )
        else:
            self.align_source_proj = None
            self.align_action_proj = None

    @property
    def fusion(self) -> PrefixMoT:
        """Expose the uniquely registered fusion backbone."""

        return self.action_expert.backbone

    def encode_context(self, images: Tensor, task_id: Tensor, image_mask: Tensor | None = None) -> MoTContextCache:
        """Encode visual history and task prefix once for reuse across flow integration."""

        if images.ndim == 5:
            images = images.unsqueeze(1)
        batch_size, history, views, channels, height, width = images.shape
        if history != self.config.n_vision_history:
            raise ValueError(f"expected {self.config.n_vision_history} image frames, got {history}")
        if image_mask is None:
            image_mask = torch.ones((batch_size, history, views), dtype=torch.bool, device=images.device)
        elif history == 1 and image_mask.shape == (batch_size, views):
            image_mask = image_mask[:, None]
        elif image_mask.shape != (batch_size, history, views):
            raise ValueError(f"image_mask must have shape {(batch_size, history, views)}")
        features = self.vision_expert(
            images.reshape(batch_size * history, views, channels, height, width),
            image_mask.reshape(batch_size * history, views),
        )
        tokens_per_frame = features.tokens.shape[1]
        visual_tokens = features.tokens.reshape(batch_size, history, tokens_per_frame, self.config.d_model)
        if self.vision_history_position is not None:
            visual_tokens = visual_tokens + self.vision_history_position[:, :history]
        visual_tokens = visual_tokens.reshape(batch_size, history * tokens_per_frame, self.config.d_model)
        visual_padding = features.padding_mask.reshape(batch_size, history * tokens_per_frame)
        if task_id.shape != (images.shape[0],):
            raise ValueError("task_id and image batch sizes must match")
        if self.config.context_use_task_id:
            assert self.task_conditioner is not None
            task_tokens = self.task_conditioner(task_id.to(device=images.device))
        else:
            task_tokens = visual_tokens.new_empty((batch_size, 0, self.config.d_model))
        tokens = torch.cat((visual_tokens, task_tokens), dim=1)
        task_padding = torch.zeros(
            (images.shape[0], task_tokens.shape[1]), dtype=torch.bool, device=images.device
        )
        padding_mask = torch.cat((visual_padding, task_padding), dim=1)
        return self.fusion.encode_context(tokens, padding_mask)

    def forward(self, batch: PolicyBatch, noise: Tensor | None = None, time: Tensor | None = None) -> PolicyLoss:
        """Compute the conditional flow-matching training loss for a canonical batch."""

        self._validate_batch(batch, require_actions=True)
        assert batch.actions is not None
        context = self.encode_context(batch.images, batch.task_id, batch.image_mask)
        state_tokens, source_state_tokens = self._state_token_paths(batch)
        state_cache = (
            self.fusion.encode_state(state_tokens, context)
            if self.config.mot.state_mode in {"bridge", "action_shared"}
            else None
        )
        source_mean, source_log_var = self._source_distribution(source_state_tokens, batch.task_id)
        return self.action_expert.training_loss(
            actions=batch.actions,
            state_tokens=None if state_cache is not None else state_tokens,
            context=context,
            action_pad_mask=batch.action_pad_mask,
            action_dim_mask=batch.action_dim_mask,
            noise=noise,
            time=time,
            state_cache=state_cache,
            source_mean=source_mean,
            source_log_var=source_log_var,
            align_loss_weight=self.config.source_prior.align_loss_weight,
            nll_loss_weight=self.config.source_prior.nll_loss_weight,
            align_temperature=self.config.source_prior.align_temperature,
            align_source_proj=self.align_source_proj,
            align_action_proj=self.align_action_proj,
            source_log_var_bounds=(self.config.source_prior.log_var_min, self.config.source_prior.log_var_max),
        )

    @torch.no_grad()
    def sample_actions(
        self,
        batch: PolicyBatch,
        noise: Tensor | None = None,
        num_steps: int | None = None,
    ) -> Tensor:
        """Generate `[B,H,A]` actions; optional noise is unit-Gaussian epsilon."""

        self._validate_batch(batch, require_actions=False)
        context = self.encode_context(batch.images, batch.task_id, batch.image_mask)
        state_tokens, source_state_tokens = self._state_token_paths(batch)
        state_cache = (
            self.fusion.encode_state(state_tokens, context)
            if self.config.mot.state_mode in {"bridge", "action_shared"}
            else None
        )
        source_mean, source_log_var = self._source_distribution(source_state_tokens, batch.task_id)
        return self.action_expert.sample(
            None if state_cache is not None else state_tokens,
            context,
            noise=noise,
            num_steps=num_steps,
            state_cache=state_cache,
            source_mean=source_mean,
            source_log_var=source_log_var,
        )

    def _source_mean(self, state_tokens: Tensor, task_id: Tensor) -> Tensor | None:
        """Predict a source mean before state has attended visual context."""

        return self._source_distribution(state_tokens, task_id)[0]

    def _state_token_paths(self, batch: PolicyBatch) -> tuple[Tensor, Tensor]:
        """Return MoT and prior tokens; prior-only history never enters the state cache."""

        history = batch.state[:, None, :] if batch.state_history is None else batch.state_history
        encoded = self.state_conditioner(history.reshape(-1, self.config.state_dim))
        encoded = encoded.reshape(
            batch.state.shape[0], self.config.n_history, self.config.state_tokens, self.config.d_model
        )
        if self.state_history_position is not None:
            encoded = encoded + self.state_history_position[:, :self.config.n_history]
        prior_tokens = encoded.reshape(
            batch.state.shape[0], self.config.n_history * self.config.state_tokens, self.config.d_model
        )
        mot_tokens = encoded[:, -1] if self.config.state_history_routing == "prior_only" else prior_tokens
        return mot_tokens, prior_tokens

    def _source_distribution(self, state_tokens: Tensor, task_id: Tensor) -> tuple[Tensor | None, Tensor | None]:
        """Return horizon-shaped source mean and log variance for flow matching."""

        if self.source_prior is None:
            return None, None
        if self.config.prior_use_task_id:
            assert self.task_conditioner is not None
            condition = self.task_conditioner(task_id)
        else:
            condition = state_tokens.new_empty((state_tokens.shape[0], 0, self.config.d_model))
        if self.config.source_prior.mode == "leap":
            source_mean, source_log_var = self.source_prior(state_tokens, condition)
            return (
                source_mean[:, None, :].expand(-1, self.config.action_horizon, -1),
                source_log_var[:, None, :].expand(-1, self.config.action_horizon, -1),
            )
        if self.config.source_prior.mode == "leap_stepwise":
            return self.source_prior(state_tokens, condition)
        source_mean = self.source_prior(state_tokens, condition)
        if self.config.source_prior.mode == "shared_mean":
            source_mean = source_mean[:, None, :].expand(-1, self.config.action_horizon, -1)
        return source_mean, None

    def parameter_counts(self) -> dict[str, int]:
        """Return total and trainable parameter counts for profiling."""

        return {
            "total": sum(parameter.numel() for parameter in self.parameters()),
            "trainable": sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad),
        }

    def _validate_batch(self, batch: PolicyBatch, require_actions: bool) -> None:
        expected_image_ndim = 5 if self.config.n_vision_history == 1 else 6
        if batch.images.ndim != expected_image_ndim:
            raise ValueError(
                f"images must have {expected_image_ndim} dimensions for n_vision_history="
                f"{self.config.n_vision_history}, got {tuple(batch.images.shape)}"
            )
        batch_size = batch.images.shape[0]
        if batch_size < 1:
            raise ValueError("batch must contain at least one sample")
        for name in ("images", "state", "actions", "state_history"):
            value = getattr(batch, name)
            if value is not None and not value.is_floating_point():
                raise TypeError(f"{name} must be floating point, got {value.dtype}")
        for name, shape in (
            ("image_mask", (batch_size, self.config.vision.num_views)
             if self.config.n_vision_history == 1 else
             (batch_size, self.config.n_vision_history, self.config.vision.num_views)),
            ("action_pad_mask", (batch_size, self.config.action_horizon)),
            ("action_dim_mask", (batch_size, self.config.action_dim)),
        ):
            mask = getattr(batch, name)
            if mask is not None:
                if mask.shape != shape or mask.dtype != torch.bool or mask.device != batch.images.device:
                    raise ValueError(f"{name} must be boolean with shape {shape} on {batch.images.device}")
        if batch.state.shape != (batch_size, self.config.state_dim):
            raise ValueError(
                f"state must have shape {(batch_size, self.config.state_dim)}, got {tuple(batch.state.shape)}"
            )
        if batch.state_history is None and self.config.n_history > 1:
            raise ValueError("state_history is required when n_history > 1")
        if batch.state_history is not None:
            expected = (batch_size, self.config.n_history, self.config.state_dim)
            if batch.state_history.shape != expected:
                raise ValueError(f"state_history must have shape {expected}, got {tuple(batch.state_history.shape)}")
            if batch.state_history.device != batch.images.device:
                raise ValueError("state_history and observations must be on the same device")
            if batch.state_history.dtype != batch.state.dtype:
                raise TypeError("state_history and state must have the same floating point dtype")
            if not torch.equal(batch.state_history[:, -1], batch.state):
                raise ValueError("the last frame of state_history must equal the current state")
        if batch.task_id.shape != (batch_size,):
            raise ValueError(f"task_id must have shape {(batch_size,)}, got {tuple(batch.task_id.shape)}")
        if batch.state.device != batch.images.device or batch.task_id.device != batch.images.device:
            raise ValueError("images, state, and task_id must be on the same device")
        if require_actions and batch.actions is None:
            raise ValueError("actions are required during training")
        if batch.actions is not None:
            expected = (batch_size, self.config.action_horizon, self.config.action_dim)
            if batch.actions.shape != expected:
                raise ValueError(f"actions must have shape {expected}, got {tuple(batch.actions.shape)}")
            if batch.actions.device != batch.images.device:
                raise ValueError("actions and observations must be on the same device")
