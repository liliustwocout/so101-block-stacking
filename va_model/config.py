"""Typed configuration for the vision-action policy."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class VisionConfig:
    """Configure a multi-view visual backbone shared across observation frames."""

    backbone: str = "convnext_v2_atto"
    num_views: int = 3
    tokens_per_view: int = 16
    # Spatial pooling grid.  ``None`` preserves the default square-token
    # contract; a pair such as ``(8, 10)`` supports rectangular feature maps.
    grid_size: tuple[int, int] | None = None
    pretrained: bool = True
    weights_path: str | None = "pretrain/convnext-v2-atto"
    freeze_backbone: bool = False
    dropout: float = 0.1

    def resolved_grid_size(self) -> tuple[int, int]:
        """Return the configured ``(height, width)`` token pooling grid."""

        if self.grid_size is None:
            grid = math.isqrt(self.tokens_per_view)
            if grid * grid != self.tokens_per_view:
                raise ValueError(
                    "vision.grid_size is required when tokens_per_view is not a perfect square"
                )
            return grid, grid
        if len(self.grid_size) != 2:
            raise ValueError(f"vision.grid_size must be (height, width), got {self.grid_size!r}")
        height, width = (int(self.grid_size[0]), int(self.grid_size[1]))
        if height < 1 or width < 1 or height * width != self.tokens_per_view:
            raise ValueError(
                "vision.grid_size must contain positive dimensions whose product equals "
                f"tokens_per_view={self.tokens_per_view}, got {self.grid_size!r}"
            )
        return height, width


@dataclass(frozen=True)
class MoTConfig:
    """Configure the prefix-masked mixture-of-transformers backbone."""

    num_layers: int = 4
    num_heads: int = 8
    dim_feedforward: int = 1024
    dropout: float = 0.1
    state_mode: str = "action"
    time_conditioning: str = "additive"


@dataclass(frozen=True)
class FlowConfig:
    """Configure flow-matching time sampling, loss, and inference integration."""

    num_inference_steps: int = 8
    time_beta_alpha: float = 1.5
    time_beta_beta: float = 1.0
    time_min: float = 0.001
    loss: str = "l1"


@dataclass(frozen=True)
class SourcePriorConfig:
    """Choose a Gaussian source prior and its optional training objectives."""

    mode: str = "gaussian"
    hidden_dim: int = 256
    align_loss_weight: float = 0.1
    nll_loss_weight: float = 1.0
    align_temperature: float = 0.1
    align_hidden_dim: int = 256
    align_embedding_dim: int = 128
    log_var_min: float = -10.0
    log_var_max: float = 5.0


@dataclass(frozen=True)
class PolicyConfig:
    """Configure the complete vision expert and flow action expert policy."""

    d_model: int = 256
    num_tasks: int = 3
    task_tokens: int = 1
    # Keep task IDs in the batch contract while allowing the learned
    # embedding to be disabled on either conditioning path.
    prior_use_task_id: bool = True
    context_use_task_id: bool = True
    state_dim: int = 14
    state_tokens: int = 2
    action_dim: int = 14
    action_horizon: int = 50
    action_prefix: int = 0
    vision: VisionConfig = field(default_factory=VisionConfig)
    mot: MoTConfig = field(default_factory=MoTConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    source_prior: SourcePriorConfig = field(default_factory=SourcePriorConfig)
    n_history: int = 1
    n_vision_history: int = 1
    state_history_routing: str = "mot_and_prior"

    def __post_init__(self) -> None:
        if not isinstance(self.prior_use_task_id, bool) or not isinstance(self.context_use_task_id, bool):
            raise TypeError("prior_use_task_id and context_use_task_id must be booleans")
        if isinstance(self.n_history, bool) or not isinstance(self.n_history, int) or self.n_history < 1:
            raise ValueError("n_history must be a positive integer")
        if self.state_history_routing not in {"prior_only", "mot_and_prior"}:
            raise ValueError("state_history_routing must be 'prior_only' or 'mot_and_prior'")
        positive = {
            "d_model": self.d_model,
            "num_tasks": self.num_tasks,
            "task_tokens": self.task_tokens,
            "state_dim": self.state_dim,
            "state_tokens": self.state_tokens,
            "n_history": self.n_history,
            "n_vision_history": self.n_vision_history,
            "action_dim": self.action_dim,
            "action_horizon": self.action_horizon,
            "vision.num_views": self.vision.num_views,
            "vision.tokens_per_view": self.vision.tokens_per_view,
            "mot.num_layers": self.mot.num_layers,
            "mot.num_heads": self.mot.num_heads,
            "mot.dim_feedforward": self.mot.dim_feedforward,
            "flow.num_inference_steps": self.flow.num_inference_steps,
            "source_prior.hidden_dim": self.source_prior.hidden_dim,
            "source_prior.align_hidden_dim": self.source_prior.align_hidden_dim,
            "source_prior.align_embedding_dim": self.source_prior.align_embedding_dim,
        }
        invalid = {name: value for name, value in positive.items() if value < 1}
        if invalid:
            raise ValueError(f"configuration values must be positive, got {invalid}")
        if self.d_model % self.mot.num_heads != 0:
            raise ValueError("d_model must be divisible by mot.num_heads")
        if self.mot.state_mode not in {"action", "action_shared", "bridge"}:
            raise ValueError("mot.state_mode must be 'action', 'action_shared', or 'bridge'")
        if self.mot.time_conditioning not in {"additive", "adaln_zero"}:
            raise ValueError("mot.time_conditioning must be 'additive' or 'adaln_zero'")
        if self.mot.time_conditioning == "adaln_zero" and self.mot.state_mode == "action":
            raise ValueError("adaln_zero requires bridge or action_shared so state bypasses time modulation")
        if isinstance(self.action_prefix, bool) or not isinstance(self.action_prefix, int):
            raise ValueError("action_prefix must be an integer")
        if not 0 <= self.action_prefix < self.action_horizon:
            raise ValueError("action_prefix must be in [0, action_horizon)")
        if isinstance(self.n_vision_history, bool) or not isinstance(self.n_vision_history, int):
            raise ValueError("n_vision_history must be a positive integer")
        if self.vision.backbone not in {"convnext_v2_femto", "convnext_v2_atto"}:
            raise ValueError(f"unsupported vision backbone: {self.vision.backbone!r}")
        self.vision.resolved_grid_size()
        if self.flow.loss not in {"l1", "mse"}:
            raise ValueError("flow.loss must be 'l1' or 'mse'")
        if self.source_prior.mode not in {"gaussian", "mean", "shared_mean", "leap", "leap_stepwise"}:
            raise ValueError("source_prior.mode must be 'gaussian', 'mean', 'shared_mean', 'leap', or 'leap_stepwise'")
        if self.n_history > 1 and self.source_prior.mode == "gaussian":
            raise ValueError("n_history > 1 requires a learned source prior")
        if self.source_prior.mode != "gaussian" and self.mot.state_mode != "action_shared":
            raise ValueError(
                f"source_prior.mode='{self.source_prior.mode}' requires mot.state_mode='action_shared'"
            )
        if not math.isfinite(self.source_prior.align_loss_weight) or self.source_prior.align_loss_weight < 0:
            raise ValueError("source_prior.align_loss_weight must be finite and nonnegative")
        if not math.isfinite(self.source_prior.nll_loss_weight) or self.source_prior.nll_loss_weight < 0:
            raise ValueError("source_prior.nll_loss_weight must be finite and nonnegative")
        if not math.isfinite(self.source_prior.align_temperature) or self.source_prior.align_temperature <= 0:
            raise ValueError("source_prior.align_temperature must be finite and positive")
        if (
            not math.isfinite(self.source_prior.log_var_min)
            or not math.isfinite(self.source_prior.log_var_max)
            or self.source_prior.log_var_min >= self.source_prior.log_var_max
        ):
            raise ValueError("source_prior.log_var_min/max must be finite and increasing")
        if not 0.0 <= self.flow.time_min < 1.0:
            raise ValueError("flow.time_min must be in [0, 1)")
        if self.flow.time_beta_alpha <= 0 or self.flow.time_beta_beta <= 0:
            raise ValueError("flow beta distribution parameters must be positive")
        for name, value in {"vision.dropout": self.vision.dropout, "mot.dropout": self.mot.dropout}.items():
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1), got {value}")

    def to_dict(self) -> dict[str, Any]:
        """Return a serialization-friendly nested configuration mapping."""

        return asdict(self)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "PolicyConfig":
        """Build and validate a policy configuration from a nested mapping."""

        data = dict(payload.get("model", payload))
        # Configs without an explicit routing field use prior-only history
        # when multi-frame history is present.
        saved_history = data.get("n_history", 1)
        saved_routing = (
            "prior_only"
            if isinstance(saved_history, int) and saved_history > 1 and "n_vision_history" not in data
            else "mot_and_prior"
        )
        vision_data = dict(data.get("vision", {}))
        if vision_data.get("grid_size") is not None:
            vision_data["grid_size"] = tuple(vision_data["grid_size"])
        return cls(
            d_model=int(data.get("d_model", 256)),
            num_tasks=int(data.get("num_tasks", 3)),
            task_tokens=int(data.get("task_tokens", 1)),
            prior_use_task_id=bool(data.get("prior_use_task_id", True)),
            context_use_task_id=bool(data.get("context_use_task_id", True)),
            state_dim=int(data.get("state_dim", 14)),
            state_tokens=int(data.get("state_tokens", 2)),
            n_history=data.get("n_history", 1),
            n_vision_history=data.get("n_vision_history", 1),
            state_history_routing=data.get("state_history_routing", saved_routing),
            action_dim=int(data.get("action_dim", 14)),
            action_horizon=int(data.get("action_horizon", 50)),
            action_prefix=int(data.get("action_prefix", 0)),
            vision=VisionConfig(**vision_data),
            mot=MoTConfig(**dict(data.get("mot", {}))),
            flow=FlowConfig(**dict(data.get("flow", {}))),
            source_prior=SourcePriorConfig(**dict(data.get("source_prior", {}))),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PolicyConfig":
        """Load a policy configuration from a YAML file."""

        with Path(path).open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
        if not isinstance(payload, Mapping):
            raise ValueError(f"configuration must contain a mapping, got {type(payload).__name__}")
        return cls.from_mapping(payload)
