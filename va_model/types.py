"""Shared tensor contracts for policy training and inference."""

from __future__ import annotations

from dataclasses import dataclass, field

from torch import Tensor


@dataclass
class PolicyBatch:
    """Normalized images `[B,V,C,H,W]` or `[B,N,V,C,H,W]`, state, and targets.

    `image_mask` and `action_dim_mask` use True for valid entries;
    `action_pad_mask` uses True for padding. Dimension masks affect loss only.
    All tensors must be on the same device. ImageNet normalization is external.
    `state_history` is normalized `[B,N,S]`, oldest to current, including
    `state` as its final frame. It always conditions a learned prior; the policy's
    `state_history_routing` chooses whether the action expert also reads history.
    """

    images: Tensor
    state: Tensor
    task_id: Tensor
    image_mask: Tensor | None = None
    actions: Tensor | None = None
    action_pad_mask: Tensor | None = None
    action_dim_mask: Tensor | None = None
    state_history: Tensor | None = None


@dataclass
class PolicyLoss:
    """Optimization loss, detached metrics, and connected weighted loss terms."""

    loss: Tensor
    metrics: dict[str, Tensor] = field(default_factory=dict)
    loss_terms: dict[str, Tensor] = field(default_factory=dict)
