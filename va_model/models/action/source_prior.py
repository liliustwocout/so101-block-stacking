"""State/task-conditioned action source with fixed or learned diagonal variance."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class MeanActionSourcePrior(nn.Module):
    """Map pre-bridge state/task tokens to a normalized mean chunk `[B,K,A]`.

    Each token retains its own position in the flattened input. No vision,
    flow time, noisy actions, or future targets enter the prior. A zero output
    initialization starts training at N(0,I).
    """

    def __init__(
        self, d_model: int, state_tokens: int, task_tokens: int,
        hidden_dim: int, action_horizon: int, action_dim: int,
    ) -> None:
        super().__init__()
        self.state_shape = (state_tokens, d_model)
        self.task_shape = (task_tokens, d_model)
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear((state_tokens + task_tokens) * d_model, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_horizon * action_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, state_tokens: Tensor, task_tokens: Tensor) -> Tensor:
        """Predict mean using ordered state tokens and canonical task tokens."""

        if state_tokens.ndim != 3 or state_tokens.shape[1:] != self.state_shape:
            raise ValueError(f"state tokens must have shape [B,{self.state_shape}], got {tuple(state_tokens.shape)}")
        if task_tokens.shape != (state_tokens.shape[0], *self.task_shape):
            raise ValueError(f"task tokens must have shape [B,{self.task_shape}], got {tuple(task_tokens.shape)}")
        condition = torch.cat((state_tokens.flatten(1), task_tokens.flatten(1)), dim=-1)
        return self.net(condition).reshape(state_tokens.shape[0], self.action_horizon, self.action_dim)


class SharedMeanActionSourcePrior(MeanActionSourcePrior):
    """Map state/task tokens to one normalized action mean `[B,A]`.

    The same mean is broadcast over the action horizon by the policy before it
    is combined with Gaussian noise. This tests a chunk-level source prior
    while keeping the flow expert's source interface unchanged.
    """

    def __init__(
        self, d_model: int, state_tokens: int, task_tokens: int,
        hidden_dim: int, action_dim: int,
    ) -> None:
        super().__init__(d_model, state_tokens, task_tokens, hidden_dim, 1, action_dim)

    def forward(self, state_tokens: Tensor, task_tokens: Tensor) -> Tensor:
        """Predict one source mean per action dimension from state and task."""

        return super().forward(state_tokens, task_tokens).squeeze(1)


class GaussianActionSourcePrior(MeanActionSourcePrior):
    """Predict stepwise diagonal-Gaussian `(mu, log_var)`, each `[B,K,A]`.

    Zero initialization gives the standard Gaussian source at step 0.
    """

    def __init__(
        self, d_model: int, state_tokens: int, task_tokens: int,
        hidden_dim: int, action_horizon: int, action_dim: int,
        log_var_min: float = -10.0, log_var_max: float = 5.0,
    ) -> None:
        super().__init__(d_model, state_tokens, task_tokens, hidden_dim, action_horizon, 2 * action_dim)
        self.log_var_min = log_var_min
        self.log_var_max = log_var_max

    def forward(self, state_tokens: Tensor, task_tokens: Tensor) -> tuple[Tensor, Tensor]:
        """Return stepwise source locations and clamped log variances."""

        mu, log_var = super().forward(state_tokens, task_tokens).chunk(2, dim=-1)
        return mu, log_var.clamp(min=self.log_var_min, max=self.log_var_max)


class SharedGaussianActionSourcePrior(GaussianActionSourcePrior):
    """Predict chunk-shared Gaussian parameters `[B,A]` for policy broadcasting."""

    def __init__(
        self, d_model: int, state_tokens: int, task_tokens: int,
        hidden_dim: int, action_dim: int, log_var_min: float = -10.0, log_var_max: float = 5.0,
    ) -> None:
        super().__init__(d_model, state_tokens, task_tokens, hidden_dim, 1, action_dim, log_var_min, log_var_max)

    def forward(self, state_tokens: Tensor, task_tokens: Tensor) -> tuple[Tensor, Tensor]:
        """Return `(mu, log_var)`, each shaped `[B,A]`."""

        mu, log_var = super().forward(state_tokens, task_tokens)
        return mu.squeeze(1), log_var.squeeze(1)


class ChunkAlignmentProjection(nn.Module):
    """Project a flattened action chunk into the InfoNCE embedding space."""

    def __init__(self, action_horizon: int, action_dim: int, hidden_dim: int, embedding_dim: int) -> None:
        super().__init__()
        self.chunk_shape = (action_horizon, action_dim)
        self.net = nn.Sequential(
            nn.Linear(action_horizon * action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, action_chunk: Tensor) -> Tensor:
        """Return L2-normalized embeddings for chunks `[B,H,A]`."""

        if action_chunk.ndim != 3 or action_chunk.shape[1:] != self.chunk_shape:
            raise ValueError(f"action chunk must have shape [B,{self.chunk_shape}], got {tuple(action_chunk.shape)}")
        return F.normalize(self.net(action_chunk.flatten(1)).float(), dim=-1)
