"""Task and robot-state conditioning modules."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class TaskConditioner(nn.Module):
    """Map stable task IDs `[B]` to learned tokens `[B,T,D]`."""

    def __init__(self, num_tasks: int, num_tokens: int, d_model: int) -> None:
        super().__init__()
        self.num_tasks = int(num_tasks)
        self.num_tokens = int(num_tokens)
        self.d_model = int(d_model)
        self.embedding = nn.Embedding(self.num_tasks, self.num_tokens * self.d_model)
        self.norm = nn.LayerNorm(self.d_model)

    def forward(self, task_id: Tensor) -> Tensor:
        """Encode integer task IDs, rejecting unknown or non-integral IDs."""

        if task_id.ndim != 1:
            raise ValueError(f"task_id must have shape [B], got {tuple(task_id.shape)}")
        if task_id.dtype not in {
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        }:
            raise TypeError(f"task_id must use an integer dtype, got {task_id.dtype}")
        if task_id.numel() and ((task_id < 0).any() or (task_id >= self.num_tasks).any()):
            raise ValueError(f"task_id values must be in [0, {self.num_tasks})")
        tokens = self.embedding(task_id.long())
        return self.norm(tokens.reshape(task_id.shape[0], self.num_tokens, self.d_model))


class StateConditioner(nn.Module):
    """Project robot state `[B,S]` to a small token sequence `[B,T,D]`."""

    def __init__(self, state_dim: int, num_tokens: int, d_model: int) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.num_tokens = int(num_tokens)
        self.d_model = int(d_model)
        self.projection = nn.Sequential(
            nn.Linear(self.state_dim, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.num_tokens * self.d_model),
        )
        self.token_embedding = nn.Parameter(torch.zeros(1, self.num_tokens, self.d_model))
        self.norm = nn.LayerNorm(self.d_model)
        nn.init.trunc_normal_(self.token_embedding, std=0.02)

    def forward(self, state: Tensor) -> Tensor:
        """Encode one current robot state per batch element."""

        if state.ndim != 2 or state.shape[1] != self.state_dim:
            raise ValueError(f"state must have shape [B,{self.state_dim}], got {tuple(state.shape)}")
        tokens = self.projection(state).reshape(state.shape[0], self.num_tokens, self.d_model)
        return self.norm(tokens + self.token_embedding)
