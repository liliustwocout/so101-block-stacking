"""Shared adapter for convolutional feature maps and bounded spatial tokens."""

from __future__ import annotations

from abc import abstractmethod

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...config import VisionConfig
from .base import VisionExpert, VisionFeatures


class DenseFeatureVisionExpert(VisionExpert):
    """Pool a convolutional feature map into the configured per-view token grid."""

    feature_dim: int

    def __init__(self, config: VisionConfig, d_model: int) -> None:
        super().__init__()
        self.config = config
        self.d_model = int(d_model)
        self.grid_size = config.resolved_grid_size()
        self.backbone = self._build_backbone(config)
        self.projection = nn.Conv2d(self.feature_dim, self.d_model, kernel_size=1)
        self.spatial_embedding = nn.Parameter(torch.zeros(1, 1, config.tokens_per_view, self.d_model))
        self.view_embedding = nn.Parameter(torch.zeros(1, config.num_views, 1, self.d_model))
        self.output_norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(config.dropout)
        nn.init.trunc_normal_(self.spatial_embedding, std=0.02)
        nn.init.trunc_normal_(self.view_embedding, std=0.02)
        if config.freeze_backbone:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    @classmethod
    @abstractmethod
    def _build_backbone(cls, config: VisionConfig) -> nn.Module:
        """Build the architecture and optionally load its local pretrained weights."""

    @abstractmethod
    def _extract_feature_map(self, images: Tensor) -> Tensor:
        """Return dense features shaped ``[B,feature_dim,Hf,Wf]``."""

    def train(self, mode: bool = True) -> "DenseFeatureVisionExpert":
        """Keep a permanently frozen backbone in evaluation mode."""

        super().train(mode)
        if self.config.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, images: Tensor, image_mask: Tensor | None = None) -> VisionFeatures:
        """Encode ``[B,V,3,H,W]`` into tokens; 224px preserves the pretrained scale."""

        if images.ndim != 5:
            raise ValueError(f"images must have shape [B,V,C,H,W], got {tuple(images.shape)}")
        batch_size, num_views, channels, height, width = images.shape
        if num_views != self.config.num_views:
            raise ValueError(f"expected {self.config.num_views} camera views, got {num_views}")
        if channels != 3 or min(height, width) < 32:
            raise ValueError(f"vision backbone expects [B,V,3,H>=32,W>=32], got {tuple(images.shape)}")
        if image_mask is None:
            image_mask = torch.ones((batch_size, num_views), dtype=torch.bool, device=images.device)
        elif (
            image_mask.shape != (batch_size, num_views)
            or image_mask.dtype != torch.bool
            or image_mask.device != images.device
        ):
            raise ValueError("image_mask must be boolean with shape [B,V] on the image device")
        if not image_mask.any(dim=1).all():
            raise ValueError("each sample must contain at least one valid camera view")

        feature_map = self._extract_feature_map(images.reshape(batch_size * num_views, channels, height, width))
        if feature_map.ndim != 4 or feature_map.shape[:2] != (batch_size * num_views, self.feature_dim):
            raise RuntimeError(
                f"expected [B*V,{self.feature_dim},Hf,Wf] feature map, got {tuple(feature_map.shape)}"
            )
        feature_map = F.adaptive_avg_pool2d(feature_map, self.grid_size)
        tokens = self.projection(feature_map).flatten(2).transpose(1, 2)
        tokens = tokens.reshape(batch_size, num_views, self.config.tokens_per_view, self.d_model)
        tokens = tokens + self.spatial_embedding + self.view_embedding
        token_mask = image_mask.unsqueeze(-1).expand(-1, -1, self.config.tokens_per_view)
        tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        tokens = self.dropout(self.output_norm(tokens)).flatten(1, 2)
        return VisionFeatures(tokens=tokens, padding_mask=~token_mask.flatten(1))
