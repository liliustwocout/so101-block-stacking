"""ConvNeXt V2 Atto/Femto ImageNet-1K dense visual experts."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from ...config import VisionConfig
from .dense import DenseFeatureVisionExpert


class _GlobalResponseNorm(nn.Module):
    """Use spatial L2 response normalization with FP32 low-precision reductions."""

    def __init__(self, source: nn.Module) -> None:
        super().__init__()
        self.weight = source.weight
        self.bias = source.bias

    def forward(self, hidden_states: Tensor) -> Tensor:
        # Older Transformers releases use a matrix spectral norm here.
        responses = hidden_states.float() if hidden_states.dtype in {torch.float16, torch.bfloat16} else hidden_states
        responses = torch.linalg.vector_norm(responses, ord=2, dim=(1, 2), keepdim=True)
        responses = responses / (responses.mean(dim=-1, keepdim=True) + 1e-6)
        return self.weight * (hidden_states * responses) + self.bias + hidden_states


class ConvNextV2FemtoVisionExpert(DenseFeatureVisionExpert):
    """Encode each camera with the 384-channel ConvNeXt V2 Femto feature map."""

    feature_dim = 384
    hidden_sizes = (48, 96, 192, 384)
    variant = "Femto"

    @classmethod
    def _build_backbone(cls, config: VisionConfig) -> nn.Module:
        """Build this variant or load its local Hugging Face checkpoint."""

        try:
            from transformers import ConvNextV2Config, ConvNextV2Model
        except ImportError as error:
            raise ImportError("ConvNeXt V2 requires the 'vision' extras (transformers>=4.45)") from error
        architecture = {
            "depths": [2, 2, 6, 2],
            "hidden_sizes": list(cls.hidden_sizes),
            "num_channels": 3,
            "image_size": 224,
            "patch_size": 4,
            "num_stages": 4,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-12,
            "drop_path_rate": 0.0,
        }
        if not config.pretrained:
            backbone = ConvNextV2Model(ConvNextV2Config(**architecture))
            return cls._prepare_backbone(backbone)
        if not config.weights_path:
            raise ValueError("vision.weights_path is required when pretrained=true")
        checkpoint = Path(config.weights_path)
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"ConvNeXt V2 {cls.variant} checkpoint directory not found: {checkpoint}")
        backbone, loading_info = ConvNextV2Model.from_pretrained(
            str(checkpoint), local_files_only=True, trust_remote_code=False, output_loading_info=True,
        )
        unexpected = set(loading_info["unexpected_keys"]) - {"classifier.weight", "classifier.bias"}
        if loading_info["missing_keys"] or loading_info["mismatched_keys"] or unexpected:
            raise ValueError(f"incompatible ConvNeXt V2 {cls.variant} weights: {loading_info}")
        for name, expected in architecture.items():
            observed = getattr(backbone.config, name)
            if observed != expected:
                raise ValueError(f"ConvNeXt V2 {cls.variant} {name}: expected {expected}, got {observed}")
        return cls._prepare_backbone(backbone)

    @staticmethod
    def _prepare_backbone(backbone: nn.Module) -> nn.Module:
        """Normalize GRN behavior across Transformers versions without changing checkpoint keys."""

        for stage in backbone.encoder.stages:
            for layer in stage.layers:
                layer.grn = _GlobalResponseNorm(layer.grn)
        # This norm only serves the unused global-pooling classification path.
        backbone.layernorm = nn.Identity()
        return backbone

    def _extract_feature_map(self, images: Tensor) -> Tensor:
        """Return ``[B,feature_dim,Hf,Wf]`` (7x7 at 224px)."""

        return self.backbone(pixel_values=images).last_hidden_state


class ConvNextV2AttoVisionExpert(ConvNextV2FemtoVisionExpert):
    """Encode cameras with the 320-channel Atto variant using the same token contract."""

    feature_dim = 320
    hidden_sizes = (40, 80, 160, 320)
    variant = "Atto"
