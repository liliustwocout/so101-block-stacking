"""Construction boundary for the supported ConvNeXt V2 vision backbones."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .config import VisionConfig

if TYPE_CHECKING:
    from .models.vision import VisionExpert

_VISION_EXPERTS = {
    "convnext_v2_atto": "ConvNextV2AttoVisionExpert",
    "convnext_v2_femto": "ConvNextV2FemtoVisionExpert",
}


def build_vision_expert(config: VisionConfig, d_model: int) -> VisionExpert:
    """Construct a visual encoder without introducing backbone branches in the policy."""

    name = _VISION_EXPERTS.get(config.backbone)
    if name is None:
        raise ValueError(f"unsupported vision backbone: {config.backbone!r}")
    from .models import vision

    return getattr(vision, name)(config, d_model)
