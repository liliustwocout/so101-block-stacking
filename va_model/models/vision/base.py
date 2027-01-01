"""Abstract visual expert contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch import Tensor, nn


@dataclass(frozen=True)
class VisionFeatures:
    """Visual tokens `[B,L,D]` and a `[B,L]` padding mask where true means padding."""

    tokens: Tensor
    padding_mask: Tensor


class VisionExpert(nn.Module, ABC):
    """Encode a current multi-view observation into bounded visual tokens."""

    @abstractmethod
    def forward(self, images: Tensor, image_mask: Tensor | None = None) -> VisionFeatures:
        """Encode images shaped `[B,V,C,H,W]`."""

        raise NotImplementedError
