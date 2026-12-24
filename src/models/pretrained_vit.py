"""Pretrained Vision Transformer (Torchvision ViT-B/16) fine-tuning wrapper.

Weight Source & License:
    - Model: torchvision.models.vit_b_16
    - Weights: ViT_B_16_Weights.IMAGENET1K_V1 (pretrained on ImageNet-1K by Torchvision)
    - License: BSD-3-Clause (PyTorch / Torchvision)
    - Clearly distinct from the custom VisionTransformer implemented from scratch in src/models/vit.py.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class PretrainedViT(nn.Module):
    """Torchvision ViT-B/16 fine-tuning wrapper with head replacement and freezing controls."""

    WEIGHT_SOURCE = "torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1"
    WEIGHT_LICENSE = "BSD-3-Clause (PyTorch/Torchvision)"

    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.vit_b_16(weights=weights)

        in_features = self.backbone.heads.head.in_features
        self.backbone.heads = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

        if freeze_backbone:
            self.set_backbone_trainable(False)

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze all layers except the replacement classification head."""
        for name, param in self.backbone.named_parameters():
            if name.startswith("heads"):
                param.requires_grad = True
            else:
                param.requires_grad = trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
