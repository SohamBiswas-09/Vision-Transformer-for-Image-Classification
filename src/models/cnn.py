"""Custom Convolutional Neural Network baseline and optional ResNet-18 comparison model."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class ConvBlock(nn.Module):
    """Two-layer convolutional block with BatchNorm, ReLU, MaxPool, and spatial Dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomCNN(nn.Module):
    """Custom VGG-style CNN baseline designed for 32x32 RGB image classification.

    Architecture:
        - 3 convolutional stages (64 -> 128 -> 256 channels), each with two 3x3
          Conv-BN-ReLU layers, 2x2 MaxPool, and 2D Dropout.
        - Adaptive average pooling for resolution independence.
        - Fully connected classification head with Dropout and ReLU.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or num_classes <= 1:
            raise ValueError(
                f"Invalid in_channels={in_channels} or num_classes={num_classes}"
            )
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.features = nn.Sequential(
            ConvBlock(in_channels, 64, dropout=dropout * 0.3),
            ConvBlock(64, 128, dropout=dropout * 0.5),
            ConvBlock(128, 256, dropout=dropout * 0.7),
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 2 * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_resnet18_cifar(num_classes: int = 10, pretrained: bool = False) -> nn.Module:
    """Build a CIFAR-adapted ResNet-18 comparison model (3x3 stem, no initial maxpool)."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    if not pretrained:
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
