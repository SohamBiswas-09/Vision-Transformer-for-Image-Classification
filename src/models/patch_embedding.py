"""Patch Embedding module for Vision Transformer (ViT)."""

from __future__ import annotations

import torch
from torch import nn


class PatchEmbedding(nn.Module):
    """Split an image tensor into non-overlapping patches and project them to embed_dim.

    For an image of size H x W and patch size P x P:
        N = (H / P) * (W / P)
    Each patch of shape (C, P, P) is projected into a D-dimensional vector.

    Supports both a strided Conv2d projection (default, standard in ViT) and an
    explicit unfold + Linear projection, which are mathematically equivalent.
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 256,
        projection_type: str = "conv",
    ) -> None:
        super().__init__()
        if image_size <= 0 or patch_size <= 0:
            raise ValueError(
                f"image_size and patch_size must be positive, got {image_size}, {patch_size}"
            )
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by patch_size ({patch_size})."
            )
        if in_channels <= 0 or embed_dim <= 0:
            raise ValueError(
                f"in_channels and embed_dim must be positive, got {in_channels}, {embed_dim}"
            )
        if projection_type not in {"conv", "linear"}:
            raise ValueError(
                f"projection_type must be 'conv' or 'linear', got {projection_type!r}"
            )

        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.projection_type = projection_type
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.patch_dim = in_channels * patch_size * patch_size

        if projection_type == "conv":
            self.proj: nn.Module = nn.Conv2d(
                in_channels=in_channels,
                out_channels=embed_dim,
                kernel_size=patch_size,
                stride=patch_size,
            )
        else:
            self.proj = nn.Linear(self.patch_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project input images (B, C, H, W) into patch embeddings (B, N, D)."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(x.shape)}")
        _, channels, height, width = x.shape
        if channels != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {channels}")
        if height != self.image_size or width != self.image_size:
            raise ValueError(
                f"Expected spatial size ({self.image_size}, {self.image_size}), "
                f"got ({height}, {width})"
            )

        if self.projection_type == "conv":
            # (B, C, H, W) -> (B, D, H/P, W/P) -> (B, D, N) -> (B, N, D)
            x = self.proj(x)
            x = x.flatten(2).transpose(1, 2)
            return x

        # Explicit patch extraction via unfold + linear projection
        # (B, C, H, W) -> (B, C, H/P, P, W/P, P) -> (B, N, C*P*P) -> (B, N, D)
        b = x.shape[0]
        p = self.patch_size
        patches = x.unfold(2, p, p).unfold(3, p, p)
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
        patches = patches.view(b, self.num_patches, self.patch_dim)
        return self.proj(patches)
