"""Unit tests for the PatchEmbedding module."""

from __future__ import annotations

import pytest
import torch

from src.models.patch_embedding import PatchEmbedding


@pytest.mark.parametrize("patch_size,expected_patches", [(2, 256), (4, 64), (8, 16)])
@pytest.mark.parametrize("projection_type", ["conv", "linear"])
def test_patch_embedding_output_dimensions(
    patch_size: int, expected_patches: int, projection_type: str
) -> None:
    embed_dim = 128
    module = PatchEmbedding(
        image_size=32,
        patch_size=patch_size,
        in_channels=3,
        embed_dim=embed_dim,
        projection_type=projection_type,
    )
    x = torch.randn(4, 3, 32, 32)
    out = module(x)
    assert out.shape == (4, expected_patches, embed_dim)


def test_patch_embedding_invalid_patch_size_raises() -> None:
    with pytest.raises(ValueError, match="divisible"):
        PatchEmbedding(image_size=32, patch_size=5, embed_dim=64)


def test_patch_embedding_invalid_input_resolution_raises() -> None:
    module = PatchEmbedding(image_size=32, patch_size=4, embed_dim=64)
    with pytest.raises(ValueError, match="spatial size"):
        module(torch.randn(2, 3, 64, 64))
