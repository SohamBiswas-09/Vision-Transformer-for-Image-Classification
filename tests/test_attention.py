"""Unit tests for MultiHeadSelfAttention and TransformerEncoderBlock."""

from __future__ import annotations

import pytest
import torch

from src.models.attention import MultiHeadSelfAttention
from src.models.transformer_encoder import TransformerEncoderBlock


def test_mhsa_output_and_attention_shapes() -> None:
    mhsa = MultiHeadSelfAttention(embed_dim=128, num_heads=8, attn_dropout=0.0, proj_dropout=0.0)
    x = torch.randn(3, 65, 128)
    out, attn = mhsa(x, return_attention=True)

    assert out.shape == (3, 65, 128)
    assert attn.shape == (3, 8, 65, 65)
    # Softmax rows should sum to 1
    row_sums = attn.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_mhsa_invalid_heads_raises() -> None:
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadSelfAttention(embed_dim=130, num_heads=8)


def test_transformer_encoder_block_forward_and_gradients() -> None:
    block = TransformerEncoderBlock(embed_dim=128, num_heads=4, mlp_dim=256, dropout=0.1)
    x = torch.randn(2, 17, 128, requires_grad=True)
    out, attn = block(x, return_attention=True)

    assert out.shape == (2, 17, 128)
    assert attn.shape == (2, 4, 17, 17)

    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    for name, param in block.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
