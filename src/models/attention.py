"""Multi-Head Self-Attention (MHSA) implemented from scratch in PyTorch."""

from __future__ import annotations

import math

import torch
from torch import nn


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention with explicit Q, K, V projections and scaled dot-product attention.

    Computes:
        Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V
    in float32 for softmax numerical stability under mixed-precision training.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.1,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        if embed_dim <= 0 or num_heads <= 0:
            raise ValueError(
                f"embed_dim and num_heads must be positive, got {embed_dim}, {num_heads}"
            )
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Apply multi-head self-attention to a sequence tensor (B, S, D).

        Args:
            x: Input sequence of shape (batch_size, seq_len, embed_dim).
            return_attention: If True, also return attention weights of shape
                (batch_size, num_heads, seq_len, seq_len).

        Returns:
            Output tensor of shape (B, S, D), or (output, attn_weights) if return_attention=True.
        """
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, S, D), got shape {tuple(x.shape)}")

        bsz, seq_len, dim = x.shape
        if dim != self.embed_dim:
            raise ValueError(f"Expected embed_dim={self.embed_dim}, got {dim}")

        # Project and split into heads: (B, S, D) -> (B, H, S, d_k)
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention with float32 softmax for numerical stability
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_weights = torch.softmax(attn_scores.float(), dim=-1).to(dtype=q.dtype)
        attn_probs = self.attn_drop(attn_weights)

        # Weighted sum of values: (B, H, S, S) @ (B, H, S, d_k) -> (B, H, S, d_k)
        context = torch.matmul(attn_probs, v)
        # Recombine heads: (B, H, S, d_k) -> (B, S, D)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, dim)

        out = self.proj_drop(self.out_proj(context))
        if return_attention:
            return out, attn_weights
        return out
