"""Pre-Normalization Transformer Encoder Block implemented from scratch in PyTorch."""

from __future__ import annotations

import torch
from torch import nn

from src.models.attention import MultiHeadSelfAttention


class FeedForward(nn.Module):
    """Position-wise two-layer MLP with GELU activation and dropout."""

    def __init__(
        self,
        embed_dim: int,
        mlp_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer Encoder Block (Dosovitskiy et al., 2020).

    Architecture (Pre-Normalization):
        z'_l = MHSA(LN(z_{l-1})) + z_{l-1}
        z_l  = MLP(LN(z'_l)) + z'_l

    Pre-LN stabilizes gradients when training Vision Transformers from scratch
    without requiring deep warmup schedules.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        mlp_dim: int = 512,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = FeedForward(embed_dim=embed_dim, mlp_dim=mlp_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_attention:
            attn_out, attn_weights = self.attn(self.norm1(x), return_attention=True)
            x = x + attn_out
            x = x + self.mlp(self.norm2(x))
            return x, attn_weights

        x = x + self.attn(self.norm1(x), return_attention=False)
        x = x + self.mlp(self.norm2(x))
        return x
