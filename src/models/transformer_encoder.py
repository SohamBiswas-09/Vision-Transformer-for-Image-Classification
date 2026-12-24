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


class DropPath(nn.Module):
    """Stochastic Depth (DropPath) per sample for residual branches."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer Encoder Block (Dosovitskiy et al., 2020).

    Architecture (Pre-Normalization):
        z'_l = DropPath(MHSA(LN(z_{l-1}))) + z_{l-1}
        z_l  = DropPath(MLP(LN(z'_l))) + z'_l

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
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = FeedForward(embed_dim=embed_dim, mlp_dim=mlp_dim, dropout=dropout)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_attention:
            attn_out, attn_weights = self.attn(self.norm1(x), return_attention=True)
            x = x + self.drop_path1(attn_out)
            x = x + self.drop_path2(self.mlp(self.norm2(x)))
            return x, attn_weights

        x = x + self.drop_path1(self.attn(self.norm1(x), return_attention=False))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x
