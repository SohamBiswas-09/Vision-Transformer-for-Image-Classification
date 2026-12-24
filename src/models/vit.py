"""Vision Transformer (ViT) architecture implemented from scratch in PyTorch."""

from __future__ import annotations

import torch
from torch import nn

from src.models.patch_embedding import PatchEmbedding
from src.models.transformer_encoder import TransformerEncoderBlock


class VisionTransformer(nn.Module):
    """Vision Transformer for image classification (Dosovitskiy et al., ICLR 2021).

    Pipeline:
        1. Split image (B, C, H, W) into N non-overlapping patches and project to D.
        2. Prepend learnable [CLS] token -> sequence length N + 1.
        3. Add learnable 1D positional embeddings of shape (1, N + 1, D) + dropout.
        4. Pass through L Pre-LN Transformer Encoder blocks.
        5. Apply final LayerNorm to the [CLS] token representation and classify.
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_dim: int = 512,
        dropout: float = 0.1,
        emb_dropout: float = 0.1,
        attn_dropout: float = 0.0,
        drop_path_rate: float = 0.0,
        projection_type: str = "conv",
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by patch_size ({patch_size})."
            )
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
        if depth <= 0 or mlp_dim <= 0 or num_classes <= 1:
            raise ValueError(
                f"depth ({depth}), mlp_dim ({mlp_dim}), and num_classes ({num_classes}) must be valid."
            )

        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.num_classes = num_classes

        self.patch_embed = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            projection_type=projection_type,
        )
        num_patches = self.patch_embed.num_patches

        # Learnable [CLS] token and 1D positional embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=emb_dropout)

        dpr = [x.item() for x in torch.linspace(0.0, drop_path_rate, depth)]
        self.encoder_blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    drop_path=dpr[i],
                )
                for i in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning class logits of shape (B, num_classes)."""
        bsz = x.shape[0]
        tokens = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat((cls_tokens, tokens), dim=1)
        x = self.pos_drop(x + self.pos_embed)

        for block in self.encoder_blocks:
            x = block(x, return_attention=False)

        cls_repr = self.norm(x[:, 0])
        return self.head(cls_repr)

    def forward_with_attention(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass returning (logits, list_of_layer_attention_weights).

        Each element in the attention list has shape (B, num_heads, N+1, N+1).
        """
        bsz = x.shape[0]
        tokens = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat((cls_tokens, tokens), dim=1)
        x = self.pos_drop(x + self.pos_embed)

        attention_maps: list[torch.Tensor] = []
        for block in self.encoder_blocks:
            x, attn_weights = block(x, return_attention=True)
            attention_maps.append(attn_weights)

        cls_repr = self.norm(x[:, 0])
        logits = self.head(cls_repr)
        return logits, attention_maps
