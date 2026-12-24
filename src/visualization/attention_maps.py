"""Attention map extraction and visualization for the custom Vision Transformer.

Scientific Note:
    Self-attention weights indicate how the [CLS] token (or patch tokens) linearly
    weight value vectors across patches in a given layer/head. Attention maps are
    useful diagnostic visualizations of spatial focus, but they do not constitute
    strict causal explanations of model predictions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.data.preprocessing import CIFAR10_MEAN, CIFAR10_STD, denormalize_image
from src.models.vit import VisionTransformer


@torch.no_grad()
def extract_cls_attention_maps(
    model: VisionTransformer,
    image_tensor: torch.Tensor,
    device: torch.device,
) -> tuple[int, np.ndarray, list[np.ndarray]]:
    """Run forward_with_attention on a single image (1, C, H, W) or (C, H, W).

    Returns:
        Tuple of:
            - predicted class index
            - class probability vector of shape (num_classes,)
            - list over layers of head-wise CLS-to-patch attention grids,
              each of shape (num_heads, grid_h, grid_w)
    """
    model.eval()
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)

    x = image_tensor.to(device)
    logits, attn_list = model.forward_with_attention(x)
    probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
    pred_idx = int(np.argmax(probs))

    grid_size = model.patch_embed.grid_size
    layer_grids: list[np.ndarray] = []
    for attn in attn_list:
        # attn shape: (1, num_heads, N+1, N+1)
        # CLS token is index 0; patch tokens are indices 1..N
        cls_to_patches = attn[0, :, 0, 1:]  # (num_heads, N)
        cls_grid = cls_to_patches.reshape(-1, grid_size, grid_size).cpu().numpy()
        layer_grids.append(cls_grid)

    return pred_idx, probs, layer_grids


def upsample_attention_map(grid: np.ndarray, target_size: int = 128) -> np.ndarray:
    """Bilinearly upsample a (grid_h, grid_w) attention map and normalize to [0, 1]."""
    t = torch.tensor(grid, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(target_size, target_size), mode="bilinear", align_corners=False)
    arr = up.squeeze().numpy()
    arr_min, arr_max = float(arr.min()), float(arr.max())
    if arr_max > arr_min:
        arr = (arr - arr_min) / (arr_max - arr_min)
    else:
        arr = np.zeros_like(arr)
    return arr


def save_headwise_attention_figure(
    image_tensor: torch.Tensor,
    layer_grids: list[np.ndarray],
    layer_idx: int,
    true_label: str,
    pred_label: str,
    confidence: float,
    output_path: str | Path,
) -> Path:
    """Plot original image, mean CLS attention overlay, and every head's attention map."""
    head_maps = layer_grids[layer_idx]
    num_heads = head_maps.shape[0]
    img_np = denormalize_image(image_tensor.cpu(), CIFAR10_MEAN, CIFAR10_STD).permute(1, 2, 0).numpy()
    mean_map = upsample_attention_map(head_maps.mean(axis=0), target_size=128)

    cols = min(5, num_heads + 2)
    rows = int(np.ceil((num_heads + 2) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.8 * cols, 2.9 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    axes_flat[0].imshow(img_np)
    axes_flat[0].set_title(f"Original\nTrue: {true_label}")
    axes_flat[0].axis("off")

    axes_flat[1].imshow(img_np, extent=(0, 128, 128, 0))
    axes_flat[1].imshow(mean_map, cmap="inferno", alpha=0.55, extent=(0, 128, 128, 0))
    axes_flat[1].set_title(f"Mean Overlay (L{layer_idx + 1})\nPred: {pred_label} ({confidence:.1%})")
    axes_flat[1].axis("off")

    for h in range(num_heads):
        ax = axes_flat[h + 2]
        h_map = upsample_attention_map(head_maps[h], target_size=128)
        ax.imshow(img_np, extent=(0, 128, 128, 0))
        ax.imshow(h_map, cmap="inferno", alpha=0.55, extent=(0, 128, 128, 0))
        ax.set_title(f"Layer {layer_idx + 1} · Head {h + 1}")
        ax.axis("off")

    for idx in range(num_heads + 2, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(
        "Diagnostic CLS-to-Patch Self-Attention (Not a Causal Explanation)",
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_layer_progression_figure(
    samples: Sequence[dict],
    output_path: str | Path,
    title: str = "Layer-wise Mean CLS Attention Maps",
) -> Path:
    """Plot multiple samples across all Transformer layers (original + each layer overlay)."""
    num_samples = len(samples)
    num_layers = len(samples[0]["layer_grids"])
    cols = num_layers + 1

    fig, axes = plt.subplots(num_samples, cols, figsize=(2.4 * cols, 2.5 * num_samples))
    if num_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, sample in enumerate(samples):
        img_np = (
            denormalize_image(sample["image"].cpu(), CIFAR10_MEAN, CIFAR10_STD)
            .permute(1, 2, 0)
            .numpy()
        )
        status = "OK" if sample["true_label"] == sample["pred_label"] else "ERR"
        axes[row_idx, 0].imshow(img_np)
        axes[row_idx, 0].set_title(
            f"[{status}] T:{sample['true_label']}\nP:{sample['pred_label']} ({sample['confidence']:.0%})",
            fontsize=8.5,
        )
        axes[row_idx, 0].axis("off")

        for layer_idx, grid in enumerate(sample["layer_grids"]):
            ax = axes[row_idx, layer_idx + 1]
            amap = upsample_attention_map(grid.mean(axis=0), target_size=128)
            ax.imshow(img_np, extent=(0, 128, 128, 0))
            ax.imshow(amap, cmap="inferno", alpha=0.55, extent=(0, 128, 128, 0))
            if row_idx == 0:
                ax.set_title(f"Layer {layer_idx + 1}", fontsize=9)
            ax.axis("off")

    fig.suptitle(f"{title} (Diagnostic Visualizations)", fontsize=12, y=1.01)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out
