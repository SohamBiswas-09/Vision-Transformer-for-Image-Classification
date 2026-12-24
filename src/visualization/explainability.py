"""Explainability utilities: ViT Attention Rollout and CNN Grad-CAM comparisons.

Scientific Note:
    Both Attention Rollout (Abnar & Zuidema, 2020) and Grad-CAM (Selvaraju et al., 2017)
    are post-hoc diagnostic visualization methods. They highlight spatial regions
    correlated with internal feature/attention flow, rather than strict causal proofs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.data.dataset import CIFAR10_CLASSES, get_dataloaders
from src.data.preprocessing import CIFAR10_MEAN, CIFAR10_STD, denormalize_image
from src.models.cnn import CustomCNN
from src.models.vit import VisionTransformer
from src.utils.config import load_config
from src.utils.seed import get_device, set_seed
from src.visualization.attention_maps import upsample_attention_map


def compute_attention_rollout(
    attention_maps: Sequence[torch.Tensor],
    head_fusion: str = "mean",
    discard_ratio: float = 0.0,
) -> np.ndarray:
    """Compute Attention Rollout (Abnar & Zuidema, 2020) from per-layer ViT attention maps.

    Args:
        attention_maps: Sequence of tensors, each of shape (1, num_heads, N+1, N+1).
        head_fusion: How to fuse heads per layer ('mean', 'max', or 'min').
        discard_ratio: Optional fraction of lowest non-CLS attention weights to zero out.

    Returns:
        2D numpy array of shape (grid_h, grid_w) containing [CLS]-to-patch rollout scores.
    """
    if not attention_maps:
        raise ValueError("attention_maps must be non-empty.")

    num_tokens = attention_maps[0].shape[-1]
    eye = torch.eye(num_tokens, device=attention_maps[0].device, dtype=torch.float32)
    rollout = eye.clone()

    for attn in attention_maps:
        # attn: (1, H, S, S) -> (H, S, S)
        a = attn[0].float()
        if head_fusion == "mean":
            fused = a.mean(dim=0)
        elif head_fusion == "max":
            fused = a.max(dim=0).values
        elif head_fusion == "min":
            fused = a.min(dim=0).values
        else:
            raise ValueError(f"Unsupported head_fusion={head_fusion!r}")

        if discard_ratio > 0.0:
            flat = fused.view(-1)
            k = int(flat.numel() * discard_ratio)
            if k > 0:
                threshold = torch.topk(flat, k, largest=False).values.max()
                fused = torch.where(fused <= threshold, torch.zeros_like(fused), fused)

        # Account for residual connections: A_hat = 0.5 * A + 0.5 * I
        a_hat = 0.5 * fused + 0.5 * eye
        a_hat = a_hat / a_hat.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        rollout = torch.matmul(a_hat, rollout)

    cls_rollout = rollout[0, 1:].detach().cpu().numpy()
    grid_size = int(round(np.sqrt(cls_rollout.shape[0])))
    return cls_rollout.reshape(grid_size, grid_size)


class CNNGradCAM:
    """Grad-CAM extractor for a target convolutional layer in a PyTorch CNN."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module: nn.Module, _inp, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(self, _module: nn.Module, _grad_in, grad_out) -> None:
        self._gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def compute(
        self,
        image_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[int, np.ndarray, np.ndarray]:
        """Compute Grad-CAM heatmap for a single image tensor (1, C, H, W) or (C, H, W).

        Returns:
            Tuple of (predicted_class_idx, probability_vector, cam_grid).
        """
        self.model.eval()
        device = next(self.model.parameters()).device
        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)
        x = image_tensor.to(device).requires_grad_(True)

        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = torch.softmax(logits[0], dim=-1).detach().cpu().numpy()
        pred_idx = int(np.argmax(probs))
        cls_idx = pred_idx if target_class is None else int(target_class)

        score = logits[0, cls_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        # Global-average pool gradients over spatial dimensions -> channel weights
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam).squeeze().cpu().numpy()
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
        return pred_idx, probs, cam


def generate_gradcam_vs_rollout_figure(
    cnn_checkpoint: str | Path = "checkpoints/cnn_baseline_cifar10_best.pt",
    vit_checkpoint: str | Path = "checkpoints/vit_scratch_cifar10_best.pt",
    output_path: str | Path = "results/figures/explainability_gradcam_vs_rollout.png",
    num_samples: int = 4,
) -> Path:
    """Generate a side-by-side comparison of CNN Grad-CAM vs. ViT Attention & Rollout."""
    set_seed(42)
    device = get_device(prefer_cuda=True)

    cnn_cfg = load_config("configs/cnn_config.yaml")["model"]
    cnn = CustomCNN(num_classes=int(cnn_cfg["num_classes"]), dropout=float(cnn_cfg["dropout"])).to(device)
    cnn.load_state_dict(torch.load(cnn_checkpoint, map_location=device, weights_only=False)["model_state_dict"])
    cnn.eval()

    vit_cfg = load_config("configs/vit_config.yaml")["model"]
    vit = VisionTransformer(
        image_size=int(vit_cfg["image_size"]),
        patch_size=int(vit_cfg["patch_size"]),
        in_channels=int(vit_cfg.get("in_channels", 3)),
        num_classes=int(vit_cfg["num_classes"]),
        embed_dim=int(vit_cfg["embed_dim"]),
        depth=int(vit_cfg["depth"]),
        num_heads=int(vit_cfg["num_heads"]),
        mlp_dim=int(vit_cfg["mlp_dim"]),
        dropout=float(vit_cfg.get("dropout", 0.1)),
        emb_dropout=float(vit_cfg.get("emb_dropout", 0.1)),
    ).to(device)
    vit.load_state_dict(torch.load(vit_checkpoint, map_location=device, weights_only=False)["model_state_dict"])
    vit.eval()

    # Target the final Conv2d layer of CustomCNN (stage 3, second conv)
    target_conv = cnn.features[-1].block[3]
    gradcam = CNNGradCAM(cnn, target_conv)

    bundle = get_dataloaders(
        dataset_name="cifar10",
        data_dir="data",
        batch_size=1,
        num_workers=0,
        augment=False,
        seed=42,
        download=False,
    )

    fig, axes = plt.subplots(num_samples, 4, figsize=(12, 3.0 * num_samples))
    if num_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    seen_classes: set[int] = set()
    row = 0
    try:
        for image, label in bundle.test_loader:
            true_idx = int(label.item())
            if true_idx in seen_classes:
                continue
            seen_classes.add(true_idx)

            img_t = image[0]
            img_np = denormalize_image(img_t, CIFAR10_MEAN, CIFAR10_STD).permute(1, 2, 0).numpy()

            cnn_pred, cnn_probs, cam = gradcam.compute(img_t)
            cam_up = upsample_attention_map(cam, target_size=128)

            with torch.no_grad():
                vit_logits, attn_maps = vit.forward_with_attention(img_t.unsqueeze(0).to(device))
                vit_probs = torch.softmax(vit_logits[0], dim=-1).cpu().numpy()
                vit_pred = int(np.argmax(vit_probs))
                last_cls = attn_maps[-1][0, :, 0, 1:].mean(dim=0).cpu().numpy()
                grid_sz = vit.patch_embed.grid_size
                last_up = upsample_attention_map(last_cls.reshape(grid_sz, grid_sz), target_size=128)
                rollout_grid = compute_attention_rollout(attn_maps, head_fusion="mean")
                rollout_up = upsample_attention_map(rollout_grid, target_size=128)

            axes[row, 0].imshow(img_np)
            axes[row, 0].set_title(f"Original\nTrue: {CIFAR10_CLASSES[true_idx]}", fontsize=9)
            axes[row, 0].axis("off")

            axes[row, 1].imshow(img_np, extent=(0, 128, 128, 0))
            axes[row, 1].imshow(cam_up, cmap="jet", alpha=0.5, extent=(0, 128, 128, 0))
            axes[row, 1].set_title(
                f"CNN Grad-CAM\nPred: {CIFAR10_CLASSES[cnn_pred]} ({cnn_probs[cnn_pred]:.0%})",
                fontsize=9,
            )
            axes[row, 1].axis("off")

            axes[row, 2].imshow(img_np, extent=(0, 128, 128, 0))
            axes[row, 2].imshow(last_up, cmap="inferno", alpha=0.55, extent=(0, 128, 128, 0))
            axes[row, 2].set_title(
                f"ViT Last-Layer Attn\nPred: {CIFAR10_CLASSES[vit_pred]} ({vit_probs[vit_pred]:.0%})",
                fontsize=9,
            )
            axes[row, 2].axis("off")

            axes[row, 3].imshow(img_np, extent=(0, 128, 128, 0))
            axes[row, 3].imshow(rollout_up, cmap="inferno", alpha=0.55, extent=(0, 128, 128, 0))
            axes[row, 3].set_title("ViT Attention Rollout\n(All Layers Combined)", fontsize=9)
            axes[row, 3].axis("off")

            row += 1
            if row >= num_samples:
                break
    finally:
        gradcam.remove_hooks()

    fig.suptitle(
        "CNN Grad-CAM vs. ViT Attention Rollout (Diagnostic Visualizations — Not Causal Proofs)",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved explainability comparison to {out}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CNN Grad-CAM vs ViT Rollout figure.")
    parser.add_argument("--num-samples", type=int, default=4)
    args = parser.parse_args()
    generate_gradcam_vs_rollout_figure(num_samples=args.num_samples)


if __name__ == "__main__":
    main()
