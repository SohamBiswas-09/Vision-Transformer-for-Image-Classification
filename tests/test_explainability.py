"""Unit tests for CNN Grad-CAM, ViT Attention Rollout, DropPath, and Mixup/CutMix."""

from __future__ import annotations

import torch

from src.models.cnn import CustomCNN
from src.models.vit import VisionTransformer
from src.training.trainer import Trainer, TrainingConfig
from src.visualization.explainability import CNNGradCAM, compute_attention_rollout


def test_attention_rollout_shape_and_values() -> None:
    vit = VisionTransformer(
        image_size=32, patch_size=4, embed_dim=64, depth=3, num_heads=4, mlp_dim=128, drop_path_rate=0.1
    )
    vit.eval()
    x = torch.randn(1, 3, 32, 32)
    _, attn_maps = vit.forward_with_attention(x)
    rollout = compute_attention_rollout(attn_maps, head_fusion="mean")
    assert rollout.shape == (8, 8)
    assert rollout.min() >= 0.0
    assert rollout.max() > 0.0


def test_cnn_gradcam_shape_and_range() -> None:
    cnn = CustomCNN(num_classes=10, dropout=0.2)
    target_conv = cnn.features[-1].block[3]
    gradcam = CNNGradCAM(cnn, target_conv)
    try:
        x = torch.randn(3, 32, 32)
        pred_idx, probs, cam = gradcam.compute(x)
        assert 0 <= pred_idx < 10
        assert probs.shape == (10,)
        assert cam.ndim == 2
        assert cam.min() >= 0.0 and cam.max() <= 1.0 + 1e-5
    finally:
        gradcam.remove_hooks()


def test_mixup_cutmix_helper() -> None:
    vit = VisionTransformer(image_size=32, patch_size=8, embed_dim=64, depth=2, num_heads=4, mlp_dim=128)
    cfg = TrainingConfig(experiment_name="mix_test", mixup_alpha=0.2, cutmix_alpha=0.5, use_amp=False)
    trainer = Trainer(vit, cfg, torch.device("cpu"), [f"c{i}" for i in range(10)])
    images = torch.randn(8, 3, 32, 32)
    labels = torch.randint(0, 10, (8,))
    mixed, la, lb, lam = trainer._apply_mixup_cutmix(images, labels)
    assert mixed.shape == images.shape
    assert la.shape == labels.shape and lb.shape == labels.shape
    assert 0.0 <= lam <= 1.0
