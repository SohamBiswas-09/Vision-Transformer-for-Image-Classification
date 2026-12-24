"""Unit tests for VisionTransformer, CustomCNN, and Trainer smoke test."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.cnn import CustomCNN
from src.models.vit import VisionTransformer
from src.training.trainer import Trainer, TrainingConfig


def test_vit_forward_shape_and_gradients_cpu() -> None:
    model = VisionTransformer(
        image_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=10,
        embed_dim=128,
        depth=3,
        num_heads=4,
        mlp_dim=256,
        dropout=0.1,
    )
    x = torch.randn(4, 3, 32, 32)
    logits, attn_maps = model.forward_with_attention(x)

    assert logits.shape == (4, 10)
    assert len(attn_maps) == 3
    assert attn_maps[0].shape == (4, 4, 65, 65)

    loss = logits.sum()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Parameter {name} received no gradient"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_vit_and_cnn_cuda_forward_backward() -> None:
    device = torch.device("cuda")
    x = torch.randn(4, 3, 32, 32, device=device)

    vit = VisionTransformer(
        image_size=32, patch_size=4, embed_dim=128, depth=2, num_heads=4, mlp_dim=256
    ).to(device)
    vit_logits = vit(x)
    assert vit_logits.shape == (4, 10)
    vit_logits.sum().backward()

    cnn = CustomCNN(in_channels=3, num_classes=10).to(device)
    cnn_logits = cnn(x)
    assert cnn_logits.shape == (4, 10)
    cnn_logits.sum().backward()


def test_vit_invalid_config_raises() -> None:
    with pytest.raises(ValueError, match="divisible"):
        VisionTransformer(image_size=32, patch_size=4, embed_dim=100, num_heads=6)
    with pytest.raises(ValueError, match="divisible"):
        VisionTransformer(image_size=32, patch_size=6, embed_dim=128, num_heads=4)


def test_trainer_smoke_test_cpu(tmp_path: Path) -> None:
    images = torch.randn(16, 3, 32, 32)
    labels = torch.randint(0, 10, (16,))
    ds = TensorDataset(images, labels)
    loader = DataLoader(ds, batch_size=8)

    model = VisionTransformer(
        image_size=32, patch_size=8, embed_dim=64, depth=2, num_heads=4, mlp_dim=128
    )
    cfg = TrainingConfig(
        experiment_name="smoke_vit",
        epochs=2,
        use_amp=False,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        results_dir=str(tmp_path / "results"),
    )
    trainer = Trainer(
        model=model,
        config=cfg,
        device=torch.device("cpu"),
        class_names=[f"c{i}" for i in range(10)],
    )
    fit_summary = trainer.fit(loader, loader)
    report = trainer.evaluate_best_on_test(loader, fit_summary)

    assert fit_summary["epochs_ran"] == 2
    assert (tmp_path / "checkpoints" / "smoke_vit_best.pt").exists()
    assert (tmp_path / "results" / "metrics" / "smoke_vit_metrics.json").exists()
    assert 0.0 <= report["test_metrics"]["accuracy"] <= 1.0
