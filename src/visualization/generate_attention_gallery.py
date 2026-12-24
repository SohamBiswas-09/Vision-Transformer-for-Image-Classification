"""Generate attention map galleries for correctly and incorrectly classified CIFAR-10 test images."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.data.dataset import CIFAR10_CLASSES, get_dataloaders
from src.models.vit import VisionTransformer
from src.utils.config import load_config
from src.utils.seed import get_device, set_seed
from src.visualization.attention_maps import (
    extract_cls_attention_maps,
    save_headwise_attention_figure,
    save_layer_progression_figure,
)


def generate_attention_visualizations(
    config_path: str | Path = "configs/vit_config.yaml",
    checkpoint_path: str | Path = "checkpoints/vit_scratch_cifar10_best.pt",
    output_dir: str | Path = "results/figures",
    num_correct: int = 3,
    num_incorrect: int = 3,
) -> list[Path]:
    """Generate head-wise and layer-wise attention visualizations on CIFAR-10 test samples."""
    cfg = load_config(config_path)
    set_seed(int(cfg.get("seed", 42)))
    device = get_device(prefer_cuda=True)

    model_cfg = cfg["model"]
    model = VisionTransformer(
        image_size=int(model_cfg["image_size"]),
        patch_size=int(model_cfg["patch_size"]),
        in_channels=int(model_cfg.get("in_channels", 3)),
        num_classes=int(model_cfg["num_classes"]),
        embed_dim=int(model_cfg["embed_dim"]),
        depth=int(model_cfg["depth"]),
        num_heads=int(model_cfg["num_heads"]),
        mlp_dim=int(model_cfg["mlp_dim"]),
        dropout=float(model_cfg.get("dropout", 0.1)),
        emb_dropout=float(model_cfg.get("emb_dropout", 0.1)),
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    bundle = get_dataloaders(
        dataset_name="cifar10",
        data_dir=cfg["data"]["data_dir"],
        batch_size=1,
        val_split=float(cfg["data"]["val_split"]),
        num_workers=0,
        image_size=int(model_cfg["image_size"]),
        augment=False,
        seed=int(cfg.get("seed", 42)),
        download=False,
    )

    correct_samples: list[dict] = []
    incorrect_samples: list[dict] = []

    for image, label in bundle.test_loader:
        true_idx = int(label.item())
        pred_idx, probs, layer_grids = extract_cls_attention_maps(model, image[0], device)
        sample = {
            "image": image[0],
            "true_label": CIFAR10_CLASSES[true_idx],
            "pred_label": CIFAR10_CLASSES[pred_idx],
            "confidence": float(probs[pred_idx]),
            "layer_grids": layer_grids,
        }
        if pred_idx == true_idx and len(correct_samples) < num_correct:
            correct_samples.append(sample)
        elif pred_idx != true_idx and len(incorrect_samples) < num_incorrect:
            incorrect_samples.append(sample)

        if len(correct_samples) >= num_correct and len(incorrect_samples) >= num_incorrect:
            break

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    if correct_samples:
        saved.append(
            save_headwise_attention_figure(
                image_tensor=correct_samples[0]["image"],
                layer_grids=correct_samples[0]["layer_grids"],
                layer_idx=len(correct_samples[0]["layer_grids"]) - 1,
                true_label=correct_samples[0]["true_label"],
                pred_label=correct_samples[0]["pred_label"],
                confidence=correct_samples[0]["confidence"],
                output_path=out_dir / "attention_heads_correct.png",
            )
        )
        saved.append(
            save_layer_progression_figure(
                samples=correct_samples,
                output_path=out_dir / "attention_layers_correct.png",
                title="Custom ViT Layer-wise CLS Attention — Correctly Classified Samples",
            )
        )

    if incorrect_samples:
        saved.append(
            save_headwise_attention_figure(
                image_tensor=incorrect_samples[0]["image"],
                layer_grids=incorrect_samples[0]["layer_grids"],
                layer_idx=len(incorrect_samples[0]["layer_grids"]) - 1,
                true_label=incorrect_samples[0]["true_label"],
                pred_label=incorrect_samples[0]["pred_label"],
                confidence=incorrect_samples[0]["confidence"],
                output_path=out_dir / "attention_heads_incorrect.png",
            )
        )
        saved.append(
            save_layer_progression_figure(
                samples=incorrect_samples,
                output_path=out_dir / "attention_layers_incorrect.png",
                title="Custom ViT Layer-wise CLS Attention — Misclassified Samples",
            )
        )

    print("Saved attention visualizations:", [str(p) for p in saved], flush=True)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ViT attention visualization figures.")
    parser.add_argument("--config", type=Path, default=Path("configs/vit_config.yaml"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/vit_scratch_cifar10_best.pt")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    generate_attention_visualizations(args.config, args.checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
