"""Standalone evaluation script for saved model checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.data.dataset import get_dataloaders
from src.training.train import build_model_from_config
from src.training.trainer import Trainer, TrainingConfig
from src.utils.config import load_config
from src.utils.seed import get_device, set_seed


def evaluate_checkpoint(config_path: str | Path, checkpoint_path: str | Path) -> dict:
    """Load a checkpoint and evaluate it on the held-out CIFAR-10 test set."""
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = get_device(prefer_cuda=True)

    data_cfg = config["data"]
    model_cfg = config["model"]
    use_imagenet_stats = model_cfg["type"].lower() == "pretrained_vit"
    image_size = int(data_cfg.get("image_size", 224 if use_imagenet_stats else 32))

    bundle = get_dataloaders(
        dataset_name=str(data_cfg.get("dataset", "cifar10")),
        data_dir=str(data_cfg.get("data_dir", "data")),
        batch_size=int(data_cfg.get("batch_size", 128)),
        val_split=float(data_cfg.get("val_split", 0.1)),
        num_workers=int(data_cfg.get("num_workers", 2)),
        image_size=image_size,
        augment=False,
        use_imagenet_stats=use_imagenet_stats,
        seed=seed,
        download=False,
    )

    model = build_model_from_config(model_cfg)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    trainer = Trainer(
        model=model,
        config=TrainingConfig(
            experiment_name=f"{config['experiment_name']}_eval",
            image_size=image_size,
            use_amp=True,
        ),
        device=device,
        class_names=bundle.class_names,
    )
    metrics = trainer.evaluate_loader(bundle.test_loader)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint on the test set.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint.")
    args = parser.parse_args()

    metrics = evaluate_checkpoint(args.config, args.checkpoint)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
