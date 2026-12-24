"""Experiment 2: Patch Size Ablation (2x2, 4x4, 8x8) on CIFAR-10."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.dataset import get_dataloaders
from src.models.vit import VisionTransformer
from src.training.trainer import Trainer, TrainingConfig
from src.utils.config import load_config
from src.utils.metrics import save_json
from src.utils.seed import get_device, set_seed
from src.visualization.plots import plot_ablation_bar


def run_patch_size_experiment(
    config_path: str | Path = "configs/experiment_config.yaml",
    epochs_override: int | None = None,
) -> list[dict[str, Any]]:
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    data_cfg = cfg["data"]
    exp_cfg = cfg["patch_size_experiment"]
    epochs = int(epochs_override or exp_cfg["epochs"])
    device = get_device(prefer_cuda=True)

    rows: list[dict[str, Any]] = []
    batch_map = exp_cfg.get("batch_size_by_patch", {})

    for patch_size in exp_cfg["patch_sizes"]:
        set_seed(seed)
        bs = int(batch_map.get(patch_size, batch_map.get(str(patch_size), data_cfg["batch_size"])))
        bundle = get_dataloaders(
            dataset_name=data_cfg["dataset"],
            data_dir=data_cfg["data_dir"],
            batch_size=bs,
            val_split=float(data_cfg["val_split"]),
            num_workers=int(data_cfg["num_workers"]),
            image_size=32,
            augment=True,
            use_color_jitter=True,
            seed=seed,
            download=False,
        )

        model = VisionTransformer(
            image_size=32,
            patch_size=int(patch_size),
            in_channels=3,
            num_classes=bundle.num_classes,
            embed_dim=int(exp_cfg["embed_dim"]),
            depth=int(exp_cfg["depth"]),
            num_heads=int(exp_cfg["num_heads"]),
            mlp_dim=int(exp_cfg["mlp_dim"]),
            dropout=0.1,
            emb_dropout=0.1,
        )
        t_cfg = TrainingConfig(
            experiment_name=f"ablation_patch_{patch_size}x{patch_size}",
            epochs=epochs,
            optimizer="adamw",
            learning_rate=float(exp_cfg["learning_rate"]),
            weight_decay=float(exp_cfg["weight_decay"]),
            scheduler="cosine",
            warmup_epochs=3,
            label_smoothing=0.1,
            early_stopping_patience=8,
            use_amp=True,
            image_size=32,
            extra_metadata={"patch_size": int(patch_size), "num_patches": (32 // int(patch_size)) ** 2},
        )
        trainer = Trainer(model=model, config=t_cfg, device=device, class_names=bundle.class_names)
        fit_summary = trainer.fit(bundle.train_loader, bundle.val_loader)
        report = trainer.evaluate_best_on_test(bundle.test_loader, fit_summary)

        rows.append(
            {
                "patch_size": f"{patch_size}x{patch_size}",
                "num_patches": (32 // int(patch_size)) ** 2,
                "best_val_acc": report["training"]["best_val_acc"],
                "test_accuracy": report["test_metrics"]["accuracy"],
                "macro_f1": report["test_metrics"]["macro_f1"],
                "trainable_params": report["parameters"]["trainable_params"],
                "training_time_sec": report["training"]["training_time_sec"],
                "per_image_latency_ms": report["inference_latency"]["per_image_latency_ms"],
            }
        )

    save_json({"experiment": "patch_size", "results": rows}, "results/metrics/exp_patch_size.json")
    pd.DataFrame(rows).to_csv("results/metrics/exp_patch_size.csv", index=False)

    plot_ablation_bar(
        labels=[r["patch_size"] for r in rows],
        accuracies=[r["test_accuracy"] for r in rows],
        secondary_values=[r["training_time_sec"] for r in rows],
        title="Experiment 2: Effect of Patch Size on CIFAR-10 ViT Performance",
        x_label="Patch Size",
        secondary_label="Training Time (s)",
        output_path="results/figures/exp_patch_size.png",
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Patch Size ablation experiment.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    run_patch_size_experiment(args.config, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
