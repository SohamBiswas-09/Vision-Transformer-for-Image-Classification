"""Experiment 5: Impact of Data Augmentation on ViT Generalization on CIFAR-10."""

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


def run_augmentation_experiment(
    config_path: str | Path = "configs/experiment_config.yaml",
    epochs_override: int | None = None,
) -> list[dict[str, Any]]:
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    data_cfg = cfg["data"]
    exp_cfg = cfg["augmentation_experiment"]
    epochs = int(epochs_override or exp_cfg["epochs"])
    device = get_device(prefer_cuda=True)

    policies = [
        ("no_aug", "No Augmentation", False, False),
        ("crop_flip", "RandomCrop + Flip", True, False),
        ("crop_flip_jitter", "Crop + Flip + ColorJitter", True, True),
    ]

    rows: list[dict[str, Any]] = []
    for tag, label, augment, color_jitter in policies:
        set_seed(seed)
        bundle = get_dataloaders(
            dataset_name=data_cfg["dataset"],
            data_dir=data_cfg["data_dir"],
            batch_size=int(data_cfg["batch_size"]),
            val_split=float(data_cfg["val_split"]),
            num_workers=int(data_cfg["num_workers"]),
            image_size=32,
            augment=augment,
            use_color_jitter=color_jitter,
            seed=seed,
            download=False,
        )

        model = VisionTransformer(
            image_size=32,
            patch_size=int(exp_cfg["patch_size"]),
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
            experiment_name=f"ablation_aug_{tag}",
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
            extra_metadata={"policy": label, "augment": augment, "color_jitter": color_jitter},
        )
        trainer = Trainer(model=model, config=t_cfg, device=device, class_names=bundle.class_names)
        fit_summary = trainer.fit(bundle.train_loader, bundle.val_loader)
        report = trainer.evaluate_best_on_test(bundle.test_loader, fit_summary)
        final_train_acc = fit_summary["history"][-1]["train_acc"] if fit_summary["history"] else 0.0

        rows.append(
            {
                "tag": tag,
                "policy": label,
                "final_train_acc": final_train_acc,
                "best_val_acc": report["training"]["best_val_acc"],
                "test_accuracy": report["test_metrics"]["accuracy"],
                "generalization_gap": round(final_train_acc - report["test_metrics"]["accuracy"], 4),
                "macro_f1": report["test_metrics"]["macro_f1"],
                "training_time_sec": report["training"]["training_time_sec"],
            }
        )

    save_json({"experiment": "augmentation", "results": rows}, "results/metrics/exp_augmentation.json")
    pd.DataFrame(rows).to_csv("results/metrics/exp_augmentation.csv", index=False)

    plot_ablation_bar(
        labels=[r["policy"] for r in rows],
        accuracies=[r["test_accuracy"] for r in rows],
        secondary_values=[r["generalization_gap"] * 100 for r in rows],
        title="Experiment 5: Data Augmentation Impact on ViT Generalization",
        x_label="Augmentation Policy",
        secondary_label="Train - Test Gap (%)",
        output_path="results/figures/exp_augmentation.png",
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Data Augmentation ablation experiment.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    run_augmentation_experiment(args.config, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
