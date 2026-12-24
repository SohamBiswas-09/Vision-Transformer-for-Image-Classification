"""Experiments 3 & 4: Transformer Encoder Depth (2, 4, 6) and Attention Head Count (2, 4, 8)."""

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


def run_encoder_depth_experiment(
    config_path: str | Path = "configs/experiment_config.yaml",
    epochs_override: int | None = None,
) -> list[dict[str, Any]]:
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    data_cfg = cfg["data"]
    exp_cfg = cfg["encoder_depth_experiment"]
    epochs = int(epochs_override or exp_cfg["epochs"])
    device = get_device(prefer_cuda=True)

    rows: list[dict[str, Any]] = []
    for depth in exp_cfg["depths"]:
        set_seed(seed)
        bundle = get_dataloaders(
            dataset_name=data_cfg["dataset"],
            data_dir=data_cfg["data_dir"],
            batch_size=int(data_cfg["batch_size"]),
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
            patch_size=int(exp_cfg["patch_size"]),
            in_channels=3,
            num_classes=bundle.num_classes,
            embed_dim=int(exp_cfg["embed_dim"]),
            depth=int(depth),
            num_heads=int(exp_cfg["num_heads"]),
            mlp_dim=int(exp_cfg["mlp_dim"]),
            dropout=0.1,
            emb_dropout=0.1,
        )
        t_cfg = TrainingConfig(
            experiment_name=f"ablation_depth_{depth}",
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
            extra_metadata={"depth": int(depth)},
        )
        trainer = Trainer(model=model, config=t_cfg, device=device, class_names=bundle.class_names)
        fit_summary = trainer.fit(bundle.train_loader, bundle.val_loader)
        report = trainer.evaluate_best_on_test(bundle.test_loader, fit_summary)

        rows.append(
            {
                "depth": int(depth),
                "label": f"{depth} layers",
                "best_val_acc": report["training"]["best_val_acc"],
                "test_accuracy": report["test_metrics"]["accuracy"],
                "macro_f1": report["test_metrics"]["macro_f1"],
                "trainable_params": report["parameters"]["trainable_params"],
                "training_time_sec": report["training"]["training_time_sec"],
            }
        )

    save_json({"experiment": "encoder_depth", "results": rows}, "results/metrics/exp_encoder_depth.json")
    pd.DataFrame(rows).to_csv("results/metrics/exp_encoder_depth.csv", index=False)

    plot_ablation_bar(
        labels=[r["label"] for r in rows],
        accuracies=[r["test_accuracy"] for r in rows],
        secondary_values=[r["trainable_params"] / 1e6 for r in rows],
        title="Experiment 3: Effect of Transformer Encoder Depth on CIFAR-10",
        x_label="Encoder Depth",
        secondary_label="Trainable Parameters (M)",
        output_path="results/figures/exp_encoder_depth.png",
    )
    return rows


def run_attention_heads_experiment(
    config_path: str | Path = "configs/experiment_config.yaml",
    epochs_override: int | None = None,
) -> list[dict[str, Any]]:
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    data_cfg = cfg["data"]
    exp_cfg = cfg["attention_heads_experiment"]
    epochs = int(epochs_override or exp_cfg["epochs"])
    device = get_device(prefer_cuda=True)

    rows: list[dict[str, Any]] = []
    for num_heads in exp_cfg["num_heads_list"]:
        set_seed(seed)
        bundle = get_dataloaders(
            dataset_name=data_cfg["dataset"],
            data_dir=data_cfg["data_dir"],
            batch_size=int(data_cfg["batch_size"]),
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
            patch_size=int(exp_cfg["patch_size"]),
            in_channels=3,
            num_classes=bundle.num_classes,
            embed_dim=int(exp_cfg["embed_dim"]),
            depth=int(exp_cfg["depth"]),
            num_heads=int(num_heads),
            mlp_dim=int(exp_cfg["mlp_dim"]),
            dropout=0.1,
            emb_dropout=0.1,
        )
        t_cfg = TrainingConfig(
            experiment_name=f"ablation_heads_{num_heads}",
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
            extra_metadata={"num_heads": int(num_heads), "head_dim": int(exp_cfg["embed_dim"]) // int(num_heads)},
        )
        trainer = Trainer(model=model, config=t_cfg, device=device, class_names=bundle.class_names)
        fit_summary = trainer.fit(bundle.train_loader, bundle.val_loader)
        report = trainer.evaluate_best_on_test(bundle.test_loader, fit_summary)

        rows.append(
            {
                "num_heads": int(num_heads),
                "head_dim": int(exp_cfg["embed_dim"]) // int(num_heads),
                "label": f"{num_heads} heads",
                "best_val_acc": report["training"]["best_val_acc"],
                "test_accuracy": report["test_metrics"]["accuracy"],
                "macro_f1": report["test_metrics"]["macro_f1"],
                "training_time_sec": report["training"]["training_time_sec"],
            }
        )

    save_json({"experiment": "attention_heads", "results": rows}, "results/metrics/exp_attention_heads.json")
    pd.DataFrame(rows).to_csv("results/metrics/exp_attention_heads.csv", index=False)

    plot_ablation_bar(
        labels=[r["label"] for r in rows],
        accuracies=[r["test_accuracy"] for r in rows],
        secondary_values=[r["training_time_sec"] for r in rows],
        title="Experiment 4: Effect of Attention Head Count on CIFAR-10",
        x_label="Number of Attention Heads",
        secondary_label="Training Time (s)",
        output_path="results/figures/exp_attention_heads.png",
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Encoder Depth and Attention Head ablations.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--skip-heads", action="store_true")
    args = parser.parse_args()
    run_encoder_depth_experiment(args.config, epochs_override=args.epochs)
    if not args.skip_heads:
        run_attention_heads_experiment(args.config, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
