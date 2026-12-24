"""Experiments 1 & 6: Fine-tune Pretrained ViT-B/16 and aggregate CNN vs. ViT comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.dataset import CIFAR10_CLASSES, get_dataloaders
from src.models.pretrained_vit import PretrainedViT
from src.training.trainer import Trainer, TrainingConfig
from src.utils.config import load_config
from src.utils.metrics import save_json
from src.utils.seed import get_device, set_seed
from src.visualization.plots import (
    plot_confusion_matrix,
    plot_model_comparison,
    plot_training_curves,
)


def run_pretrained_vit_finetuning(
    config_path: str | Path = "configs/experiment_config.yaml",
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Fine-tune torchvision ViT-B/16 (IMAGENET1K_V1) on CIFAR-10 resized to 224x224."""
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = get_device(prefer_cuda=True)

    data_cfg = cfg["data"]
    p_cfg = cfg["pretrained_vit_experiment"]
    epochs = int(epochs_override or p_cfg["epochs"])
    freeze_epochs = int(p_cfg.get("freeze_backbone_epochs", 1))

    bundle = get_dataloaders(
        dataset_name=data_cfg["dataset"],
        data_dir=data_cfg["data_dir"],
        batch_size=int(p_cfg["batch_size"]),
        val_split=float(data_cfg["val_split"]),
        num_workers=int(data_cfg["num_workers"]),
        image_size=int(p_cfg["image_size"]),
        augment=True,
        use_color_jitter=False,
        use_imagenet_stats=True,
        seed=seed,
        download=False,
    )

    model = PretrainedViT(
        num_classes=bundle.num_classes,
        pretrained=True,
        freeze_backbone=(freeze_epochs > 0),
        dropout=0.1,
    )

    t_cfg = TrainingConfig(
        experiment_name="pretrained_vit_b16_cifar10",
        epochs=epochs,
        optimizer="adamw",
        learning_rate=float(p_cfg["learning_rate"]),
        weight_decay=float(p_cfg["weight_decay"]),
        scheduler="cosine",
        warmup_epochs=1,
        label_smoothing=0.05,
        early_stopping_patience=4,
        use_amp=True,
        grad_clip_norm=1.0,
        grad_accum_steps=int(p_cfg.get("grad_accum_steps", 4)),
        image_size=int(p_cfg["image_size"]),
        extra_metadata={
            "model_name": p_cfg["model_name"],
            "weight_source": PretrainedViT.WEIGHT_SOURCE,
            "weight_license": PretrainedViT.WEIGHT_LICENSE,
            "freeze_backbone_epochs": freeze_epochs,
            "effective_batch_size": int(p_cfg["batch_size"]) * int(p_cfg.get("grad_accum_steps", 4)),
        },
    )

    trainer = Trainer(model=model, config=t_cfg, device=device, class_names=bundle.class_names)

    def handle_unfreeze(epoch: int, tr: Trainer) -> None:
        if freeze_epochs > 0 and epoch == freeze_epochs + 1:
            print(f"[{t_cfg.experiment_name}] Unfreezing ViT-B/16 backbone at epoch {epoch}.", flush=True)
            tr.model.set_backbone_trainable(True)
            tr.rebuild_optimizer_and_scheduler(remaining_epochs=max(1, epochs - epoch + 1))

    fit_summary = trainer.fit(bundle.train_loader, bundle.val_loader, on_epoch_start=handle_unfreeze)
    report = trainer.evaluate_best_on_test(bundle.test_loader, fit_summary)

    plot_training_curves(
        "results/experiment_logs/pretrained_vit_b16_cifar10_history.csv",
        title="Pretrained ViT-B/16 (Fine-Tuned on CIFAR-10)",
        output_path="results/figures/pretrained_vit_training_curves.png",
    )
    plot_confusion_matrix(
        report["test_metrics"]["confusion_matrix"],
        class_names=CIFAR10_CLASSES,
        title="Pretrained ViT-B/16 — CIFAR-10 Test Confusion Matrix",
        output_path="results/figures/pretrained_vit_confusion_matrix.png",
    )
    return report


def aggregate_model_comparison() -> list[dict[str, Any]]:
    """Load saved metrics for CNN, Custom ViT, and Pretrained ViT and generate comparison table/chart."""
    models_to_compare = [
        ("Custom CNN Baseline", "results/metrics/cnn_baseline_cifar10_metrics.json"),
        ("ResNet-18 (CIFAR-Adapted)", "results/metrics/resnet18_cifar10_metrics.json"),
        ("Custom ViT (From Scratch)", "results/metrics/vit_scratch_cifar10_metrics.json"),
        ("Custom ViT + DropPath/Mixup/CutMix", "results/metrics/vit_regularized_cifar10_metrics.json"),
        ("Pretrained ViT-B/16 (Fine-Tuned)", "results/metrics/pretrained_vit_b16_cifar10_metrics.json"),
    ]

    rows: list[dict[str, Any]] = []
    for display_name, json_path in models_to_compare:
        path = Path(json_path)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        rows.append(
            {
                "model": display_name,
                "test_accuracy": data["test_metrics"]["accuracy"],
                "precision_macro": data["test_metrics"]["precision_macro"],
                "recall_macro": data["test_metrics"]["recall_macro"],
                "macro_f1": data["test_metrics"]["macro_f1"],
                "best_val_acc": data["training"]["best_val_acc"],
                "epochs_ran": data["training"]["epochs_ran"],
                "training_time_sec": data["training"]["training_time_sec"],
                "trainable_params": data["parameters"]["trainable_params"],
                "per_image_latency_ms": data["inference_latency"]["per_image_latency_ms"],
                "checkpoint_size_mb": data["checkpoint_size_mb"],
            }
        )

    if rows:
        save_json({"experiment": "model_comparison", "results": rows}, "results/metrics/model_comparison.json")
        pd.DataFrame(rows).to_csv("results/metrics/model_comparison.csv", index=False)
        plot_model_comparison(rows, output_path="results/figures/model_comparison.png")

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Pretrained ViT and compare models.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    if not args.aggregate_only:
        run_pretrained_vit_finetuning(args.config, epochs_override=args.epochs)
    aggregate_model_comparison()


if __name__ == "__main__":
    main()
