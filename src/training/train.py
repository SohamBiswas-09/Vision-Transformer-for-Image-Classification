"""CLI training entry point for CNN, custom ViT, ResNet-18, and Pretrained ViT."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.data.dataset import get_dataloaders
from src.models.cnn import CustomCNN, build_resnet18_cifar
from src.models.pretrained_vit import PretrainedViT
from src.models.vit import VisionTransformer
from src.training.trainer import Trainer, TrainingConfig
from src.utils.config import load_config
from src.utils.seed import get_device, set_seed


def build_model_from_config(model_cfg: dict[str, Any]):
    """Instantiate a model architecture from a YAML model configuration block."""
    model_type = model_cfg["type"].lower()
    if model_type == "cnn":
        return CustomCNN(
            in_channels=int(model_cfg.get("in_channels", 3)),
            num_classes=int(model_cfg.get("num_classes", 10)),
            dropout=float(model_cfg.get("dropout", 0.3)),
        )
    if model_type == "resnet18":
        return build_resnet18_cifar(
            num_classes=int(model_cfg.get("num_classes", 10)),
            pretrained=bool(model_cfg.get("pretrained", False)),
        )
    if model_type == "vit":
        return VisionTransformer(
            image_size=int(model_cfg.get("image_size", 32)),
            patch_size=int(model_cfg.get("patch_size", 4)),
            in_channels=int(model_cfg.get("in_channels", 3)),
            num_classes=int(model_cfg.get("num_classes", 10)),
            embed_dim=int(model_cfg.get("embed_dim", 256)),
            depth=int(model_cfg.get("depth", 6)),
            num_heads=int(model_cfg.get("num_heads", 8)),
            mlp_dim=int(model_cfg.get("mlp_dim", 512)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            emb_dropout=float(model_cfg.get("emb_dropout", 0.1)),
            attn_dropout=float(model_cfg.get("attn_dropout", 0.0)),
            drop_path_rate=float(model_cfg.get("drop_path_rate", 0.0)),
            projection_type=str(model_cfg.get("projection_type", "conv")),
        )
    if model_type == "pretrained_vit":
        return PretrainedViT(
            num_classes=int(model_cfg.get("num_classes", 10)),
            pretrained=bool(model_cfg.get("pretrained", True)),
            freeze_backbone=bool(model_cfg.get("freeze_backbone", False)),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    raise ValueError(f"Unsupported model type: {model_type!r}")


def run_training_from_config(
    config: dict[str, Any],
    download: bool = False,
) -> dict[str, Any]:
    """Execute a complete train -> validate -> test pipeline from a config dictionary."""
    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = get_device(prefer_cuda=True)

    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    use_imagenet_stats = model_cfg["type"].lower() == "pretrained_vit"
    image_size = int(data_cfg.get("image_size", 224 if use_imagenet_stats else 32))

    bundle = get_dataloaders(
        dataset_name=str(data_cfg.get("dataset", "cifar10")),
        data_dir=str(data_cfg.get("data_dir", "data")),
        batch_size=int(data_cfg.get("batch_size", 128)),
        val_split=float(data_cfg.get("val_split", 0.1)),
        num_workers=int(data_cfg.get("num_workers", 2)),
        image_size=image_size,
        augment=bool(data_cfg.get("augment", True)),
        use_color_jitter=bool(data_cfg.get("use_color_jitter", False)),
        use_rotation=bool(data_cfg.get("use_rotation", False)),
        use_imagenet_stats=use_imagenet_stats,
        seed=seed,
        download=download,
    )

    model = build_model_from_config(model_cfg)
    trainer_config = TrainingConfig(
        experiment_name=str(config["experiment_name"]),
        epochs=int(train_cfg.get("epochs", 25)),
        optimizer=str(train_cfg.get("optimizer", "adamw")),
        learning_rate=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        momentum=float(train_cfg.get("momentum", 0.9)),
        scheduler=str(train_cfg.get("scheduler", "cosine")),
        warmup_epochs=int(train_cfg.get("warmup_epochs", 2)),
        label_smoothing=float(train_cfg.get("label_smoothing", 0.0)),
        mixup_alpha=float(train_cfg.get("mixup_alpha", 0.0)),
        cutmix_alpha=float(train_cfg.get("cutmix_alpha", 0.0)),
        early_stopping_patience=int(train_cfg.get("early_stopping_patience", 10)),
        use_amp=bool(train_cfg.get("use_amp", True)),
        grad_clip_norm=train_cfg.get("grad_clip_norm", 1.0),
        grad_accum_steps=int(train_cfg.get("grad_accum_steps", 1)),
        checkpoint_dir=str(train_cfg.get("checkpoint_dir", "checkpoints")),
        results_dir=str(train_cfg.get("results_dir", "results")),
        image_size=image_size,
        extra_metadata={"model_config": model_cfg, "data_config": data_cfg, "seed": seed},
    )

    trainer = Trainer(
        model=model,
        config=trainer_config,
        device=device,
        class_names=bundle.class_names,
    )
    fit_summary = trainer.fit(bundle.train_loader, bundle.val_loader)
    report = trainer.evaluate_best_on_test(bundle.test_loader, fit_summary)
    print(
        f"[{trainer_config.experiment_name}] Test Accuracy: {report['test_metrics']['accuracy']:.4f} | "
        f"Macro-F1: {report['test_metrics']['macro_f1']:.4f} | "
        f"Params: {report['parameters']['trainable_params']:,} | "
        f"Train Time: {report['training']['training_time_sec']:.1f}s",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CNN or Vision Transformer model.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for epochs.")
    parser.add_argument("--download", action="store_true", help="Allow dataset download.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    run_training_from_config(config, download=args.download)


if __name__ == "__main__":
    main()
