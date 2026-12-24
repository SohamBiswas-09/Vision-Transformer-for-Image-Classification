"""Reusable PyTorch Trainer with AMP, LR scheduling, early stopping, and experiment logging."""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.utils.metrics import (
    compute_classification_metrics,
    count_parameters,
    get_checkpoint_size_mb,
    measure_inference_latency_ms,
    save_json,
)


@dataclass
class TrainingConfig:
    """Hyperparameters and logging paths for a training run."""

    experiment_name: str
    epochs: int = 25
    optimizer: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    momentum: float = 0.9
    scheduler: str = "cosine"
    warmup_epochs: int = 2
    label_smoothing: float = 0.0
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    early_stopping_patience: int = 10
    use_amp: bool = True
    grad_clip_norm: float | None = 1.0
    grad_accum_steps: int = 1
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results"
    image_size: int = 32
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def _build_optimizer(model: nn.Module, cfg: TrainingConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    opt_name = cfg.optimizer.lower()
    if opt_name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if opt_name == "adam":
        return torch.optim.Adam(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if opt_name == "sgd":
        return torch.optim.SGD(
            params,
            lr=cfg.learning_rate,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
            nesterov=True,
        )
    raise ValueError(f"Unsupported optimizer: {cfg.optimizer!r}")


def _build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: TrainingConfig
) -> torch.optim.lr_scheduler.LRScheduler | None:
    sched_name = cfg.scheduler.lower()
    if sched_name == "none":
        return None
    if sched_name == "cosine":
        warmup = max(0, min(cfg.warmup_epochs, cfg.epochs - 1))

        def lr_lambda(epoch: int) -> float:
            if warmup > 0 and epoch < warmup:
                return float(epoch + 1) / float(warmup)
            progress = float(epoch - warmup) / float(max(1, cfg.epochs - warmup))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    if sched_name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, cfg.epochs // 3), gamma=0.1)
    raise ValueError(f"Unsupported scheduler: {cfg.scheduler!r}")


class Trainer:
    """Reusable training and evaluation engine for CNN and ViT models."""

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        device: torch.device,
        class_names: Sequence[str],
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.class_names = tuple(class_names)

        self.amp_enabled = bool(config.use_amp and device.type == "cuda")
        self.criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
        self.optimizer = _build_optimizer(self.model, config)
        self.scheduler = _build_scheduler(self.optimizer, config)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        self.checkpoint_path = Path(config.checkpoint_dir) / f"{config.experiment_name}_best.pt"
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        self.results_dir = Path(config.results_dir)
        self.metrics_dir = self.results_dir / "metrics"
        self.logs_dir = self.results_dir / "experiment_logs"
        self.tb_dir = self.logs_dir / "tensorboard" / config.experiment_name
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self.history: list[dict[str, float | int]] = []

    def rebuild_optimizer_and_scheduler(self, remaining_epochs: int | None = None) -> None:
        """Rebuild optimizer/scheduler after changing parameter requires_grad flags."""
        if remaining_epochs is not None:
            temp_cfg = TrainingConfig(**{**self.config.__dict__, "epochs": remaining_epochs, "warmup_epochs": 0})
            self.optimizer = _build_optimizer(self.model, temp_cfg)
            self.scheduler = _build_scheduler(self.optimizer, temp_cfg)
        else:
            self.optimizer = _build_optimizer(self.model, self.config)
            self.scheduler = _build_scheduler(self.optimizer, self.config)

    def _apply_mixup_cutmix(
        self, images: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Optionally apply Mixup or CutMix regularization to a training batch."""
        use_mixup = self.config.mixup_alpha > 0.0
        use_cutmix = self.config.cutmix_alpha > 0.0
        if not use_mixup and not use_cutmix:
            return images, labels, labels, 1.0

        bsz, _, h, w = images.shape
        perm = torch.randperm(bsz, device=images.device)
        labels_b = labels[perm]

        choose_cutmix = use_cutmix and (not use_mixup or torch.rand(1).item() < 0.5)
        if choose_cutmix:
            alpha = self.config.cutmix_alpha
            lam = float(torch.distributions.Beta(alpha, alpha).sample().item())
            cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
            cut_w = int(w * cut_ratio)
            cut_h = int(h * cut_ratio)
            cx = int(torch.randint(0, w, (1,)).item())
            cy = int(torch.randint(0, h, (1,)).item())
            x1 = max(0, cx - cut_w // 2)
            y1 = max(0, cy - cut_h // 2)
            x2 = min(w, cx + cut_w // 2)
            y2 = min(h, cy + cut_h // 2)
            mixed = images.clone()
            mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
            lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(w * h))
            return mixed, labels, labels_b, lam

        alpha = self.config.mixup_alpha
        lam = float(torch.distributions.Beta(alpha, alpha).sample().item())
        mixed = lam * images + (1.0 - lam) * images[perm]
        return mixed, labels, labels_b, lam

    def _train_one_epoch(self, loader: DataLoader) -> tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        accum_steps = max(1, self.config.grad_accum_steps)

        self.optimizer.zero_grad(set_to_none=True)

        for step, (images, labels) in enumerate(loader, start=1):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            mixed_images, labels_a, labels_b, lam = self._apply_mixup_cutmix(images, labels)

            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                logits = self.model(mixed_images)
                if lam < 1.0:
                    loss = lam * self.criterion(logits, labels_a) + (1.0 - lam) * self.criterion(
                        logits, labels_b
                    )
                else:
                    loss = self.criterion(logits, labels)
                scaled_loss = loss / accum_steps

            self.scaler.scale(scaled_loss).backward()

            if step % accum_steps == 0 or step == len(loader):
                if self.config.grad_clip_norm is not None:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            total_correct += int((preds == labels).sum().item())
            total_samples += batch_size

        return total_loss / max(1, total_samples), total_correct / max(1, total_samples)

    @torch.no_grad()
    def evaluate_loader(self, loader: DataLoader) -> dict[str, Any]:
        """Evaluate model on a DataLoader and return loss, predictions, and full metrics."""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        all_targets: list[int] = []
        all_preds: list[int] = []

        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                logits = self.model(images)
                loss = self.criterion(logits, labels)

            preds = logits.argmax(dim=1)
            total_loss += float(loss.item()) * labels.size(0)
            total_samples += labels.size(0)
            all_targets.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

        metrics = compute_classification_metrics(all_targets, all_preds, self.class_names)
        metrics["loss"] = round(total_loss / max(1, total_samples), 4)
        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        on_epoch_start=None,
    ) -> dict[str, Any]:
        """Train the model with validation tracking, early stopping, and best checkpointing."""
        writer = SummaryWriter(log_dir=str(self.tb_dir))
        best_val_acc = -1.0
        best_val_loss = float("inf")
        best_epoch = 0
        epochs_without_improvement = 0
        start_time = time.perf_counter()

        try:
            for epoch in range(1, self.config.epochs + 1):
                if on_epoch_start is not None:
                    on_epoch_start(epoch, self)

                epoch_start = time.perf_counter()
                train_loss, train_acc = self._train_one_epoch(train_loader)
                val_metrics = self.evaluate_loader(val_loader)
                val_loss = float(val_metrics["loss"])
                val_acc = float(val_metrics["accuracy"])
                current_lr = float(self.optimizer.param_groups[0]["lr"])

                if self.scheduler is not None:
                    self.scheduler.step()

                epoch_time = time.perf_counter() - epoch_start
                record = {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 4),
                    "train_acc": round(train_acc, 4),
                    "val_loss": round(val_loss, 4),
                    "val_acc": round(val_acc, 4),
                    "val_macro_f1": round(float(val_metrics["macro_f1"]), 4),
                    "lr": round(current_lr, 8),
                    "epoch_time_sec": round(epoch_time, 2),
                }
                self.history.append(record)

                writer.add_scalar("Loss/train", train_loss, epoch)
                writer.add_scalar("Loss/val", val_loss, epoch)
                writer.add_scalar("Accuracy/train", train_acc, epoch)
                writer.add_scalar("Accuracy/val", val_acc, epoch)
                writer.add_scalar("LR", current_lr, epoch)

                print(
                    f"[{self.config.experiment_name}] Epoch {epoch:02d}/{self.config.epochs:02d} | "
                    f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                    f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
                    f"lr={current_lr:.6f} | {epoch_time:.1f}s",
                    flush=True,
                )

                if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
                    best_val_acc = val_acc
                    best_val_loss = val_loss
                    best_epoch = epoch
                    epochs_without_improvement = 0
                    torch.save(
                        {
                            "experiment_name": self.config.experiment_name,
                            "epoch": epoch,
                            "model_state_dict": self.model.state_dict(),
                            "val_acc": best_val_acc,
                            "val_loss": best_val_loss,
                            "config": self.config.__dict__,
                        },
                        self.checkpoint_path,
                    )
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= self.config.early_stopping_patience:
                        print(
                            f"[{self.config.experiment_name}] Early stopping at epoch {epoch} "
                            f"(best val_acc={best_val_acc:.4f} at epoch {best_epoch}).",
                            flush=True,
                        )
                        break
        finally:
            writer.close()

        total_train_time = round(time.perf_counter() - start_time, 2)
        self._save_history_csv()

        return {
            "experiment_name": self.config.experiment_name,
            "best_epoch": best_epoch,
            "best_val_acc": round(best_val_acc, 4),
            "best_val_loss": round(best_val_loss, 4),
            "epochs_ran": len(self.history),
            "training_time_sec": total_train_time,
            "checkpoint_path": str(self.checkpoint_path),
            "history": self.history,
        }

    def evaluate_best_on_test(
        self,
        test_loader: DataLoader,
        fit_summary: dict[str, Any],
    ) -> dict[str, Any]:
        """Load the best validation checkpoint and evaluate once on the held-out test set."""
        if self.checkpoint_path.exists():
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])

        test_metrics = self.evaluate_loader(test_loader)
        param_counts = count_parameters(self.model)
        latency = measure_inference_latency_ms(
            self.model,
            input_shape=(16, 3, self.config.image_size, self.config.image_size),
            device=self.device,
        )
        ckpt_size_mb = get_checkpoint_size_mb(self.checkpoint_path)

        full_report = {
            "experiment_name": self.config.experiment_name,
            "device": str(self.device),
            "gpu_name": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU",
            "parameters": param_counts,
            "checkpoint_size_mb": ckpt_size_mb,
            "inference_latency": latency,
            "training": {
                "epochs_ran": fit_summary["epochs_ran"],
                "best_epoch": fit_summary["best_epoch"],
                "best_val_acc": fit_summary["best_val_acc"],
                "best_val_loss": fit_summary["best_val_loss"],
                "training_time_sec": fit_summary["training_time_sec"],
            },
            "test_metrics": test_metrics,
            "metadata": self.config.extra_metadata,
        }

        save_json(full_report, self.metrics_dir / f"{self.config.experiment_name}_metrics.json")
        return full_report

    def _save_history_csv(self) -> None:
        if not self.history:
            return
        csv_path = self.logs_dir / f"{self.config.experiment_name}_history.csv"
        fieldnames = list(self.history[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.history)
