"""Model evaluation metrics, profiling, and serialization utilities."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def get_checkpoint_size_mb(checkpoint_path: str | Path | None) -> float | None:
    """Return checkpoint file size in megabytes if the file exists."""
    if checkpoint_path is None:
        return None
    path = Path(checkpoint_path)
    if not path.exists():
        return None
    return round(path.stat().st_size / (1024 * 1024), 4)


@torch.no_grad()
def measure_inference_latency_ms(
    model: nn.Module,
    input_shape: tuple[int, int, int, int],
    device: torch.device,
    warmup_runs: int = 10,
    timed_runs: int = 50,
) -> dict[str, float]:
    """Measure average inference latency per batch and per image in milliseconds."""
    model.eval()
    dummy_input = torch.randn(input_shape, device=device)

    for _ in range(warmup_runs):
        _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    start = time.perf_counter()
    for _ in range(timed_runs):
        _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    batch_ms = elapsed_ms / timed_runs
    per_image_ms = batch_ms / input_shape[0]
    return {
        "batch_latency_ms": round(batch_ms, 4),
        "per_image_latency_ms": round(per_image_ms, 4),
        "latency_batch_size": int(input_shape[0]),
    }


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute comprehensive classification metrics and confusion matrix."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    num_classes = len(class_names)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
    )
    prec_cls, rec_cls, f1_cls, support_cls = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

    per_class_acc: dict[str, float] = {}
    per_class_report: dict[str, dict[str, float | int]] = {}
    for idx, name in enumerate(class_names):
        cls_total = int(cm[idx].sum())
        cls_correct = int(cm[idx, idx])
        cls_acc = float(cls_correct / cls_total) if cls_total > 0 else 0.0
        per_class_acc[name] = round(cls_acc, 4)
        per_class_report[name] = {
            "accuracy": round(cls_acc, 4),
            "precision": round(float(prec_cls[idx]), 4),
            "recall": round(float(rec_cls[idx]), 4),
            "f1": round(float(f1_cls[idx]), 4),
            "support": int(support_cls[idx]),
        }

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(float(prec_macro), 4),
        "recall_macro": round(float(rec_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "per_class_accuracy": per_class_acc,
        "per_class_report": per_class_report,
        "confusion_matrix": cm.tolist(),
    }


def save_json(data: dict[str, Any], output_path: str | Path) -> None:
    """Write a dictionary to a formatted JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
