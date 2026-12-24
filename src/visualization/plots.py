"""Publication-quality Matplotlib/Seaborn plotting utilities for experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def plot_training_curves(
    history_csv: str | Path,
    title: str,
    output_path: str | Path,
) -> Path:
    """Plot training/validation loss and accuracy curves from a history CSV."""
    df = pd.read_csv(history_csv)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    axes[1].plot(df["epoch"], df["train_acc"] * 100, label="Train Acc", marker="o", markersize=3)
    axes[1].plot(df["epoch"], df["val_acc"] * 100, label="Val Acc", marker="s", markersize=3)
    axes[1].set_title(f"{title} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]] | np.ndarray,
    class_names: Sequence[str],
    title: str,
    output_path: str | Path,
    normalize: bool = True,
) -> Path:
    """Plot a labeled confusion matrix heatmap."""
    cm_arr = np.asarray(cm, dtype=np.float64)
    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums > 0) * 100
        fmt = ".1f"
        cbar_label = "Recall (%)"
    else:
        cm_plot = cm_arr
        fmt = ".0f"
        cbar_label = "Count"

    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": cbar_label},
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_model_comparison(
    comparison_rows: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Plot side-by-side accuracy, macro-F1, and parameter count for compared models."""
    df = pd.DataFrame(comparison_rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    x = np.arange(len(df))
    width = 0.35
    bars1 = axes[0].bar(x - width / 2, df["test_accuracy"] * 100, width, label="Test Accuracy (%)")
    bars2 = axes[0].bar(x + width / 2, df["macro_f1"] * 100, width, label="Macro-F1 (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["model"], rotation=15, ha="right")
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("CIFAR-10 Classification Performance")
    axes[0].legend()
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    params_m = df["trainable_params"] / 1e6
    bars3 = axes[1].bar(df["model"], params_m, color="#4C72B0")
    axes[1].set_ylabel("Trainable Parameters (Millions)")
    axes[1].set_title("Model Parameter Count")
    axes[1].tick_params(axis="x", rotation=15)
    for bar in bars3:
        h = bar.get_height()
        axes[1].annotate(
            f"{h:.2f}M",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ablation_bar(
    labels: Sequence[str],
    accuracies: Sequence[float],
    secondary_values: Sequence[float] | None,
    title: str,
    x_label: str,
    secondary_label: str,
    output_path: str | Path,
) -> Path:
    """Plot ablation accuracy alongside an optional secondary metric (e.g. training time or tokens)."""
    fig, ax1 = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(labels))
    bars = ax1.bar(x, [a * 100 for a in accuracies], color="#4C72B0", width=0.5, label="Test Accuracy (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel(x_label)
    ax1.set_ylabel("Test Accuracy (%)", color="#4C72B0")
    ax1.set_ylim(0, max(100.0, max(accuracies) * 100 + 12))
    ax1.set_title(title)

    for bar in bars:
        h = bar.get_height()
        ax1.annotate(
            f"{h:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    if secondary_values is not None:
        ax2 = ax1.twinx()
        ax2.plot(x, secondary_values, color="#DD8452", marker="o", linewidth=2, label=secondary_label)
        ax2.set_ylabel(secondary_label, color="#DD8452")
        ax2.grid(False)

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out
