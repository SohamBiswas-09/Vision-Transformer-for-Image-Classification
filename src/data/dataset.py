"""Reproducible dataset and DataLoader builders for CIFAR-10, CIFAR-100, and Tiny ImageNet."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from src.data.preprocessing import build_transforms
from src.utils.seed import seed_worker

CIFAR10_CLASSES: tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


@dataclass(frozen=True)
class DataLoadersBundle:
    """Container holding train, validation, and test DataLoaders plus metadata."""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    class_names: tuple[str, ...]
    num_classes: int
    train_size: int
    val_size: int
    test_size: int


def _stratified_split_indices(
    targets: Sequence[int],
    val_split: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Create reproducible class-stratified train/validation index splits."""
    if not (0.0 < val_split < 1.0):
        raise ValueError(f"val_split must be in (0, 1), got {val_split}")

    rng = np.random.default_rng(seed)
    targets_arr = np.asarray(targets)
    train_indices: list[int] = []
    val_indices: list[int] = []

    for cls in np.unique(targets_arr):
        cls_idx = np.where(targets_arr == cls)[0]
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * val_split)))
        val_indices.extend(cls_idx[:n_val].tolist())
        train_indices.extend(cls_idx[n_val:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def get_dataloaders(
    dataset_name: str = "cifar10",
    data_dir: str | Path = "data",
    batch_size: int = 128,
    val_split: float = 0.1,
    num_workers: int = 2,
    image_size: int = 32,
    augment: bool = True,
    use_color_jitter: bool = False,
    use_rotation: bool = False,
    use_imagenet_stats: bool = False,
    seed: int = 42,
    download: bool = True,
    pin_memory: bool | None = None,
) -> DataLoadersBundle:
    """Create reproducible train, validation, and test DataLoaders.

    The test set is loaded strictly separately and never used for splitting,
    training, or validation.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    name = dataset_name.lower()

    train_transform, eval_transform = build_transforms(
        dataset_name=name,
        image_size=image_size,
        augment=augment,
        use_color_jitter=use_color_jitter,
        use_rotation=use_rotation,
        use_imagenet_stats=use_imagenet_stats,
    )

    if name == "cifar10":
        train_base = datasets.CIFAR10(
            root=str(data_path), train=True, download=download, transform=train_transform
        )
        val_base = datasets.CIFAR10(
            root=str(data_path), train=True, download=False, transform=eval_transform
        )
        test_dataset = datasets.CIFAR10(
            root=str(data_path), train=False, download=download, transform=eval_transform
        )
        class_names = tuple(train_base.classes)
        targets = train_base.targets
    elif name == "cifar100":
        train_base = datasets.CIFAR100(
            root=str(data_path), train=True, download=download, transform=train_transform
        )
        val_base = datasets.CIFAR100(
            root=str(data_path), train=True, download=False, transform=eval_transform
        )
        test_dataset = datasets.CIFAR100(
            root=str(data_path), train=False, download=download, transform=eval_transform
        )
        class_names = tuple(train_base.classes)
        targets = train_base.targets
    elif name in {"tiny_imagenet", "tiny-imagenet"}:
        root = data_path / "tiny-imagenet-200"
        train_dir = root / "train"
        val_dir = root / "val"
        if not train_dir.exists() or not val_dir.exists():
            raise FileNotFoundError(
                f"Tiny ImageNet expected at {root} with 'train' and 'val' subdirectories."
            )
        train_base = datasets.ImageFolder(root=str(train_dir), transform=train_transform)
        val_base = datasets.ImageFolder(root=str(train_dir), transform=eval_transform)
        test_dataset = datasets.ImageFolder(root=str(val_dir), transform=eval_transform)
        class_names = tuple(train_base.classes)
        targets = train_base.targets
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name!r}")

    train_idx, val_idx = _stratified_split_indices(targets, val_split=val_split, seed=seed)
    train_subset = Subset(train_base, train_idx)
    val_subset = Subset(val_base, val_idx)

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "worker_init_fn": seed_worker if num_workers > 0 else None,
        "persistent_workers": num_workers > 0,
    }

    train_loader = DataLoader(
        train_subset,
        shuffle=True,
        generator=generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_subset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    return DataLoadersBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_names=class_names,
        num_classes=len(class_names),
        train_size=len(train_subset),
        val_size=len(val_subset),
        test_size=len(test_dataset),
    )
