"""Unit tests for the CIFAR-10 data loading and preprocessing pipeline."""

from __future__ import annotations

import pytest
import torch

from src.data.dataset import _stratified_split_indices, get_dataloaders
from src.data.preprocessing import CIFAR10_MEAN, CIFAR10_STD, build_transforms, denormalize_image


def test_stratified_split_is_reproducible_and_disjoint() -> None:
    targets = [i % 10 for i in range(1000)]
    train_a, val_a = _stratified_split_indices(targets, val_split=0.1, seed=42)
    train_b, val_b = _stratified_split_indices(targets, val_split=0.1, seed=42)

    assert train_a == train_b
    assert val_a == val_b
    assert len(train_a) == 900
    assert len(val_a) == 100
    assert set(train_a).isdisjoint(set(val_a))


def test_build_transforms_validation() -> None:
    with pytest.raises(ValueError):
        build_transforms(dataset_name="cifar10", image_size=0)


def test_denormalize_image_range() -> None:
    img = torch.zeros(3, 32, 32)
    out = denormalize_image(img, mean=CIFAR10_MEAN, std=CIFAR10_STD)
    assert out.shape == (3, 32, 32)
    assert out.min().item() >= 0.0
    assert out.max().item() <= 1.0


def test_cifar10_dataloaders_shapes_and_splits() -> None:
    bundle = get_dataloaders(
        dataset_name="cifar10",
        data_dir="data",
        batch_size=32,
        val_split=0.1,
        num_workers=0,
        image_size=32,
        augment=True,
        seed=42,
        download=False,
    )

    assert bundle.num_classes == 10
    assert bundle.train_size == 45000
    assert bundle.val_size == 5000
    assert bundle.test_size == 10000

    train_images, train_labels = next(iter(bundle.train_loader))
    val_images, val_labels = next(iter(bundle.val_loader))
    test_images, test_labels = next(iter(bundle.test_loader))

    assert train_images.shape == (32, 3, 32, 32)
    assert train_labels.shape == (32,)
    assert val_images.shape == (32, 3, 32, 32)
    assert test_images.shape == (32, 3, 32, 32)
    assert train_images.dtype == torch.float32
    assert train_labels.dtype == torch.int64
    assert 0 <= int(train_labels.min()) and int(train_labels.max()) < 10
