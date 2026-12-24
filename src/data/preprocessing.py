"""Image preprocessing, normalization, and augmentation pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from torchvision import transforms

# Standard channel statistics computed on the training splits.
CIFAR10_MEAN: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616)

CIFAR100_MEAN: Tuple[float, float, float] = (0.5071, 0.4867, 0.4408)
CIFAR100_STD: Tuple[float, float, float] = (0.2675, 0.2565, 0.2761)

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class NormalizationStats:
    """Channel-wise RGB mean and standard deviation."""

    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]


def get_normalization_stats(dataset_name: str, use_imagenet_stats: bool = False) -> NormalizationStats:
    """Return channel normalization statistics for a supported dataset."""
    if use_imagenet_stats:
        return NormalizationStats(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    name = dataset_name.lower()
    if name == "cifar10":
        return NormalizationStats(mean=CIFAR10_MEAN, std=CIFAR10_STD)
    if name == "cifar100":
        return NormalizationStats(mean=CIFAR100_MEAN, std=CIFAR100_STD)
    if name in {"tiny_imagenet", "tiny-imagenet"}:
        return NormalizationStats(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    raise ValueError(f"Unsupported dataset_name for normalization: {dataset_name!r}")


def build_transforms(
    dataset_name: str = "cifar10",
    image_size: int = 32,
    augment: bool = True,
    use_color_jitter: bool = False,
    use_rotation: bool = False,
    use_imagenet_stats: bool = False,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Construct training and evaluation torchvision transform pipelines.

    Args:
        dataset_name: Dataset identifier ('cifar10', 'cifar100', 'tiny_imagenet').
        image_size: Target spatial resolution (e.g. 32 for native CIFAR-10, 224 for pretrained ViT).
        augment: Whether to enable training-time data augmentation.
        use_color_jitter: Whether to add mild ColorJitter during training.
        use_rotation: Whether to add small random rotation (+/- 15 degrees) during training.
        use_imagenet_stats: If True, normalize with ImageNet RGB mean/std (used for pretrained ViT).

    Returns:
        Tuple of (train_transform, eval_transform).
    """
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}")

    stats = get_normalization_stats(dataset_name, use_imagenet_stats=use_imagenet_stats)
    train_ops: list[object] = []
    eval_ops: list[object] = []

    if image_size != 32 and dataset_name.lower() in {"cifar10", "cifar100"}:
        train_ops.append(transforms.Resize((image_size, image_size)))
        eval_ops.append(transforms.Resize((image_size, image_size)))
    elif dataset_name.lower() in {"tiny_imagenet", "tiny-imagenet"}:
        train_ops.append(transforms.Resize((image_size, image_size)))
        eval_ops.append(transforms.Resize((image_size, image_size)))

    if augment:
        padding = max(2, image_size // 8)
        train_ops.append(transforms.RandomCrop(image_size, padding=padding, padding_mode="reflect"))
        train_ops.append(transforms.RandomHorizontalFlip(p=0.5))
        if use_rotation:
            train_ops.append(transforms.RandomRotation(degrees=15))
        if use_color_jitter:
            train_ops.append(
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)
            )

    train_ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=stats.mean, std=stats.std),
        ]
    )
    eval_ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=stats.mean, std=stats.std),
        ]
    )

    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


def denormalize_image(
    tensor,
    mean: Tuple[float, float, float] = CIFAR10_MEAN,
    std: Tuple[float, float, float] = CIFAR10_STD,
):
    """Invert channel-wise normalization for visualization.

    Args:
        tensor: Tensor of shape (C, H, W) or (B, C, H, W).
        mean: Channel means used during normalization.
        std: Channel stds used during normalization.

    Returns:
        Clamped tensor in [0, 1].
    """
    import torch

    mean_t = torch.tensor(mean, device=tensor.device, dtype=tensor.dtype)
    std_t = torch.tensor(std, device=tensor.device, dtype=tensor.dtype)
    if tensor.ndim == 3:
        mean_t = mean_t.view(-1, 1, 1)
        std_t = std_t.view(-1, 1, 1)
    elif tensor.ndim == 4:
        mean_t = mean_t.view(1, -1, 1, 1)
        std_t = std_t.view(1, -1, 1, 1)
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(tensor.shape)}")

    return (tensor * std_t + mean_t).clamp(0.0, 1.0)
