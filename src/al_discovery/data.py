"""CIFAR-10 ingestion. Never expose hidden training labels to acquisition."""

from collections import Counter
from collections.abc import Callable
from numbers import Integral
from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, default_collate
from torchvision.datasets import CIFAR10
from torchvision.transforms.functional import pil_to_tensor

Split = Literal["train", "test"]
PARTITION_SIZES: dict[Split, int] = {"train": 50_000, "test": 10_000}
ImageTransform = Callable[[Image.Image], torch.Tensor]
Sample = tuple[Image.Image | torch.Tensor, int, int]


class IndexedCIFAR10(Dataset[Sample]):
    """Wrap one complete, untransformed CIFAR10 partition by reference.

    Returns (image, original class ID, split-local index). Apply one
    deterministic transform here. Put Subset outside this wrapper.
    """

    def __init__(
        self, dataset: CIFAR10, transform: ImageTransform | None = None
    ) -> None:
        if not isinstance(dataset, CIFAR10):
            raise TypeError("Expected a complete CIFAR10 partition")
        if (dataset.transform is not None
                or dataset.target_transform is not None):
            raise ValueError("Expected a CIFAR10 partition without transforms")
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Sample:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("CIFAR-10 index out of range")
        image, label = self.dataset[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, label, index


def _is_training(split: Split) -> bool:
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    return split == "train"


def load_cifar10(
    root: str | Path,
    split: Split,
    *,
    download: bool = False,
    transform: ImageTransform | None = None,
) -> IndexedCIFAR10:
    """Load one partition as PIL images or transformed tensors."""
    dataset = CIFAR10(
        root=Path(root), train=_is_training(split), download=download
    )
    return IndexedCIFAR10(dataset, transform)


def _collate_samples(
    samples: list[Sample],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Preserve raw pixels when no tensor transform was requested.
    batch = [
        (
            pil_to_tensor(image) if isinstance(image, Image.Image) else image,
            label,
            index,
        )
        for image, label, index in samples
    ]
    images, labels, indices = default_collate(batch)
    return images, labels, indices


def make_feature_loader(
    dataset: Dataset[Sample],
    *,
    batch_size: int = 128,
    num_workers: int = 2,
    pin_memory: bool | None = None,
) -> DataLoader:
    """Batch in dataset order, including the final partial batch.

    Return images (B, C, H, W), labels (B,) and split-local IDs (B,).
    Raw images become uint8 tensors. Use deterministic tensor transforms
    for preprocessing and zero workers for single-process loading.
    """
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    elif not isinstance(pin_memory, bool):
        raise TypeError("pin_memory must be a boolean or None")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        drop_last=False,
        pin_memory=pin_memory,
        collate_fn=_collate_samples,
    )


def validate_cifar10(dataset: IndexedCIFAR10, split: Split) -> None:
    """Check full partition metadata without decoding or transforming images.

    Identity follows the original row order by construction. Class counts
    alone cannot detect permutations of image or label contents.
    """
    training = _is_training(split)
    if not isinstance(dataset, IndexedCIFAR10):
        raise TypeError("Expected a complete IndexedCIFAR10 partition")
    if dataset.dataset.train != training:
        raise ValueError(f"Expected the {split} partition")
    expected_size = PARTITION_SIZES[split]
    if len(dataset) != expected_size:
        raise ValueError(
            f"Expected {expected_size} samples, got {len(dataset)}"
        )
    labels = dataset.dataset.targets
    if len(labels) != len(dataset):
        raise ValueError(f"Label count {len(labels)} differs from size")
    counts: Counter[int] = Counter()
    for label in labels:
        if (
            isinstance(label, bool)
            or not isinstance(label, Integral)
            or not 0 <= label < 10
        ):
            raise ValueError(f"Use integer labels in [0, 9], got {label!r}")
        counts[label] += 1
    per_class = expected_size // 10
    for class_id in range(10):
        if counts[class_id] != per_class:
            raise ValueError(
                f"Expected {per_class} samples for class {class_id}, "
                f"got {counts[class_id]}"
            )
