"""Offline behavior checks for CIFAR-10 ingestion and batching."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from PIL import Image
from torch.utils.data import Subset
from torchvision.datasets import CIFAR10

from al_discovery.data import (
    IndexedCIFAR10,
    Split,
    load_cifar10,
    make_feature_loader,
    validate_cifar10,
)


class SyntheticCIFAR10(CIFAR10):
    """Use torchvision's length contract with no stored image arrays."""

    def __init__(self, size: int = 7, train: bool = True) -> None:
        self.train = train
        self.transform = self.target_transform = None
        self.data = range(size)
        self.targets = [(i + 3) % 10 for i in self.data]

    def __getitem__(self, index: int) -> tuple[Image.Image, int]:
        pixel = self.data[index] % 256
        return Image.new("RGB", (2, 2), (pixel, 0, 0)), self.targets[index]


def test_index_alignment() -> None:
    raw = SyntheticCIFAR10()
    dataset = IndexedCIFAR10(raw)
    assert len(dataset) == 7
    for position in (4, 0, 6, -1):
        image, label, index = dataset[position]
        assert index == raw.data[position]
        assert label == raw.targets[position]
        assert image.getpixel((0, 0)) == (index, 0, 0)
    for position in (-8, 7):
        with pytest.raises(IndexError):
            dataset[position]


def test_subset_boundary() -> None:
    raw = SyntheticCIFAR10()
    with pytest.raises(TypeError, match="complete"):
        IndexedCIFAR10(Subset(raw, [5, 2]))
    subset = Subset(IndexedCIFAR10(raw), [5, 2, 6])
    nested = Subset(subset, [2, 0])
    assert [index for _, _, index in nested] == [6, 5]


@pytest.mark.parametrize("attribute", ["transform", "target_transform"])
def test_reject_pretransformed_source(attribute: str) -> None:
    raw = SyntheticCIFAR10()
    setattr(raw, attribute, str)
    with pytest.raises(ValueError, match="without transforms"):
        IndexedCIFAR10(raw)


@pytest.mark.parametrize(
    "split,train,download", [("train", True, False), ("test", False, True)]
)
def test_load_partition(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    split: Split,
    train: bool,
    download: bool,
) -> None:
    def initialize(
        self: CIFAR10, root: Path, train: bool, download: bool
    ) -> None:
        self.root = root
        self.train = train
        self.download_requested = download
        self.transform = self.target_transform = None

    monkeypatch.setattr(CIFAR10, "__init__", initialize)
    transform = Mock(return_value=torch.ones(3, 2, 2))
    dataset = load_cifar10(
        str(tmp_path), split, download=download, transform=transform
    )
    source = dataset.dataset
    assert Path(source.root) == tmp_path
    assert source.train is train
    assert source.download_requested is download
    monkeypatch.setattr(CIFAR10, "__len__", lambda self: 1)
    image = Image.new("RGB", (2, 2))
    monkeypatch.setattr(CIFAR10, "__getitem__", lambda self, i: (image, 8))
    output, label, index = dataset[0]
    transform.assert_called_once_with(image)
    assert output is transform.return_value
    assert (label, index) == (8, 0)


def test_invalid_split_before_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_load(*args: object, **kwargs: object) -> None:
        pytest.fail("Invalid split reached torchvision")

    monkeypatch.setattr(CIFAR10, "__init__", unexpected_load)
    with pytest.raises(ValueError, match="split"):
        load_cifar10(".", "validation")


def test_transform_once() -> None:
    transform = Mock(return_value=torch.ones(3, 2, 2))
    dataset = IndexedCIFAR10(SyntheticCIFAR10(1), transform)
    loader = make_feature_loader(dataset, num_workers=0)
    images, labels, indices = next(iter(loader))
    transform.assert_called_once()
    assert torch.equal(images[0], transform.return_value)
    assert labels.tolist() == [3]
    assert indices.tolist() == [0]


def test_order_coverage_and_partial_batch() -> None:
    dataset = IndexedCIFAR10(SyntheticCIFAR10())
    loader = make_feature_loader(dataset, batch_size=3, num_workers=0)
    for _ in range(2):
        batches = list(loader)
        assert [len(ids) for _, _, ids in batches] == [3, 3, 1]
        images, labels, indices = (torch.cat(parts) for parts in zip(*batches))
        assert indices.tolist() == list(range(7))
        assert images.dtype == torch.uint8
        assert images[:, 0, 0, 0].tolist() == indices.tolist()
        assert labels.tolist() == list(range(3, 10))


@pytest.mark.parametrize("cuda_available", [True, False])
def test_loader_defaults_and_override(
    monkeypatch: pytest.MonkeyPatch, cuda_available: bool
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    dataset = IndexedCIFAR10(SyntheticCIFAR10())
    loader = make_feature_loader(dataset)
    assert loader.batch_size == 128
    assert loader.num_workers == 2
    assert loader.pin_memory is cuda_available
    override = make_feature_loader(dataset, pin_memory=not cuda_available)
    assert override.pin_memory is not cuda_available


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_batch_size(value: int | float) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        dataset = IndexedCIFAR10(SyntheticCIFAR10())
        make_feature_loader(dataset, batch_size=value)


@pytest.mark.parametrize("value", [-1, 0.5, False])
def test_invalid_workers(value: int | float) -> None:
    with pytest.raises(ValueError, match="num_workers"):
        dataset = IndexedCIFAR10(SyntheticCIFAR10())
        make_feature_loader(dataset, num_workers=value)


@pytest.mark.parametrize("split,size", [("train", 50_000), ("test", 10_000)])
def test_valid_metadata_without_transform(split: Split, size: int) -> None:
    transform = Mock(side_effect=AssertionError("unexpected transform"))
    source = SyntheticCIFAR10(size, train=split == "train")
    validate_cifar10(IndexedCIFAR10(source, transform), split)
    transform.assert_not_called()


@pytest.fixture
def partition() -> SyntheticCIFAR10:
    return SyntheticCIFAR10(10_000, train=False)


@pytest.mark.parametrize("label", [-1, 10, 3.0, False])
def test_invalid_label(
    partition: SyntheticCIFAR10, label: int | float
) -> None:
    partition.targets[0] = label
    with pytest.raises(ValueError, match="integer labels"):
        validate_cifar10(IndexedCIFAR10(partition), "test")


@pytest.mark.parametrize("missing", [False, True])
def test_unbalanced_counts(partition: SyntheticCIFAR10, missing: bool) -> None:
    if missing:
        partition.targets = [x % 9 for x in partition.targets]
    else:
        partition.targets[0] = 4
    with pytest.raises(ValueError, match="samples for class"):
        validate_cifar10(IndexedCIFAR10(partition), "test")


def test_wrong_size() -> None:
    with pytest.raises(ValueError, match="50000"):
        validate_cifar10(IndexedCIFAR10(SyntheticCIFAR10()), "train")


def test_label_count_mismatch(partition: SyntheticCIFAR10) -> None:
    partition.targets.pop()
    with pytest.raises(ValueError, match="Label count"):
        validate_cifar10(IndexedCIFAR10(partition), "test")


def test_wrong_partition(partition: SyntheticCIFAR10) -> None:
    with pytest.raises(ValueError, match="train partition"):
        validate_cifar10(IndexedCIFAR10(partition), "train")
