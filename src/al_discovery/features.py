"""Frozen ResNet-18 representations in original CIFAR-10 row order."""

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18

WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
FEATURE_DIM = 512
NORM_ATOL = 1e-5
Batch = tuple[Tensor, Tensor, Tensor]


@dataclass(frozen=True)
class Embeddings:
    """Rows (N, 512), original class IDs (N,) and split-local indices (N,)."""

    features: NDArray[np.float32]
    labels: NDArray[np.int64]
    indices: NDArray[np.int64]


def select_device(requested: str = "auto") -> torch.device:
    """Prefer CUDA in auto mode. Explicit requests never fall back."""
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    elif requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    return torch.device(requested)


def get_transform() -> nn.Module:
    """Return the official deterministic PIL-to-ImageNet inference preset."""
    transform = WEIGHTS.transforms()
    if (
        transform.resize_size != [256]
        or transform.interpolation.value != "bilinear"
        or transform.crop_size != [224]
        or transform.mean != [0.485, 0.456, 0.406]
        or transform.std != [0.229, 0.224, 0.225]
    ):
        raise ValueError("Installed weight transform differs from protocol")
    return transform


def build_extractor(device: torch.device) -> nn.Module:
    """Load the approved checkpoint and expose the flattened pooled vector."""
    model = resnet18(weights=WEIGHTS)
    model.fc = nn.Identity()
    model.requires_grad_(False)
    return model.eval().to(device=device, dtype=torch.float32)


def normalize_embeddings(features: Tensor) -> Tensor:
    """Divide each finite float32 row by its own nonzero Euclidean norm."""
    if features.ndim != 2 or features.dtype != torch.float32:
        raise ValueError("Expected a float32 feature matrix")
    if not torch.isfinite(features).all():
        raise ValueError("Non-finite features")
    norms = torch.linalg.vector_norm(features, dim=1, keepdim=True)
    if not (torch.isfinite(norms) & (norms > 0)).all():
        raise ValueError("Zero or invalid feature norm")
    return features / norms


def validate_embeddings(rows: Embeddings, size: int) -> None:
    """Require full ordered coverage and unit rows (atol=1e-5, rtol=0)."""
    for name, array, shape, dtype in (
        ("features", rows.features, (size, FEATURE_DIM), np.float32),
        ("labels", rows.labels, (size,), np.int64),
        ("indices", rows.indices, (size,), np.int64),
    ):
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f"Expected {name} shape {shape}, dtype {dtype}")
    if not np.array_equal(rows.indices, np.arange(size)):
        raise ValueError("Expected indices exactly once in original order")
    if np.any((rows.labels < 0) | (rows.labels >= 10)):
        raise ValueError("Expected CIFAR-10 labels in [0, 9]")
    # Bound temporary allocations even for memory-mapped caches.
    for start in range(0, size, 1024):
        block = rows.features[start : start + 1024]
        if not np.isfinite(block).all():
            raise ValueError("Non-finite features")
        norms = np.linalg.norm(block, axis=1)
        if not np.allclose(norms, 1, atol=NORM_ATOL, rtol=0):
            raise ValueError("Expected unit L2 feature norms")


@contextmanager
def _float32_inference(device: torch.device) -> Iterator[None]:
    """Disable autocast and TF32 convolution within one inference batch."""
    with torch.autocast(device.type, enabled=False):
        if device.type != "cuda":
            yield
            return
        cudnn = torch.backends.cudnn
        if hasattr(cudnn, "conv"):
            previous = cudnn.conv.fp32_precision
            try:
                cudnn.conv.fp32_precision = "ieee"
                yield
            finally:
                cudnn.conv.fp32_precision = previous
        else:
            # Older PyTorch releases expose only the allow_tf32 flag.
            with cudnn.flags(enabled=True, allow_tf32=False):
                yield


@torch.inference_mode()
def extract_embeddings(
    model: nn.Module,
    loader: Iterable[Batch],
    targets: Sequence[int],
    device: torch.device,
) -> Embeddings:
    """Extract one complete partition, checking rows against source targets.

    Production callers validate the full IndexedCIFAR10 before batching.
    Small ordered fixtures can supply their own complete target sequence.
    """
    expected = np.asarray(targets)
    size = len(targets)
    if (
        not size
        or expected.shape != (size,)
        or expected.dtype.kind not in "iu"
    ):
        raise ValueError("Expected a nonempty vector of integer targets")
    rows = Embeddings(
        np.empty((size, FEATURE_DIM), dtype=np.float32),
        np.empty(size, dtype=np.int64),
        np.empty(size, dtype=np.int64),
    )
    model.eval()
    offset = 0
    for images, labels, indices in loader:
        if (
            not isinstance(images, Tensor)
            or images.ndim != 4
            or images.shape[1:] != (3, 224, 224)
            or images.dtype != torch.float32
            or not torch.isfinite(images).all()
        ):
            raise ValueError("Expected finite float32 images (B, 3, 224, 224)")
        count = len(images)
        end = offset + count
        if not count or end > size:
            raise ValueError("Unexpected batch size or extra samples")
        for vector in (labels, indices):
            if (
                not isinstance(vector, Tensor)
                or vector.shape != (count,)
                or vector.dtype != torch.int64
            ):
                raise ValueError("Expected int64 labels and indices (B,)")
        rows.indices[offset:end] = indices.cpu().numpy()
        rows.labels[offset:end] = labels.cpu().numpy()

        with _float32_inference(device):
            output = model(
                images.to(device, non_blocking=device.type == "cuda")
            )
            if not isinstance(output, Tensor) or output.shape != (
                count,
                FEATURE_DIM,
            ):
                raise ValueError(
                    f"Expected model output ({count}, {FEATURE_DIM})"
                )
            rows.features[offset:end] = (
                normalize_embeddings(output).cpu().numpy()
            )
        offset = end

    if offset != size:
        raise ValueError(f"Missing samples: extracted {offset} of {size}")
    validate_embeddings(rows, size)
    if not np.array_equal(rows.labels, expected[rows.indices]):
        raise ValueError("Labels differ from targets at recorded indices")
    return rows
