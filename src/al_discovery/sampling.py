"""Paired CIFAR-10 starts and deterministic, run-local random streams."""

from dataclasses import dataclass, fields
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

# Persistent identifiers. Never derive them from execution or mapping order.
_STRATEGY_IDS = {
    "random": 1,
    "least_confidence": 2,
    "margin": 3,
    "entropy": 4,
    "k_center": 5,
}
_PURPOSE_IDS = {"random_acquisition": 1, "tie_breaking": 2}


def _integer(value: int, name: str, minimum: int = 0) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _class_id(value: int) -> int:
    value = _integer(value, "missing_class")
    if value > 9:
        raise ValueError("missing_class must be in [0, 9]")
    return value


def _validate_vector(values: NDArray, name: str) -> None:
    if (
        not isinstance(values, np.ndarray)
        or np.ma.isMaskedArray(values)
        or values.ndim != 1
        or values.dtype.kind not in "iu"
    ):
        raise ValueError(f"Expected a one-dimensional integer array of {name}")


def _validate_labels(labels: NDArray) -> None:
    _validate_vector(labels, "labels")
    if np.any((labels < 0) | (labels > 9)):
        raise ValueError("Expected CIFAR-10 labels in [0, 9]")


def _snapshot(values: NDArray) -> NDArray[np.int64]:
    # Immutable backing also prevents re-enabling writes on a shared view.
    data = values.astype(np.int64, copy=False).tobytes()
    return np.frombuffer(data, np.int64)


def _validate_partition(
    labeled: NDArray, labels: NDArray, pool: NDArray, size: int | None = None
) -> None:
    _validate_labels(labels)
    _validate_vector(labeled, "labeled indices")
    _validate_vector(pool, "pool indices")
    if size is None:
        size = len(labeled) + len(pool)
    if len(labels) != len(labeled) or len(labeled) + len(pool) != size:
        raise ValueError("Inconsistent label or partition lengths")
    # With exactly size entries, coverage also proves uniqueness.
    seen = np.zeros(size, dtype=bool)
    for indices in (labeled, pool):
        if np.any((indices < 0) | (indices >= size)):
            raise ValueError("Training index out of bounds")
        seen[indices] = True
    if np.any(pool[1:] <= pool[:-1]):
        raise ValueError("Expected a strictly increasing pool")
    if not seen.all():
        raise ValueError("Expected each training index exactly once")


@dataclass(frozen=True, eq=False)
class InitialPartition:
    """Read-only original row IDs (L,), revealed IDs (L,) and pool IDs (U,)."""

    labeled_indices: NDArray[np.int64]
    revealed_labels: NDArray[np.int64]
    unlabeled_indices: NDArray[np.int64]

    def __post_init__(self) -> None:
        labeled, pool = self.labeled_indices, self.unlabeled_indices
        _validate_partition(labeled, self.revealed_labels, pool)
        if np.any(labeled[1:] <= labeled[:-1]):
            raise ValueError("Expected sorted initial indices")
        counts = np.unique(self.revealed_labels, return_counts=True)[1]
        if len(counts) != 9 or not np.all(counts == counts[0]):
            raise ValueError("Expected nine equally represented classes")
        for field in fields(self):
            values = getattr(self, field.name)
            object.__setattr__(self, field.name, _snapshot(values))


def initial_partition(
    train_labels: NDArray,
    missing_class: int,
    seed: int,
    *,
    initial_samples_per_class: int = 20,
) -> InitialPartition:
    """Sample in original training order using the Phase 5 PCG64 procedure.

    Production uses the validated training cache (5,000 rows per class).
    Synthetic fixtures may use smaller classes and a smaller sample count.
    """
    _validate_labels(train_labels)
    missing_class = _class_id(missing_class)
    seed = _integer(seed, "seed")
    count = _integer(initial_samples_per_class, "initial_samples_per_class", 1)
    if not np.any(train_labels == missing_class):
        raise ValueError("The missing class must occur in the training set")

    rng = np.random.Generator(np.random.PCG64(seed))
    draws = []
    for class_id in range(10):
        if class_id == missing_class:
            continue
        candidates = np.flatnonzero(train_labels == class_id)
        if len(candidates) < count:
            raise ValueError(f"Insufficient examples for class {class_id}")
        draws.append(rng.choice(candidates, count, replace=False))

    initial = np.sort(np.concatenate(draws))
    pool = np.setdiff1d(np.arange(len(train_labels)), initial)
    revealed = train_labels[initial]
    if len(initial) != 9 * count or np.any(revealed == missing_class):
        raise ValueError("Invalid missing-class initialization")
    return InitialPartition(initial, revealed, pool)


def acquisition_rng(
    seed: int, missing_class: int, strategy: str, purpose: str
) -> np.random.Generator:
    """Create once per run and purpose, then reuse across rounds.

    PCG64 uses SeedSequence(seed) with spawn key (class, strategy, purpose).
    See the stable ID tables above. Initialization never uses this key.
    """
    seed = _integer(seed, "seed")
    missing_class = _class_id(missing_class)
    if not isinstance(strategy, str) or strategy not in _STRATEGY_IDS:
        raise ValueError(f"Unknown strategy: {strategy!r}")
    if not isinstance(purpose, str) or purpose not in _PURPOSE_IDS:
        raise ValueError(f"Unknown stream purpose: {purpose!r}")
    key = (missing_class, _STRATEGY_IDS[strategy], _PURPOSE_IDS[purpose])
    sequence = np.random.SeedSequence(seed, spawn_key=key)
    return np.random.Generator(np.random.PCG64(sequence))
