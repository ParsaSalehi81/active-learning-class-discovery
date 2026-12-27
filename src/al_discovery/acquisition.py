"""Ordered acquisition from original training IDs, without label access.

Probability rows correspond to pool IDs in the supplied order. Columns are
the K observed classes in classifier order. Require entries in [0, 1] and
unit row sums in the input precision (atol=1e-8, rtol=0). Score ranges
below describe exact distributions. No clipping or renormalization is used.
"""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .sampling import _integer, _snapshot, _validate_vector

_BLOCK_ROWS = 512


def _validate_indices(indices: NDArray, name: str) -> None:
    _validate_vector(indices, name)
    if not len(indices) or np.any(indices < 0):
        raise ValueError(f"Expected nonempty, nonnegative {name}")
    if len(np.unique(indices)) != len(indices):
        raise ValueError(f"Duplicate {name}")


def _validate_rng(rng: np.random.Generator) -> None:
    if not isinstance(rng, np.random.Generator):
        raise ValueError("Expected a NumPy Generator")


def _batch_size(batch_size: int, pool_size: int) -> int:
    size = _integer(batch_size, "batch_size", 1)
    if size > pool_size:
        raise ValueError("batch_size exceeds eligible pool size")
    return size


def select_random(
    pool_indices: NDArray,
    batch_size: int,
    rng: np.random.Generator,
) -> NDArray[np.integer]:
    """Draw original pool IDs uniformly without replacement in draw order."""
    _validate_indices(pool_indices, "pool indices")
    size = _batch_size(batch_size, len(pool_indices))
    _validate_rng(rng)
    return rng.choice(pool_indices, size=size, replace=False)


def _probabilities(values: NDArray) -> NDArray[np.floating]:
    if (
        not isinstance(values, np.ndarray)
        or np.ma.isMaskedArray(values)
        or values.ndim != 2
        or not len(values)
        or values.shape[1] < 2
        or values.dtype.kind != "f"
    ):
        raise ValueError("Expected floating probabilities (N, K) with K >= 2")
    values = np.asarray(values)
    if (
        not np.isfinite(values).all()
        or np.any(values < 0)
        or np.any(values > 1)
        or not np.allclose(values.sum(axis=1), 1, atol=1e-8, rtol=0)
    ):
        raise ValueError("Invalid probabilities or row sums")
    return values.astype(np.result_type(values.dtype, np.float64), copy=False)


def least_confidence_scores(probabilities: NDArray) -> NDArray[np.floating]:
    """Return 1 - max(p) per row in [0, 1 - 1/K]. Select largest."""
    return 1 - _probabilities(probabilities).max(axis=1)


def margin_scores(probabilities: NDArray) -> NDArray[np.floating]:
    """Return the top-two gap per row in [0, 1]. Select smallest."""
    top = np.partition(_probabilities(probabilities), -2, axis=1)
    return top[:, -1] - top[:, -2]


def entropy_scores(probabilities: NDArray) -> NDArray[np.floating]:
    """Return entropy per row in nats, [0, log(K)]. Select largest."""
    values = _probabilities(probabilities)
    logs = np.zeros_like(values)
    np.log(values, out=logs, where=values > 0)
    return -(values * logs).sum(axis=1)


def select_uncertainty(
    pool_indices: NDArray,
    probabilities: NDArray,
    batch_size: int,
    strategy: str,
    rng: np.random.Generator,
) -> NDArray[np.integer]:
    """Rank one aligned (N, K) prediction matrix using the run's tie stream.

    Return original IDs in acquisition order. Stable sorting after a uniform
    permutation randomizes exact ties both inside and across the cutoff.
    """
    _validate_indices(pool_indices, "pool indices")
    size = _batch_size(batch_size, len(pool_indices))
    _validate_rng(rng)
    if not isinstance(strategy, str):
        raise ValueError("Expected an uncertainty strategy name")
    if strategy == "least_confidence":
        priority = -least_confidence_scores(probabilities)
    elif strategy == "margin":
        priority = margin_scores(probabilities)
    elif strategy == "entropy":
        priority = -entropy_scores(probabilities)
    else:
        raise ValueError(f"Unknown uncertainty strategy: {strategy!r}")
    if len(priority) != len(pool_indices):
        raise ValueError("Expected one probability row per pool index")

    order = rng.permutation(len(priority))
    ranked = np.argsort(priority[order], kind="stable")
    return pool_indices[order[ranked[:size]]]


def _validate_features(features: NDArray) -> None:
    if (
        not isinstance(features, np.ndarray)
        or np.ma.isMaskedArray(features)
        or features.ndim != 2
        or not all(features.shape)
        or features.dtype.kind not in "iuf"
    ):
        raise ValueError("Expected nonempty real features (N, D)")
    for start in range(0, len(features), _BLOCK_ROWS):
        if not np.isfinite(features[start : start + _BLOCK_ROWS]).all():
            raise ValueError("Non-finite features")


def _update_distances(
    features: NDArray,
    pool: NDArray,
    centers: NDArray,
    nearest: NDArray[np.float64],
) -> None:
    """Reduce nearest in place over new centers, one row block at a time."""
    # Direct float64 differences avoid cancellation for nearby points.
    # A sum of squares cannot round below zero, so never clip bad results.
    with np.errstate(over="raise", invalid="raise"):
        for start in range(0, len(pool), _BLOCK_ROWS):
            block = slice(start, start + _BLOCK_ROWS)
            rows = features[pool[block]].astype(np.float64, copy=False)
            delta = np.empty_like(rows)
            for center in centers:
                np.subtract(rows, features[center], out=delta)
                squared = np.einsum("ij,ij->i", delta, delta)
                if not np.isfinite(squared).all() or np.any(squared < 0):
                    raise FloatingPointError("Invalid squared distance")
                np.minimum(nearest[block], squared, out=nearest[block])


class _Geometry(NamedTuple):
    labeled: NDArray[np.int64]
    pool: NDArray[np.int64]
    nearest: NDArray[np.float64]


class KCenterSelector:
    """Run-local incremental greedy k-center on frozen training rows (N, D).

    Keep features unchanged for the selector's lifetime. Row i is original
    ID i. Only the supplied labeled and pool IDs participate. Supply the
    dedicated tie generator once. Call propose with the current pool, then
    commit both index vectors only after ActiveLearningState.acquire succeeds.
    """

    def __init__(
        self,
        features: NDArray,
        labeled_indices: NDArray,
        pool_indices: NDArray,
        rng: np.random.Generator,
    ) -> None:
        _validate_rng(rng)
        _validate_features(features)
        _validate_indices(labeled_indices, "labeled indices")
        _validate_indices(pool_indices, "pool indices")
        if np.any(labeled_indices >= len(features)) or np.any(
            pool_indices >= len(features)
        ):
            raise ValueError("Training index out of bounds")
        labeled = _snapshot(labeled_indices)
        pool = _snapshot(pool_indices)
        if np.intersect1d(labeled, pool).size:
            raise ValueError("Labeled and pool indices overlap")

        self._features = np.asarray(features)
        self._rng = rng
        nearest = np.full(len(pool), np.inf)
        _update_distances(self._features, pool, labeled, nearest)
        self._current = _Geometry(labeled, pool, nearest)
        self._pending: _Geometry | None = None

    @property
    def min_squared_distances(self) -> NDArray[np.float64]:
        """Copy of committed nearest-center distances in current pool order."""
        return self._current.nearest.copy()

    def propose(
        self, pool_indices: NDArray, batch_size: int
    ) -> NDArray[np.int64]:
        """Return ordered IDs, replaying an uncommitted proposal on retry.

        The live pool must match the committed pool including order. A retry
        after failed annotation uses no additional tie draws.
        """
        labeled, pool, nearest = self._current
        _validate_vector(pool_indices, "pool indices")
        if not np.array_equal(pool_indices, pool):
            raise ValueError("Pool out of sync with committed geometry")
        size = _batch_size(batch_size, len(pool))
        if self._pending is not None:
            batch = self._pending.labeled[len(labeled) :]
            if len(batch) != size:
                raise ValueError("Pending batch has a different size")
            return batch.copy()

        distances = nearest.copy()
        selected = np.empty(size, dtype=np.int64)
        for step in range(size):
            ties = np.flatnonzero(distances == distances.max())
            position = ties[0] if len(ties) == 1 else self._rng.choice(ties)
            selected[step] = pool[position]
            # The sentinel remains below every valid distance, even zero.
            distances[position] = -np.inf
            _update_distances(
                self._features, pool, selected[step : step + 1], distances
            )

        keep = distances >= 0
        self._pending = _Geometry(
            np.concatenate((labeled, selected)), pool[keep], distances[keep]
        )
        return selected

    def commit(self, labeled_indices: NDArray, pool_indices: NDArray) -> None:
        """Publish distances only for the exact post-acquisition IDs."""
        if self._pending is None:
            raise ValueError("No pending proposal")
        _validate_vector(labeled_indices, "labeled indices")
        _validate_vector(pool_indices, "pool indices")
        if not (
            np.array_equal(labeled_indices, self._pending.labeled)
            and np.array_equal(pool_indices, self._pending.pool)
        ):
            raise ValueError("State does not match pending proposal")
        self._current = self._pending
        self._pending = None
