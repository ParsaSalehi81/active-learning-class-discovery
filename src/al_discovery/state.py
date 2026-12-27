"""Learner-visible training rows and complete, ordered batch transitions."""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .oracle import AnnotationOracle, _validate_query
from .sampling import (
    InitialPartition,
    _integer,
    _snapshot,
    _validate_labels,
    _validate_partition,
)


def _batch_settings(
    batch_size: int, annotation_budget: int
) -> tuple[int, int]:
    batch_size = _integer(batch_size, "batch_size", 1)
    annotation_budget = _integer(annotation_budget, "annotation_budget", 1)
    if annotation_budget % batch_size:
        raise ValueError("Annotation budget must be divisible by batch size")
    return batch_size, annotation_budget


class _Rows(NamedTuple):
    labeled: NDArray[np.int64]
    labels: NDArray[np.int64]
    pool: NDArray[np.int64]


class ActiveLearningState:
    """One strategy's independent state, with read-only NumPy vectors.

    Labeled rows start with the initial set. Their suffix is the acquisition
    history, so labels, indices and counters have one source of truth.
    """

    def __init__(
        self,
        partition: InitialPartition,
        *,
        batch_size: int = 5,
        annotation_budget: int = 100,
    ) -> None:
        self._batch_size, self._annotation_budget = _batch_settings(
            batch_size, annotation_budget
        )
        if not isinstance(partition, InitialPartition):
            raise TypeError("Expected an InitialPartition")
        pool_size = len(partition.unlabeled_indices)
        if pool_size < self.annotation_budget:
            raise ValueError("Insufficient pool for annotation budget")
        self._initial_count = len(partition.labeled_indices)
        self._training_size = self._initial_count + pool_size
        self._rows = _Rows(
            _snapshot(partition.labeled_indices),
            _snapshot(partition.revealed_labels),
            _snapshot(partition.unlabeled_indices),
        )
        self.validate_invariants()

    @property
    def training_size(self) -> int:
        """Original number of training rows."""
        return self._training_size

    @property
    def initial_labeled_count(self) -> int:
        """Number of revealed labels excluded from annotation cost."""
        return self._initial_count

    @property
    def batch_size(self) -> int:
        """Number of queries required per round."""
        return self._batch_size

    @property
    def annotation_budget(self) -> int:
        """Total allowed annotations beyond initialization."""
        return self._annotation_budget

    @property
    def labeled_indices(self) -> NDArray[np.int64]:
        """Original training indices in labeling order."""
        return self._rows.labeled.view()

    @property
    def revealed_labels(self) -> NDArray[np.int64]:
        """Original class IDs aligned with labeled_indices."""
        return self._rows.labels.view()

    @property
    def unlabeled_indices(self) -> NDArray[np.int64]:
        """Remaining eligible training indices in ascending order."""
        return self._rows.pool.view()

    @property
    def acquired_indices(self) -> NDArray[np.int64]:
        """Additional training indices in selection order."""
        return self._rows.labeled[self._initial_count :]

    @property
    def acquired_labels(self) -> NDArray[np.int64]:
        """Revealed IDs aligned with acquired_indices."""
        return self._rows.labels[self._initial_count :]

    @property
    def consumed_annotations(self) -> int:
        """Additional labels received in completed batches."""
        return len(self._rows.labeled) - self._initial_count

    @property
    def completed_rounds(self) -> int:
        """Number of complete acquisition batches."""
        return self.consumed_annotations // self.batch_size

    def validate_invariants(self) -> None:
        """Check full coverage, uniqueness, alignment and budget accounting."""
        _validate_partition(*self._rows, self.training_size)
        consumed = self.consumed_annotations
        if (
            not 0 <= consumed <= self.annotation_budget
            or consumed != self.completed_rounds * self.batch_size
            or len(self.acquired_indices) != consumed
            or len(self.acquired_labels) != consumed
        ):
            raise ValueError("Inconsistent acquisition history or budget")

    def acquire(
        self, selected_indices: NDArray, oracle: AnnotationOracle
    ) -> None:
        """Validate an ordered batch, query once and apply all changes."""
        remaining = self.annotation_budget - self.consumed_annotations
        if remaining < self.batch_size:
            raise ValueError("Annotation budget exhausted")
        _validate_query(selected_indices, self.training_size)
        if len(selected_indices) != self.batch_size:
            raise ValueError("Expected one complete batch")
        selected = _snapshot(selected_indices)
        pool = self._rows.pool
        positions = np.searchsorted(pool, selected)
        if np.any(positions == len(pool)) or not np.array_equal(
            pool[positions], selected
        ):
            raise ValueError("Cannot acquire an already labeled sample")

        labels = oracle.query(selected.view())
        _validate_labels(labels)
        if len(labels) != self.batch_size:
            raise ValueError("Expected one oracle label per selected index")
        labels = labels.astype(np.int64, copy=False)

        # Removing distinct eligible rows preserves coverage and pool order.
        # Publish only after all three replacement arrays have been built.
        self._rows = _Rows(
            _snapshot(np.concatenate((self._rows.labeled, selected))),
            _snapshot(np.concatenate((self._rows.labels, labels))),
            _snapshot(np.delete(pool, positions)),
        )
