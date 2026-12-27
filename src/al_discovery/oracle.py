"""Simulated training annotation, isolated by API rather than a sandbox."""

import numpy as np
from numpy.typing import NDArray

from .sampling import _snapshot, _validate_labels, _validate_vector


def _validate_query(indices: NDArray, size: int) -> None:
    _validate_vector(indices, "indices")
    if not len(indices):
        raise ValueError("Empty annotation query")
    if np.any((indices < 0) | (indices >= size)):
        raise ValueError("Training index out of bounds")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Duplicate training index")


class AnnotationOracle:
    """Hold only training labels, with no mutable acquisition history.

    Keep the oracle away from strategies. ActiveLearningState checks the
    complete batch and rejects repeat acquisitions before each query.
    """

    def __init__(self, train_labels: NDArray) -> None:
        _validate_labels(train_labels)
        if not len(train_labels):
            raise ValueError("Expected nonempty training labels")
        self._labels = _snapshot(train_labels)

    def query(self, selected_indices: NDArray) -> NDArray[np.int64]:
        """Return independent labels (B,) in requested training-row order."""
        _validate_query(selected_indices, len(self._labels))
        return self._labels[selected_indices]
