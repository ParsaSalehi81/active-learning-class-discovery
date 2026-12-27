"""Training-only simulated annotation with no acquisition history."""

import numpy as np
import pytest

from al_discovery.oracle import AnnotationOracle


def test_order_private_storage_and_independent_responses() -> None:
    labels = np.array([6, 9, 2, 4, 0, 3])
    oracle = AnnotationOracle(labels)
    assert [name for name in dir(oracle) if not name.startswith("_")] == [
        "query"
    ]
    assert "array" not in repr(oracle)
    assert str(labels) not in repr(oracle)
    labels[:] = 1
    indices = np.array([5, 0, 3], dtype=np.uint32)
    response = oracle.query(indices)
    np.testing.assert_array_equal(response, [3, 6, 4])
    np.testing.assert_array_equal(indices, [5, 0, 3])
    response[:] = 5
    np.testing.assert_array_equal(oracle.query(indices), [3, 6, 4])


@pytest.mark.parametrize(
    "indices",
    [
        np.array([], dtype=int), np.array(2), np.array([[0, 1]]),
        np.array([1.5]), np.array([0.0]), np.array([False, True]),
        np.array([2, 0, 2]), np.array([-1]), np.array([10]),
        np.array([2**64 - 1], dtype=np.uint64), np.array(["1"]),
    ],
)
def test_invalid_queries(indices: np.ndarray) -> None:
    with pytest.raises(ValueError):
        AnnotationOracle(np.arange(10)).query(indices)


@pytest.mark.parametrize(
    "labels",
    [
        np.array([], dtype=int), np.array([True]), np.array([3.0]),
        np.array([[1]]), np.array([-1]), np.array([10]),
    ],
)
def test_invalid_oracle_labels(labels: np.ndarray) -> None:
    with pytest.raises(ValueError):
        AnnotationOracle(labels)
