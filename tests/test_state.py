"""Complete-batch transitions using predetermined synthetic queries."""

from unittest.mock import Mock

import numpy as np
import pytest

from al_discovery.oracle import AnnotationOracle
from al_discovery.sampling import InitialPartition, initial_partition
from al_discovery.state import ActiveLearningState

LABELS = np.arange(50_000) % 10
BATCH = np.array([4, 9, 3, 0, 5])


@pytest.fixture
def partition() -> InitialPartition:
    return initial_partition(LABELS, 3, 81)


def snapshot(state: ActiveLearningState) -> tuple:
    """Capture all visible data, including histories, before a transition."""
    return (
        state.training_size, state.initial_labeled_count,
        state.batch_size, state.annotation_budget,
        state.consumed_annotations, state.completed_rounds,
        state.labeled_indices.tolist(), state.revealed_labels.tolist(),
        state.unlabeled_indices.tolist(), state.acquired_indices.tolist(),
        state.acquired_labels.tolist(),
    )


def test_independent_states(partition: InitialPartition) -> None:
    first = ActiveLearningState(partition)
    second = ActiveLearningState(partition)
    assert snapshot(first) == snapshot(second)
    before = snapshot(second)
    for name in ("labeled_indices", "revealed_labels", "unlabeled_indices"):
        array = getattr(first, name)
        assert not np.shares_memory(array, getattr(second, name))
        assert not np.shares_memory(array, getattr(partition, name))
        with pytest.raises(ValueError):
            array.setflags(write=True)

    proposal = BATCH.copy()
    response = LABELS[proposal]
    oracle = Mock(spec=AnnotationOracle)
    oracle.query.return_value = response
    first.acquire(proposal, oracle)
    oracle.query.assert_called_once()
    np.testing.assert_array_equal(oracle.query.call_args.args[0], BATCH)
    np.testing.assert_array_equal(proposal, BATCH)
    proposal[:] = 0
    response[:] = 1
    np.testing.assert_array_equal(first.acquired_indices, BATCH)
    np.testing.assert_array_equal(first.acquired_labels, LABELS[BATCH])
    assert snapshot(second) == before
    assert snapshot(ActiveLearningState(partition)) == before
    first.validate_invariants()
    second.validate_invariants()


def test_twenty_rounds_and_exhaustion(partition: InitialPartition) -> None:
    state = ActiveLearningState(partition)
    oracle = Mock(wraps=AnnotationOracle(LABELS))
    assert state.training_size == 50_000
    assert state.initial_labeled_count == len(state.labeled_indices) == 180
    assert len(state.unlabeled_indices) == 49_820
    assert state.annotation_budget == 100
    assert state.batch_size == 5
    assert state.completed_rounds == state.consumed_annotations == 0
    assert len(state.acquired_indices) == len(state.acquired_labels) == 0
    state.validate_invariants()

    # Fixed rows 0..99 are all eligible in the cyclic regression fixture.
    batches = np.arange(100).reshape(20, 5)[:, ::-1]
    for number, batch in enumerate(batches, start=1):
        state.acquire(batch, oracle)
        state.validate_invariants()
        assert oracle.query.call_count == number
        np.testing.assert_array_equal(oracle.query.call_args.args[0], batch)
        acquired = batches[:number].flatten()
        labeled = np.concatenate((partition.labeled_indices, acquired))
        pool = np.setdiff1d(partition.unlabeled_indices, acquired)
        assert state.completed_rounds == number
        assert state.consumed_annotations == 5 * number
        assert len(state.labeled_indices) == 180 + 5 * number
        assert len(state.unlabeled_indices) == 49_820 - 5 * number
        np.testing.assert_array_equal(state.acquired_indices, acquired)
        np.testing.assert_array_equal(state.acquired_labels, LABELS[acquired])
        np.testing.assert_array_equal(state.labeled_indices, labeled)
        np.testing.assert_array_equal(state.revealed_labels, LABELS[labeled])
        np.testing.assert_array_equal(state.unlabeled_indices, pool)
        np.testing.assert_array_equal(
            np.sort(np.concatenate([labeled, pool])), np.arange(50_000)
        )

    assert len(state.labeled_indices) == 280
    assert len(state.unlabeled_indices) == 49_720
    before = snapshot(state)
    with pytest.raises(ValueError, match="exhausted"):
        state.acquire(np.arange(100, 105), oracle)
    assert oracle.query.call_count == 20
    assert snapshot(state) == before


def test_exact_pool_budget() -> None:
    labels = np.arange(15) % 10
    split = initial_partition(labels, 3, 0, initial_samples_per_class=1)
    state = ActiveLearningState(split, batch_size=3, annotation_budget=6)
    for batch in split.unlabeled_indices[::-1].reshape(2, 3):
        state.acquire(batch, AnnotationOracle(labels))
        state.validate_invariants()
    assert state.completed_rounds == 2
    assert len(state.unlabeled_indices) == 0
    assert len(state.labeled_indices) == 15


@pytest.mark.parametrize(
    ("batch", "budget"),
    [
        (0, 100), (-1, 100), (5.0, 100), (True, 100),
        (5, 0), (5, -5), (5, 100.0), (1, True), (5, 99), (5, 49_825),
    ],
)
def test_invalid_settings(
    partition: InitialPartition, batch: int, budget: int
) -> None:
    with pytest.raises(ValueError):
        ActiveLearningState(
            partition, batch_size=batch, annotation_budget=budget
        )


@pytest.mark.parametrize(
    "proposal",
    [
        np.array([], dtype=int), np.arange(10, 14), np.arange(10, 16),
        np.arange(10, 15)[:, None], np.arange(10, 15, dtype=float),
        np.arange(10, 15) + 0.1, np.zeros(5, dtype=bool),
        np.array([10, 11, 12, 13, 10]), np.array([10, 11, 12, 13, -1]),
        np.array([10, 11, 12, 13, 50_000]),
        np.array([10, 11, 12, 13, 601]),  # Initially labeled.
        np.array([10, 11, 12, 13, 9]),  # Acquired in round one.
        BATCH,
    ],
)
def test_rejected_before_query(
    partition: InitialPartition, proposal: np.ndarray
) -> None:
    state = ActiveLearningState(partition)
    state.acquire(BATCH, AnnotationOracle(LABELS))
    before = snapshot(state)
    oracle = Mock(spec=AnnotationOracle)
    with pytest.raises(ValueError):
        state.acquire(proposal, oracle)
    oracle.query.assert_not_called()
    assert snapshot(state) == before
    state.validate_invariants()


@pytest.mark.parametrize(
    "response",
    [
        None, np.arange(4), np.arange(6), np.array(3), np.arange(5)[:, None],
        np.arange(5.0), np.arange(5) + 0.5, np.zeros(5, dtype=bool),
        np.arange(5) - 1, np.arange(5) + 6, np.array([1, 2, 3, 4, np.nan]),
        np.ma.array(np.arange(5), mask=[False, True, False, False, False]),
        RuntimeError("annotation failed"),
    ],
)
def test_failed_annotation_is_atomic(
    partition: InitialPartition, response: object
) -> None:
    state = ActiveLearningState(partition)
    state.acquire(BATCH, AnnotationOracle(LABELS))
    before = snapshot(state)
    oracle = Mock(spec=AnnotationOracle)
    if isinstance(response, RuntimeError):
        oracle.query.side_effect = response
        error = RuntimeError
    else:
        oracle.query.return_value = response
        error = ValueError
    proposal = np.arange(10, 15)
    with pytest.raises(error):
        state.acquire(proposal, oracle)
    oracle.query.assert_called_once()
    assert snapshot(state) == before
    state.validate_invariants()
    state.acquire(proposal, AnnotationOracle(LABELS))
    assert state.completed_rounds == 2
    state.validate_invariants()
