"""Offline score, ordering and paired-state checks for acquisition."""

import numpy as np
import pytest

from al_discovery.acquisition import (
    KCenterSelector,
    entropy_scores,
    least_confidence_scores,
    margin_scores,
    select_random,
    select_uncertainty,
)
from al_discovery.discovery import discovery_outcome
from al_discovery.oracle import AnnotationOracle
from al_discovery.sampling import acquisition_rng, initial_partition
from al_discovery.state import ActiveLearningState

POOL = np.array([2, 5, 8, 11, 14, 17])
PROBABILITIES = np.array([
    [0.49, 0.48, 0.03],
    [0.44, 0.32, 0.24],
    [0.46, 0.44, 0.10],
    [0.65, 0.30, 0.05],
    [0.50, 0.25, 0.25],
    [1.00, 0.00, 0.00],
], dtype=np.float64)
SCORERS = {
    "least_confidence": least_confidence_scores,
    "margin": margin_scores,
    "entropy": entropy_scores,
}


def test_supervisor_uncertainty_scores() -> None:
    expected = {
        "least_confidence": [0.51, 0.56, 0.54, 0.35, 0.50, 0.00],
        "margin": [0.01, 0.12, 0.02, 0.35, 0.25, 1.00],
        "entropy": [
            0.8070433860180533,
            1.068358338884637,
            0.9486931953796682,
            0.7909873504355756,
            1.0397207708399179,
            0.0,
        ],
    }
    for strategy, scorer in SCORERS.items():
        values = PROBABILITIES.copy()
        with np.errstate(all="raise"):
            scores = scorer(values)
        assert scores.shape == (6,) and scores.dtype.kind == "f"
        np.testing.assert_allclose(
            scores, expected[strategy], rtol=0, atol=1e-15
        )
        np.testing.assert_array_equal(values, PROBABILITIES)


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        ("least_confidence", [5, 8, 2]),
        ("margin", [2, 8, 5]),
        ("entropy", [5, 14, 8]),
    ],
)
def test_supervisor_order_and_row_mapping(
    strategy: str, expected: list[int]
) -> None:
    for order in (np.arange(6), np.array([4, 2, 3, 5, 0, 1])):
        pool = POOL[order]
        values = PROBABILITIES[order]
        rng = acquisition_rng(81, 3, strategy, "tie_breaking")
        batch = select_uncertainty(pool, values, 3, strategy, rng)
        np.testing.assert_array_equal(batch, expected)
        np.testing.assert_array_equal(pool, POOL[order])
        np.testing.assert_array_equal(values, PROBABILITIES[order])


def test_supervisor_random_and_continuing_stream() -> None:
    rng = acquisition_rng(81, 3, "random", "random_acquisition")
    reference = acquisition_rng(81, 3, "random", "random_acquisition")
    repeat = acquisition_rng(81, 3, "random", "random_acquisition")
    pool = POOL.copy()
    for size in (3, 2, 1):
        before = pool.copy()
        batch = select_random(pool, np.int64(size), rng)
        if size == 3:
            np.testing.assert_array_equal(batch, [11, 5, 17])
        np.testing.assert_array_equal(pool, before)
        np.testing.assert_array_equal(batch, select_random(pool, size, repeat))
        np.testing.assert_array_equal(
            batch, reference.choice(pool, size=size, replace=False)
        )
        assert batch.shape == (size,) and batch.dtype.kind in "iu"
        assert len(np.unique(batch)) == size
        assert np.isin(batch, pool).all()
        pool = np.setdiff1d(pool, batch)
    assert rng.bit_generator.state == reference.bit_generator.state


@pytest.mark.parametrize("classes", [2, 3, 9, 10])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_extremes_and_column_invariance(classes: int, dtype: type) -> None:
    values = np.full((2, classes), 1 / classes, dtype=dtype)
    values[1] = 0
    values[1, -1] = 1
    values.setflags(write=False)
    with np.errstate(all="raise"):
        entropy = entropy_scores(values)
    assert entropy[1] == 0
    assert entropy[0] == pytest.approx(np.log(classes))
    np.testing.assert_array_equal(margin_scores(values), [0, 1])
    np.testing.assert_allclose(
        least_confidence_scores(values), [1 - 1 / classes, 0]
    )
    rng = np.random.default_rng(42)
    rows = rng.dirichlet(np.ones(classes), size=20)
    permuted = rows[:, rng.permutation(classes)]
    assert np.all(entropy_scores(rows) < np.log(classes))
    for scorer in SCORERS.values():
        np.testing.assert_allclose(scorer(rows), scorer(permuted), atol=1e-15)


@pytest.mark.parametrize("strategy", SCORERS)
def test_exact_ties_inside_batch_and_at_cutoff(strategy: str) -> None:
    # IDs 14 and 5 tie for first. One of 2, 17 and 11 takes the last slot.
    pool = np.array([2, 14, 17, 8, 5, 11])
    leading = np.array([0.75, 0.5, 0.75, 1.0, 0.5, 0.75])
    values = np.column_stack((leading, 1 - leading))
    orders = set()
    for seed in range(12):
        reference = acquisition_rng(seed, 3, strategy, "tie_breaking")
        shuffled = pool[reference.permutation(len(pool))]
        first = [i for i in shuffled if i in (14, 5)]
        last = next(i for i in shuffled if i in (2, 17, 11))
        for _ in range(2):
            rng = acquisition_rng(seed, 3, strategy, "tie_breaking")
            actual = select_uncertainty(pool, values, 3, strategy, rng)
            np.testing.assert_array_equal(actual, [*first, last])
            orders.add(tuple(actual))
    assert len({order[0] for order in orders}) == 2
    assert len({order[-1] for order in orders}) == 3


@pytest.mark.parametrize("strategy", SCORERS)
def test_close_but_distinct_priorities(strategy: str) -> None:
    leading = np.array([0.7 + 1e-13, 0.7 - 1e-13, 0.7])
    values = np.column_stack((leading, 1 - leading))
    for seed in range(5):
        rng = acquisition_rng(seed, 3, strategy, "tie_breaking")
        batch = select_uncertainty(POOL[:3], values, 3, strategy, rng)
        np.testing.assert_array_equal(batch, [5, 8, 2])


@pytest.mark.parametrize(
    "values",
    [
        np.empty((0, 2)), np.empty((2, 0)), np.ones((1, 1)),
        np.array(0.5), np.array([0.5, 0.5]), np.ones((1, 2, 1)),
        np.array([[1, 0]]), np.array([[True, False]]),
        np.array([[0.5j, 0.5]]), np.ma.array([[0.5, 0.5]], mask=[[0, 1]]),
        np.array([[np.nan, 0.5]]), np.array([[np.inf, 0.0]]),
        np.array([[-1e-12, 1.0]]), np.array([[0.0, 1 + 1e-12]]),
        np.array([[0.5, 0.5], [0.5, 0.5 - 2e-8]]),
        np.array([[0.5, 0.5 + 2e-8]]),
    ],
)
def test_invalid_probabilities(values: np.ndarray) -> None:
    for scorer in SCORERS.values():
        with pytest.raises(ValueError):
            scorer(values)


def test_row_sum_tolerance_does_not_change_probabilities() -> None:
    values = np.array([[0.5, 0.5 - 5e-9]])
    np.testing.assert_array_equal(least_confidence_scores(values), [0.5])
    np.testing.assert_array_equal(margin_scores(values), [0.5 - values[0, 1]])


@pytest.mark.parametrize(
    "pool",
    [
        np.array([], dtype=int), np.array(0), np.array([[2, 5]]),
        np.array([1.0, 2.0]), np.array([True]), np.array([1, 1]),
        np.array([-1]), np.ma.array([1, 2], mask=[False, True]),
    ],
)
def test_invalid_pool(pool: np.ndarray) -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        select_random(pool, 1, rng)
    with pytest.raises(ValueError):
        select_uncertainty(pool, PROBABILITIES, 1, "entropy", rng)
    with pytest.raises(ValueError):
        KCenterSelector(np.zeros((10, 2)), np.array([0]), pool, rng)


@pytest.mark.parametrize("size", [0, -1, 7, 2.0, True, np.bool_(True)])
def test_invalid_batch_size(size: int | float) -> None:
    rng = np.random.default_rng(0)
    selector = KCenterSelector(np.zeros((18, 2)), np.array([0]), POOL, rng)
    before = rng.bit_generator.state
    with pytest.raises(ValueError, match="batch_size"):
        select_random(POOL, size, rng)
    with pytest.raises(ValueError, match="batch_size"):
        select_uncertainty(POOL, PROBABILITIES, size, "entropy", rng)
    with pytest.raises(ValueError, match="batch_size"):
        selector.propose(POOL, size)
    assert rng.bit_generator.state == before


def test_invalid_generators_and_uncertainty_settings() -> None:
    with pytest.raises(ValueError, match="Generator"):
        select_random(POOL, 1, None)
    with pytest.raises(ValueError, match="Generator"):
        select_uncertainty(POOL, PROBABILITIES, 1, "margin", 81)
    with pytest.raises(ValueError, match="Generator"):
        KCenterSelector(np.ones((18, 1)), np.array([0]), POOL, True)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="strategy"):
        select_uncertainty(POOL, PROBABILITIES, 1, "random", rng)
    with pytest.raises(ValueError, match="row"):
        select_uncertainty(POOL, PROBABILITIES[:-1], 1, "margin", rng)


def test_paired_two_batch_transitions_in_both_execution_orders() -> None:
    labels = np.arange(60) % 10
    start = initial_partition(labels, 3, 81, initial_samples_per_class=2)
    oracle = AnnotationOracle(labels)
    initial = start.labeled_indices.copy()
    revealed = start.revealed_labels.copy()
    original_pool = start.unlabeled_indices.copy()
    features = np.random.default_rng(42).normal(size=(60, 4))
    strategies = ["random", *SCORERS, "k_center"]

    def exercise(strategy: str) -> list[int]:
        state = ActiveLearningState(start, annotation_budget=10)
        purpose = (
            "random_acquisition" if strategy == "random" else "tie_breaking"
        )
        rng = acquisition_rng(81, 3, strategy, purpose)
        if strategy == "k_center":
            selector = KCenterSelector(
                features, state.labeled_indices, state.unlabeled_indices, rng
            )
        history = []
        for _ in range(2):
            pool = state.unlabeled_indices
            if strategy == "random":
                batch = select_random(pool, 5, rng)
            elif strategy == "k_center":
                batch = selector.propose(pool, 5)
            else:
                # A tied prediction for every row, using observed K only.
                classes = len(np.unique(state.revealed_labels))
                values = np.full((len(pool), classes), 1 / classes)
                batch = select_uncertainty(pool, values, 5, strategy, rng)

            assert batch.shape == (5,) and batch.dtype.kind in "iu"
            assert len(np.unique(batch)) == 5 and np.isin(batch, pool).all()
            history.extend(batch.tolist())
            state.acquire(batch, oracle)
            if strategy == "k_center":
                selector.commit(state.labeled_indices, state.unlabeled_indices)
            state.validate_invariants()
            np.testing.assert_array_equal(state.acquired_indices, history)
            np.testing.assert_array_equal(
                state.acquired_labels, labels[history]
            )
            np.testing.assert_array_equal(
                state.unlabeled_indices, np.setdiff1d(original_pool, history)
            )
            np.testing.assert_array_equal(
                state.labeled_indices, np.concatenate((initial, history))
            )
        outcome = discovery_outcome(
            state.acquired_labels, 3, annotation_budget=10
        )
        assert outcome.completed and len(set(history)) == 10
        assert outcome.right_censored == (3 not in labels[history])
        return history

    forward = {name: exercise(name) for name in strategies}
    assert forward == {name: exercise(name) for name in reversed(strategies)}
    np.testing.assert_array_equal(start.labeled_indices, initial)
    np.testing.assert_array_equal(start.revealed_labels, revealed)
    np.testing.assert_array_equal(start.unlabeled_indices, original_pool)
