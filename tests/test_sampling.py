"""Offline regression checks for paired starts and stable PCG64 streams."""

from dataclasses import fields

import numpy as np
import pytest

from al_discovery.sampling import (
    InitialPartition,
    acquisition_rng,
    initial_partition,
)


def reference_split(
    labels: np.ndarray, missing: int, seed: int, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the Phase 5 reference directly, independently of project code."""
    rng = np.random.Generator(np.random.PCG64(seed))
    classes = np.arange(10)
    initial = np.sort(
        np.concatenate([
            rng.choice(np.flatnonzero(labels == c), count, replace=False)
            for c in classes[classes != missing]
        ])
    )
    return initial, np.setdiff1d(np.arange(len(labels)), initial)


def test_supervisor_cyclic_fixture() -> None:
    labels = np.arange(50_000) % 10
    split = initial_partition(labels, missing_class=3, seed=81)
    initial = split.labeled_indices
    assert len(initial) == 180
    assert initial[:10].tolist() == [
        601, 805, 885, 905, 1328, 1517, 1609, 1641, 1968, 1990,
    ]
    assert initial[-5:].tolist() == [48525, 48961, 48982, 49821, 49992]
    assert initial.sum() == 4_353_750
    expected, pool = reference_split(labels, 3, 81, 20)
    np.testing.assert_array_equal(initial, expected)
    np.testing.assert_array_equal(split.unlabeled_indices, pool)


@pytest.mark.parametrize("missing", range(10))
def test_paired_production_size_starts(missing: int) -> None:
    labels = np.random.default_rng(42).permutation(np.arange(50_000) % 10)
    before = labels.copy()
    split = initial_partition(labels, missing, 123)
    repeat = initial_partition(labels, missing, 123)
    different = initial_partition(labels, missing, 81)
    expected, pool = reference_split(labels, missing, 123, 20)
    initial = split.labeled_indices
    assert len(initial) == 180
    assert len(split.unlabeled_indices) == 49_820
    np.testing.assert_array_equal(labels, before)
    np.testing.assert_array_equal(initial, expected)
    np.testing.assert_array_equal(split.unlabeled_indices, pool)
    np.testing.assert_array_equal(repeat.labeled_indices, initial)
    np.testing.assert_array_equal(repeat.unlabeled_indices, pool)
    assert not np.array_equal(different.labeled_indices, initial)
    np.testing.assert_array_equal(split.revealed_labels, before[initial])
    counts = np.full(10, 20)
    counts[missing] = 0
    np.testing.assert_array_equal(
        np.bincount(split.revealed_labels, minlength=10), counts
    )
    assert np.count_nonzero(before[pool] == missing) == 5000
    np.testing.assert_array_equal(
        np.sort(np.concatenate([initial, pool])), np.arange(50_000)
    )


def test_small_split_owns_only_read_only_learner_arrays() -> None:
    labels = np.tile(np.arange(10, dtype=np.uint8)[::-1], 4)
    split = initial_partition(
        labels, 0, np.int64(0), initial_samples_per_class=2
    )
    initial, pool = reference_split(labels, 0, 0, 2)
    assert len(initial) == 18
    assert {field.name for field in fields(split)} == {
        "labeled_indices", "revealed_labels", "unlabeled_indices",
    }
    for array, expected in (
        (split.labeled_indices, initial),
        (split.revealed_labels, labels[initial]),
        (split.unlabeled_indices, pool),
    ):
        np.testing.assert_array_equal(array, expected)
        assert not np.shares_memory(array, labels)
        assert not array.flags.writeable
    assert labels.flags.writeable


@pytest.mark.parametrize(
    "labels",
    [
        np.array([], dtype=int), np.arange(10)[:, None], np.arange(10.0),
        np.arange(10).astype(bool), np.arange(10) - 1, np.arange(11),
        np.delete(np.arange(10), 3), np.delete(np.arange(10), 4),
    ],
)
def test_invalid_training_labels(labels: np.ndarray) -> None:
    with pytest.raises(ValueError):
        initial_partition(labels, 3, 81, initial_samples_per_class=1)


def test_insufficient_class_size() -> None:
    with pytest.raises(ValueError, match="class 9"):
        initial_partition(np.arange(199) % 10, 3, 81)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("seed", -1), ("seed", 3.0), ("seed", True), ("seed", np.bool_(False)),
        ("missing_class", -1), ("missing_class", 10), ("missing_class", 2.0),
        ("missing_class", False), ("initial_samples_per_class", 0),
        ("initial_samples_per_class", -1), ("initial_samples_per_class", 1.5),
        ("initial_samples_per_class", True),
    ],
)
def test_bad_initial_settings(name: str, value: int | float) -> None:
    options = dict(seed=81, missing_class=3, initial_samples_per_class=1)
    options[name] = value
    with pytest.raises(ValueError, match=name):
        initial_partition(np.arange(20) % 10, **options)


@pytest.mark.parametrize(
    ("labeled", "labels", "pool"),
    [
        (np.arange(9), np.arange(8), np.arange(9, 12)),
        (np.arange(9), np.zeros(9, dtype=int), np.arange(9, 12)),
        (np.arange(9), np.arange(9), np.array([8, 10, 11])),
        (np.arange(9), np.arange(9), np.array([9, 9, 10])),
        (np.arange(9), np.arange(9), np.array([9, 10, 12])),
        (np.arange(9), np.arange(9), np.array([11, 10, 9])),
        (np.arange(9)[::-1], np.arange(9), np.arange(9, 12)),
        (np.arange(9) % 8, np.arange(9), np.arange(9, 12)),
    ],
)
def test_invalid_partition(
    labeled: np.ndarray, labels: np.ndarray, pool: np.ndarray
) -> None:
    with pytest.raises(ValueError):
        InitialPartition(labeled, labels, pool)


def test_independent_purposes_and_initialization() -> None:
    labels = np.arange(500) % 10
    initial = initial_partition(labels, 3, 81)
    random = acquisition_rng(81, 3, "random", "random_acquisition")
    repeat = acquisition_rng(81, 3, "random", "random_acquisition")
    ties = acquisition_rng(81, 3, "random", "tie_breaking")
    assert random is not repeat
    assert isinstance(random.bit_generator, np.random.PCG64)
    assert not np.array_equal(ties.random(8), random.random(8))
    repeat.random(8)
    ties.random(500)
    np.testing.assert_array_equal(random.random(12), repeat.random(12))
    after = initial_partition(labels, 3, 81)
    np.testing.assert_array_equal(
        after.labeled_indices, initial.labeled_indices
    )


def test_stable_stream_ids_and_execution_order() -> None:
    strategies = [
        "random", "least_confidence", "margin", "entropy", "k_center",
    ]
    purposes = ["random_acquisition", "tie_breaking"]
    keys = [(s, p) for s in strategies for p in purposes]
    forward = {
        key: acquisition_rng(81, 3, *key).random(8) for key in keys
    }
    assert len({tuple(values) for values in forward.values()}) == len(keys)
    for strategy, purpose in reversed(keys):
        actual = acquisition_rng(81, 3, strategy, purpose).random(8)
        np.testing.assert_array_equal(actual, forward[strategy, purpose])
        key = (3, strategies.index(strategy) + 1, purposes.index(purpose) + 1)
        sequence = np.random.SeedSequence(81, spawn_key=key)
        expected = np.random.Generator(np.random.PCG64(sequence))
        np.testing.assert_array_equal(actual, expected.random(8))
    for seed, missing in [(81, 4), (42, 3)]:
        other = acquisition_rng(seed, missing, "entropy", "tie_breaking")
        assert not np.array_equal(
            other.random(8), forward["entropy", "tie_breaking"]
        )


@pytest.mark.parametrize(
    ("seed", "missing", "strategy", "purpose"),
    [
        (-1, 3, "random", "tie_breaking"), (True, 3, "random", "tie_breaking"),
        (81, 10, "random", "tie_breaking"),
        (81, False, "random", "tie_breaking"),
        (81, 3, "unknown", "tie_breaking"), (81, 3, "random", "unknown"),
    ],
)
def test_invalid_stream(
    seed: int, missing: int, strategy: str, purpose: str
) -> None:
    with pytest.raises(ValueError):
        acquisition_rng(seed, missing, strategy, purpose)
