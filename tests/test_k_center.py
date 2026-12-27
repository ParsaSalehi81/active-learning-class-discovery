"""Independent geometric references and incremental acquisition checks."""

from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from al_discovery import acquisition
from al_discovery.acquisition import KCenterSelector
from al_discovery.oracle import AnnotationOracle
from al_discovery.sampling import acquisition_rng, initial_partition
from al_discovery.state import ActiveLearningState


def tie_rng(seed: int = 81) -> np.random.Generator:
    return acquisition_rng(seed, 3, "k_center", "tie_breaking")


def brute_distances(
    features: np.ndarray, labeled: np.ndarray, pool: np.ndarray
) -> np.ndarray:
    """Recompute every eligible point against every center on tiny fixtures."""
    points = features[pool].astype(np.float64)
    centers = features[labeled].astype(np.float64)
    differences = points[:, None, :] - centers[None, :, :]
    return np.sum(differences**2, axis=2).min(axis=1)


def brute_sequence(
    features: np.ndarray, labeled: np.ndarray, pool: np.ndarray, count: int
) -> list[int]:
    """Solve only non-tied cases, discarding all distances after each pick."""
    result = []
    for _ in range(count):
        distances = brute_distances(features, labeled, pool)
        assert np.count_nonzero(distances == distances.max()) == 1
        position = distances.argmax()
        result.append(int(pool[position]))
        labeled = np.append(labeled, pool[position])
        pool = np.delete(pool, position)
    return result


def test_supervisor_unit_circle() -> None:
    labeled = np.array([0])
    pool = np.array([2, 5, 8, 11, 14, 17])
    angles = np.radians([0, 10, 35, 80, 155, 212, 280])
    features = np.full((18, 2), 100.0)
    features[np.r_[labeled, pool]] = np.column_stack(
        (np.cos(angles), np.sin(angles))
    )
    selector = KCenterSelector(features, labeled, pool, tie_rng())
    np.testing.assert_allclose(
        selector.min_squared_distances, 2 - 2 * np.cos(angles[1:]), atol=1e-15
    )
    np.testing.assert_array_equal(
        selector.propose(pool, 5), [11, 17, 8, 14, 5]
    )


@pytest.mark.parametrize(
    ("seed", "rows", "dimensions", "dtype"),
    [
        (1, 21, 1, np.float64),
        (42, 63, 7, np.float32),
        (123, 540, 4, np.float64),
    ],
)
def test_brute_force_across_rounds(
    seed: int, rows: int, dimensions: int, dtype: type
) -> None:
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, dimensions)).astype(dtype)
    features.setflags(write=False)
    ids = rng.permutation(rows)
    labeled, pool = ids[:4], ids[4:]
    expected = brute_sequence(features, labeled, pool, 12)
    ties = tie_rng(seed)
    before = ties.bit_generator.state
    selector = KCenterSelector(features, labeled, pool, ties)
    for size in (1, 5, 2, 4):
        distances = brute_distances(features, labeled, pool)
        np.testing.assert_allclose(
            selector.min_squared_distances, distances, rtol=1e-13
        )
        batch = selector.propose(pool, size)
        assert batch[0] == pool[distances.argmax()]
        np.testing.assert_array_equal(batch, expected[:size])
        expected = expected[size:]
        labeled = np.concatenate((labeled, batch))
        pool = pool[~np.isin(pool, batch)]
        selector.commit(labeled, pool)
        np.testing.assert_allclose(
            selector.min_squared_distances,
            brute_distances(features, labeled, pool),
            rtol=1e-13,
        )
    assert len(np.unique(labeled)) == 16
    assert ties.bit_generator.state == before


def test_incremental_smoke_twenty_batches() -> None:
    """Exercise the full center schedule on a small synthetic matrix."""
    rng = np.random.default_rng(42)
    features = rng.standard_normal((1024, 32), dtype=np.float32)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    labeled = np.arange(180)
    pool = np.arange(180, len(features))
    with patch.object(
        acquisition, "_update_distances", wraps=acquisition._update_distances
    ) as update:
        selector = KCenterSelector(features, labeled, pool, tie_rng())
        for _ in range(20):
            batch = selector.propose(pool, 5)
            labeled = np.r_[labeled, batch]
            pool = np.setdiff1d(pool, batch)
            selector.commit(labeled, pool)
        processed = [call.args[2] for call in update.call_args_list]
    assert len(np.unique(labeled)) == 280 and len(pool) == 744
    assert [len(block) for block in processed] == [180] + [1] * 100
    np.testing.assert_array_equal(np.concatenate(processed), labeled)
    np.testing.assert_allclose(
        selector.min_squared_distances[::100],
        brute_distances(features, labeled, pool[::100]),
        rtol=1e-13,
    )


def test_read_only_memory_map_and_nearby_points(tmp_path: Path) -> None:
    # Float64 dot-product subtraction can lose the entire gap at this scale.
    features = np.array([
        [1e10, 1e10], [1e10, 1e10 + 1], [1e10 + 3, 1e10], [1e10, 1e10],
    ])
    path = tmp_path / "synthetic.npy"
    np.save(path, features)
    mapped = np.load(path, mmap_mode="r")
    pool = np.array([3, 2, 1], dtype=np.uint32)
    labeled = np.array([0])
    selector = KCenterSelector(mapped, labeled, pool, tie_rng())
    assert np.shares_memory(selector._features, mapped)
    np.testing.assert_array_equal(selector.min_squared_distances, [0, 9, 1])
    batch = selector.propose(pool, 3)
    np.testing.assert_array_equal(batch, [2, 1, 3])
    np.testing.assert_array_equal(mapped, features)
    np.testing.assert_array_equal(pool, [3, 2, 1])
    np.testing.assert_array_equal(labeled, [0])


def test_duplicate_vectors_equal_maxima_and_zero_remainder() -> None:
    features = np.array([[0.0], [2.0], [-2.0], [2.0], [0.0], [0.0]])
    pool = np.array([4, 3, 1, 5, 2])
    labeled = np.array([0])
    first_ids = set()
    for seed in range(12):
        reference = tie_rng(seed)
        first = reference.choice([3, 1, 2])
        second = reference.choice([3, 1]) if first == 2 else 2
        expected = [first, second]
        remaining = pool[~np.isin(pool, expected)]
        while len(remaining) > 1:
            drawn = reference.choice(remaining)
            expected.append(drawn)
            remaining = remaining[remaining != drawn]
        expected.append(remaining[0])
        for _ in range(2):
            selector = KCenterSelector(features, labeled, pool, tie_rng(seed))
            batch = selector.propose(pool, len(pool))
            np.testing.assert_array_equal(batch, expected)
            first_ids.add(batch[0])
            empty_pool = pool[:0]
            selector.commit(np.r_[labeled, batch], empty_pool)
            assert selector.min_squared_distances.size == 0
            with pytest.raises(ValueError, match="batch_size"):
                selector.propose(empty_pool, 1)
    assert first_ids == {1, 2, 3}


def test_nearly_equal_distances_are_distinct() -> None:
    features = np.array([[0.0], [1.0], [np.nextafter(1.0, 2.0)]])
    pool = np.array([1, 2])
    rng = tie_rng()
    before = rng.bit_generator.state
    selector = KCenterSelector(features, np.array([0]), pool, rng)
    np.testing.assert_array_equal(selector.propose(pool, 1), [2])
    assert rng.bit_generator.state == before


def test_failed_annotation_and_exact_retry() -> None:
    labels = np.arange(40) % 10
    start = initial_partition(labels, 3, 81, initial_samples_per_class=1)
    state = ActiveLearningState(start, annotation_budget=10)
    features = np.zeros((40, 2))
    pool = state.unlabeled_indices
    rng = tie_rng()
    selector = KCenterSelector(features, state.labeled_indices, pool, rng)
    batch = selector.propose(pool, 5)
    after_draws = rng.bit_generator.state
    failed = Mock(spec=AnnotationOracle)
    failed.query.side_effect = RuntimeError("offline")
    with pytest.raises(RuntimeError, match="offline"):
        state.acquire(batch, failed)
    with pytest.raises(ValueError, match="does not match"):
        selector.commit(state.labeled_indices, state.unlabeled_indices)
    with pytest.raises(ValueError, match="different size"):
        selector.propose(pool, 4)
    assert len(selector.min_squared_distances) == len(pool)
    expected = batch.copy()
    batch[:] = 0
    retry = selector.propose(state.unlabeled_indices, 5)
    np.testing.assert_array_equal(retry, expected)
    assert rng.bit_generator.state == after_draws
    state.acquire(retry, AnnotationOracle(labels))
    state.validate_invariants()
    with pytest.raises(ValueError, match="out of sync"):
        selector.propose(state.unlabeled_indices, 5)
    with pytest.raises(ValueError, match="does not match"):
        selector.commit(state.labeled_indices[::-1], state.unlabeled_indices)
    with pytest.raises(ValueError, match="does not match"):
        selector.commit(state.labeled_indices, pool)
    selector.commit(state.labeled_indices, state.unlabeled_indices)
    with pytest.raises(ValueError, match="No pending"):
        selector.commit(state.labeled_indices, state.unlabeled_indices)
    with pytest.raises(ValueError, match="out of sync"):
        selector.propose(pool, 5)
    second = selector.propose(state.unlabeled_indices, 5)
    assert not np.isin(second, state.labeled_indices).any()


def test_independent_selectors_and_snapshots() -> None:
    features = np.arange(6.0)[:, None]
    labeled, pool = np.array([0]), np.arange(1, 6)
    first = KCenterSelector(features, labeled, pool, tie_rng())
    other = KCenterSelector(features, labeled, pool, tie_rng())
    labeled[:] = 1
    pool[:] = 0
    first.min_squared_distances[:] = 42
    np.testing.assert_array_equal(first.propose(np.arange(1, 6), 1), [5])
    first.commit(np.array([0, 5]), np.arange(1, 5))
    np.testing.assert_array_equal(first.min_squared_distances, [1, 4, 4, 1])
    np.testing.assert_array_equal(
        other.min_squared_distances, [1, 4, 9, 16, 25]
    )
    np.testing.assert_array_equal(other.propose(np.arange(1, 6), 1), [5])
    np.testing.assert_array_equal(features[:, 0], np.arange(6.0))


@pytest.mark.parametrize(
    "features",
    [
        np.empty((0, 2)), np.empty((2, 0)), np.ones(3), np.ones((3, 1, 1)),
        np.ones((3, 1), dtype=complex), np.ones((3, 1), dtype=bool),
        np.ma.array([[0.0], [1.0]], mask=[[False], [True]]),
        np.array([[0.0], [1.0], [np.nan]]), np.array([[0.0], [np.inf]]),
    ],
)
def test_invalid_features(features: np.ndarray) -> None:
    with pytest.raises(ValueError, match="features"):
        KCenterSelector(features, np.array([0]), np.array([1]), tie_rng())


def test_overflow_is_not_hidden_by_a_finite_nearer_center() -> None:
    features = np.array([[0.0], [1e200], [1.0]])
    with pytest.raises(FloatingPointError):
        KCenterSelector(features, np.array([0, 1]), np.array([2]), tie_rng())


@pytest.mark.parametrize(
    ("labeled", "pool"),
    [
        (np.array([], dtype=int), np.array([1])),
        (np.array([0, 0]), np.array([1])),
        (np.array([False]), np.array([1])),
        (np.array([0.0]), np.array([1])),
        (np.array([[0]]), np.array([1])),
        (np.array([-1]), np.array([1])),
        (np.array([3]), np.array([1])),
        (np.array([0]), np.array([3])),
        (np.array([0]), np.array([2**64 - 1], dtype=np.uint64)),
        (np.array([0, 1]), np.array([2, 1])),
    ],
)
def test_invalid_initial_indices(
    labeled: np.ndarray, pool: np.ndarray
) -> None:
    with pytest.raises(ValueError):
        KCenterSelector(np.ones((3, 2)), labeled, pool, tie_rng())
