"""Scalar uncertainty rankings and exhaustive farthest-first checks."""

from math import fsum, log

import numpy as np
import pytest
from numpy.typing import NDArray

from al_discovery import acquisition
from al_discovery.cache import FeatureCache

from .observe import STRATEGIES, Ids, Trace, rng_state

SCORERS = {
    "least_confidence": acquisition.least_confidence_scores,
    "margin": acquisition.margin_scores,
    "entropy": acquisition.entropy_scores,
}
SCORE_ATOL = 1e-12
DISTANCE_ATOL = 5e-14


def _reference_rng(strategy: str) -> np.random.Generator:
    key = (3, STRATEGIES.index(strategy) + 1, 1 if strategy == "random" else 2)
    sequence = np.random.SeedSequence(81, spawn_key=key)
    return np.random.Generator(np.random.PCG64(sequence))


def _score(name: str, row: NDArray) -> float:
    values = sorted(row.tolist(), reverse=True)
    if name == "least_confidence":
        return 1 - values[0]
    if name == "margin":
        return values[0] - values[1]
    assert name == "entropy"
    return -fsum(p * log(p) for p in values if p > 0)


def _ranking(
    name: str, pool: Ids, probabilities: NDArray, rng: np.random.Generator
) -> tuple[Ids, list[float]]:
    scores = [_score(name, row) for row in probabilities]
    np.testing.assert_allclose(
        SCORERS[name](probabilities), scores, atol=SCORE_ATOL, rtol=0
    )
    order = sorted(
        rng.permutation(len(pool)), key=scores.__getitem__,
        reverse=name != "margin",
    )
    return tuple(pool[i] for i in order), [scores[i] for i in order]


@pytest.mark.parametrize("name", ["random", *SCORERS])
def test_ordered_batches(name: str, forward: dict[str, Trace]) -> None:
    trace = forward[name]
    rng = _reference_rng(name)
    for i, decision in enumerate(trace.decisions):
        assert decision.before == rng_state(rng)
        pool = trace.snapshots[i].eligible
        if name == "random":
            expected = tuple(rng.choice(pool, 5, replace=False))
        else:
            probabilities = decision.probabilities
            assert probabilities is not None
            width = len(trace.snapshots[i].classes)
            assert probabilities.shape == (len(pool), width)
            ranked, scores = _ranking(name, pool, probabilities, rng)
            # Guard every adjacent top-five comparison including the cutoff.
            gaps = [abs(a - b) for a, b in zip(scores[:5], scores[1:6])]
            assert min(gaps) > 2 * SCORE_ATOL
            expected = ranked[:5]
        assert decision.batch == expected
        assert decision.after == rng_state(rng)


def test_supplied_priorities() -> None:
    values = np.array([[0.7, 0.2, 0.1], [0.4, 0.35, 0.25], [0.5, 0.5, 0.0]])
    a, b, c = pool = (392, 51, 176)
    for name, order in (
        ("least_confidence", (b, c, a)),
        ("margin", (c, b, a)),
        ("entropy", (b, a, c)),
    ):
        ranked, _ = _ranking(name, pool, values, _reference_rng(name))
        assert ranked == order
        actual = acquisition.select_uncertainty(
            np.array(pool), values, 3, name, _reference_rng(name)
        )
        assert tuple(actual) == order
    for name, expected in (
        ("least_confidence", [0.30, 0.60, 0.50]),
        ("margin", [0.50, 0.05, 0.00]),
    ):
        np.testing.assert_allclose(
            SCORERS[name](values), expected, atol=SCORE_ATOL, rtol=0
        )


@pytest.mark.parametrize("name", SCORERS)
@pytest.mark.parametrize("width", [9, 10])
def test_seeded_cutoff(name: str, width: int) -> None:
    pool = (215, 8, 320, 95, 29, 180, 398, 14)
    # Two equal leaders, one distinct row, four tied for two slots, one last.
    top = np.array([0.75, 0.5, 0.75, 0.625, 0.5, 0.75, 1.0, 0.75])
    matrix = np.zeros((len(pool), width))
    matrix[:, -2:] = np.column_stack((top, 1 - top))
    reference = _reference_rng(name)
    ranked, scores = _ranking(name, pool, matrix, reference)
    assert scores[0] == scores[1] and scores[3] == scores[6]
    actual = _reference_rng(name)
    selected = acquisition.select_uncertainty(
        np.array(pool), matrix, 5, name, actual
    )
    assert tuple(selected) == ranked[:5]
    assert rng_state(actual) == rng_state(reference)


def _nearest(
    features: NDArray, pool: list[int], centers: list[int]
) -> NDArray:
    # Bound the largest float64 difference tensor to 8 x 280 x 512.
    distances = np.empty(len(pool))
    points = features[centers]
    for start in range(0, len(pool), 8):
        rows = features[pool[start:start + 8]]
        delta = rows[:, None, :] - points[None, :, :]
        np.square(delta, out=delta)
        distances[start:start + 8] = delta.sum(axis=2).min(axis=1)
    return distances


def _greedy(
    features: NDArray, labeled: Ids, eligible: Ids, rng: np.random.Generator,
) -> tuple[Ids, NDArray]:
    centers, pool = list(labeled), list(eligible)
    for _ in range(5):
        distances = _nearest(features, pool, centers)
        maxima = np.flatnonzero(distances == max(distances))
        if len(maxima) == 1:
            runner_up = sorted(distances)[-2]
            assert distances[maxima[0]] - runner_up > 2 * DISTANCE_ATOL
            position = maxima[0]
        else:
            position = rng.choice(maxima)
        centers.append(pool.pop(position))
    return tuple(centers[-5:]), _nearest(features, pool, centers)


def test_full_greedy_geometry(
    population: FeatureCache, forward: dict[str, Trace]
) -> None:
    trace = forward["k_center"]
    features = population.partitions["train"].features.astype(np.float64)
    rng = _reference_rng("k_center")
    start = trace.snapshots[0]
    nearest = _nearest(features, list(start.eligible), list(start.labeled))
    for i, (decision, committed) in enumerate(
        zip(trace.decisions, trace.committed, strict=True)
    ):
        assert decision.before == rng_state(rng)
        np.testing.assert_allclose(
            decision.distances, nearest, atol=DISTANCE_ATOL, rtol=0
        )
        expected, nearest = _greedy(
            features, trace.snapshots[i].labeled, decision.pool, rng
        )
        assert decision.batch == expected
        assert decision.after == rng_state(rng)
        np.testing.assert_allclose(
            committed, nearest, atol=DISTANCE_ATOL, rtol=0
        )


def test_mixed_center_ties() -> None:
    # One unique antipode followed by orthogonal unit rows with exact ties.
    features = np.eye(8, 512, dtype=np.float32)
    features[4] = -features[0]
    pool = (6, 1, 4, 7, 3, 5, 2)
    reference = _reference_rng("k_center")
    expected, nearest = _greedy(
        features.astype(np.float64), (0,), pool, reference
    )
    rng = _reference_rng("k_center")
    selector = acquisition.KCenterSelector(
        features, np.array([0]), np.array(pool), rng
    )
    batch = selector.propose(np.array(pool), 5)
    assert batch[0] == 4 and tuple(batch) == expected
    assert rng_state(rng) == rng_state(reference)
    remaining = np.array([i for i in pool if i not in batch])
    selector.commit(np.r_[0, batch], remaining)
    np.testing.assert_array_equal(selector.min_squared_distances, nearest)
