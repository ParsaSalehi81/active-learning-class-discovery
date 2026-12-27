"""Supervisor fixtures and small independent mathematical checks."""

import math
from dataclasses import replace

import numpy as np
import pytest

from al_discovery.acquisition import select_random
from al_discovery.discovery import DiscoveryOutcome, discovery_outcome
from al_discovery.metrics import (
    discovery_curve,
    expected_random_cost,
    macro_f1,
    missing_class_recall,
    normalized_aulc,
    overall_accuracy,
    random_discovery_probability,
    represented_accuracy,
)


def test_supervisor_classification() -> None:
    targets = np.tile(np.arange(10), 2)
    predictions = np.array(
        [0, 1, 2, 5, 4, 5, 6, 7, 8, 9] + [1, 2, 2, 5, 4, 5, 6, 7, 8, 9]
    )
    assert overall_accuracy(targets, predictions) == 0.8
    assert represented_accuracy(targets, predictions, 3) == 8 / 9
    assert missing_class_recall(targets, predictions, 3) == 0
    assert macro_f1(targets, predictions) == pytest.approx(229 / 300)
    predictions[3] = 3
    assert missing_class_recall(targets, predictions, 3) == 0.5
    assert represented_accuracy(targets, predictions, 3) == 8 / 9


def test_fixed_labels_and_extremes() -> None:
    assert macro_f1([4, 9], [4, 9]) == 0.2
    ids = np.arange(10)
    for predicted, expected in ((ids, 1), (np.roll(ids, 1), 0)):
        assert overall_accuracy(ids, predicted) == expected
        assert macro_f1(ids, predicted) == expected
        assert missing_class_recall(ids, predicted, 0) == expected
        assert represented_accuracy(ids, predicted, 0) == expected


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [[0, 1]],
        [1],
        [True, 1],
        [1.0, 2.0],
        [1, -1],
        [10, 0],
        [np.nan, 0],
        np.ma.array([1, 2], mask=[False, True]),
    ],
)
def test_invalid_labels(bad: object) -> None:
    with pytest.raises(ValueError):
        overall_accuracy(bad, [0, 1])
    with pytest.raises(ValueError):
        macro_f1([0, 1], bad)


@pytest.mark.parametrize("missing", [True, -1, 10, 0.0, 3])
def test_missing_reference(missing: int) -> None:
    with pytest.raises(ValueError):
        missing_class_recall([0, 1], [0, 1], missing)
    with pytest.raises(ValueError):
        represented_accuracy([3, 3], [0, 1], missing)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0.67, 0.69, 0.71, 0.72, 0.73], 0.705),
        ([0.6] * 5, 0.6),
        ([0.5, 0.6, 0.7, 0.8, 0.9], 0.7),
        ([0.9, 0.8, 0.7, 0.6, 0.5], 0.7),
        ([1] * 5, 1),
        ([0] * 5, 0),
    ],
)
def test_supervisor_area(values: list[float], expected: float) -> None:
    assert normalized_aulc([0, 25, 50, 75, 100], values, 100) == pytest.approx(expected)


def test_irregular_nonmonotonic_area() -> None:
    assert normalized_aulc([0, 1, 3, 10], [0, 1, 0, 0], 10) == 0.15


@pytest.mark.parametrize(
    ("x", "y", "total"),
    [
        ([0], [1], 1),
        ([], [], 0),
        ([0, 1], [1], 1),
        ([[0, 1]], [1, 1], 1),
        ([0, 1], [[1, 1]], 1),
        ([0, 0, 2], [1] * 3, 2),
        (np.array([0, 2, 1], np.uint8), [1] * 3, 1),
        ([1, 2], [1, 1], 2),
        ([0, 1], [1, 1], 2),
        ([0, -1, 2], [1] * 3, 2),
        ([0, 1.0], [1, 1], 1),
        ([0, True], [1, 1], 1),
        ([0, 1], [0, 1], True),
        ([0, 1], [0, 1], 0),
        *[([0, 1], [0, v], 1) for v in (1.1, -0.1, True, np.inf, np.nan, "a")],
    ],
)
def test_invalid_area(x: list, y: list, total: int) -> None:
    with pytest.raises(ValueError):
        normalized_aulc(x, y, total)


def outcome(position: int | None) -> DiscoveryOutcome:
    labels = np.zeros(100, dtype=int)
    if position:
        labels[position - 1] = 3
    return discovery_outcome(labels, 3)


def test_supervisor_empirical_curve() -> None:
    runs = [outcome(i) for i in [5, 10, 10, 20, None]]
    expected = {0: 0.0, 5: 0.2, 10: 0.6, 15: 0.6, 20: 0.8, 100: 0.8}
    assert discovery_curve(runs, list(expected)) == expected
    assert np.mean([r.capped_discovery_cost for r in runs]) == 29.0
    assert discovery_curve([outcome(100), outcome(None)], [95, 100]) == {
        95: 0,
        100: 0.5,
    }


@pytest.mark.parametrize(
    "runs",
    [
        [],
        [discovery_outcome(np.array([3] * 5), 3)],
        [outcome(5), replace(outcome(10), annotation_budget=10)],
        [replace(outcome(None), discovery_cost=100)],
    ],
)
def test_invalid_outcomes(runs: list) -> None:
    with pytest.raises(ValueError):
        discovery_curve(runs, [5])


@pytest.mark.parametrize("budgets", [[], [True], [-5], [6], [105]])
def test_invalid_curve_budgets(budgets: list) -> None:
    with pytest.raises(ValueError):
        discovery_curve([outcome(None)], budgets)


def test_supervisor_random_baseline() -> None:
    # Absolute tolerance covers binary64 rounding of the log/product and sum.
    reference = {
        5: 0.41070749211885266,
        10: 0.6527537833199172,
        15: 0.7953933220468989,
        20: 0.8794470732066528,
        25: 0.9289749772923923,
        30: 0.9581572069288229,
        50: 0.9949625084171563,
        100: 0.9999747656357434,
    }
    for b, value in reference.items():
        assert random_discovery_probability(49820, 5000, b) == pytest.approx(
            value, abs=1e-14
        )
    assert expected_random_cost(49820, 5000, 100, 5) == pytest.approx(
        12.172404870974397, abs=1e-13
    )
    # A full ordering with unit batches cannot censor any of these hits.
    assert expected_random_cost(49820, 5000, 49820, 1) == pytest.approx(
        49821 / 5001, abs=1e-13
    )
    assert random_discovery_probability(10**18, 1, 1) == 1e-18


@pytest.mark.parametrize("n", [1, 4, 9, 16])
def test_exact_small_populations(n: int) -> None:
    for m in range(n + 1):
        survival = [math.comb(n - m, b) / math.comb(n, b) for b in range(n + 1)]
        for b, probability in enumerate(survival):
            assert random_discovery_probability(n, m, b) == pytest.approx(
                1 - probability, abs=1e-15
            )
            for q in range(1, b + 1):
                if b % q == 0:
                    assert expected_random_cost(n, m, b, q) == pytest.approx(
                        q * sum(survival[:b:q]), abs=1e-14
                    )


@pytest.mark.parametrize(
    "args",
    [
        (0, 0, 0),
        (3, 4, 1),
        (3, -1, 1),
        (3, 1, 4),
        (3, 1, -1),
        (True, 1, 1),
        (4, 2.0, 1),
        (4, 2, False),
    ],
)
def test_invalid_population(args: tuple) -> None:
    with pytest.raises(ValueError):
        random_discovery_probability(*args)
    with pytest.raises(ValueError):
        expected_random_cost(*args, 1)


@pytest.mark.parametrize(("b", "q"), [(5, 2), (0, 1), (2, 0), (5, True)])
def test_invalid_batches(b: int, q: int) -> None:
    with pytest.raises(ValueError):
        expected_random_cost(10, 3, b, q)


def test_uniform_selector_against_without_replacement_cdf() -> None:
    # Deterministic simulation on a tiny pool. A .04 tolerance at 4096 draws
    # exceeds five worst-case binomial standard errors, even at p = .5.
    rng = np.random.default_rng(81)
    pool = np.arange(12)
    trials = np.array([select_random(pool, 10, rng) for _ in range(4096)])
    for budget in (1, 2, 5, 10):
        observed = np.mean((trials[:, :budget] < 3).any(axis=1))
        assert observed == pytest.approx(
            random_discovery_probability(12, 3, budget), abs=0.04
        )
