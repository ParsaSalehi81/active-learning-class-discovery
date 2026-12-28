"""Recount classification and first hits independently of record checks."""

from dataclasses import replace
from math import fsum
from unittest.mock import patch

import numpy as np
import pytest
from numpy.typing import NDArray

from al_discovery import metrics
from al_discovery.cache import FeatureCache
from al_discovery.records import Checkpoint

from .observe import STRATEGIES, Ids, Trace, after_split

ATOL = 1e-12


def _counts(targets: NDArray, predictions: Ids) -> tuple[float, ...]:
    predicted = np.asarray(predictions)
    assert predicted.shape == targets.shape
    correct = targets == predicted
    scores = []
    for label in range(10):
        actual = targets == label
        positive = predicted == label
        tp = int(np.count_nonzero(actual & positive))
        fp = int(np.count_nonzero(~actual & positive))
        fn = int(np.count_nonzero(actual & ~positive))
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    missing = targets == 3
    return (
        np.count_nonzero(correct) / len(targets),
        np.count_nonzero(correct & ~missing) / np.count_nonzero(~missing),
        np.count_nonzero(correct & missing) / np.count_nonzero(missing),
        fsum(scores) / 10,
    )


def _area(budgets: list[int], accuracy: list[float]) -> float:
    assert len(budgets) == len(accuracy) and budgets[0] == 0
    return fsum(
        (budgets[i] - budgets[i - 1]) * (accuracy[i - 1] + accuracy[i]) / 2
        for i in range(1, len(budgets))
    ) / budgets[-1]


def _check_point(
    point: Checkpoint, targets: NDArray, predictions: Ids
) -> float:
    expected = _counts(targets, predictions)
    actual = (
        point.accuracy,
        metrics.represented_accuracy(targets, predictions, 3),
        point.missing_recall,
        point.macro_f1,
    )
    reference = pytest.approx(expected, abs=ATOL, rel=0)
    assert actual == reference, "checkpoint metrics"
    return expected[0]


def _check_discovery(trace: Trace) -> None:
    labels = trace.snapshots[-1].revealed[180:]
    assert len(labels) == 100
    position = next((i for i, y in enumerate(labels, 1) if y == 3), None)
    step = (position + 4) // 5 if position else None
    cost = step * 5 if step else None
    result = trace.record.discovery
    assert result.annotation_budget == 100 and result.completed is True
    assert result.discovered is (position is not None)
    assert result.right_censored is (position is None)
    assert result.discovery_position == position
    assert result.discovery_round == step
    assert result.discovery_cost == cost
    assert result.capped_discovery_cost == (100 if cost is None else cost)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_checkpoint_reconstruction(
    population: FeatureCache, forward: dict[str, Trace], strategy: str
) -> None:
    trace = forward[strategy]
    targets = population.partitions["test"].labels
    budgets = [p.annotations for p in trace.record.checkpoints]
    assert budgets == list(range(0, 101, 5))
    pairs = zip(trace.record.checkpoints, trace.snapshots, strict=True)
    accuracy = [
        _check_point(point, targets, view.predictions)
        for point, view in pairs
    ]
    area = _area(budgets, accuracy)
    assert trace.record.naulc == pytest.approx(area, abs=ATOL, rel=0)
    _check_discovery(trace)


def _controlled_labels(
    population: FeatureCache, reference: Trace, position: int | None
) -> NDArray:
    # Preserve class counts by swapping targets out of the known random path,
    # then put one back at the requested position. No forced selector outputs.
    path = reference.record.acquired_indices
    remaining = reference.snapshots[-1].eligible
    labels = population.partitions["train"].labels.copy()
    donors = iter(i for i in remaining if labels[i] != 3)
    for i in path:
        if labels[i] == 3:
            j = next(donors)
            labels[i], labels[j] = labels[j], labels[i]
    if position is not None:
        i = path[position - 1]
        j = next(j for j in remaining if labels[j] == 3)
        labels[i], labels[j] = labels[j], labels[i]
    assert np.bincount(labels).tolist() == [40] * 10
    return labels


def test_failure_at_full_budget(
    population: FeatureCache, forward: dict[str, Trace]
) -> None:
    labels = _controlled_labels(population, forward["random"], None)
    # Force summary failure after all 100 non-target replies.
    with (
        patch("al_discovery.experiment.normalized_aulc",
              side_effect=RuntimeError("area failed")) as area,
        pytest.raises(RuntimeError, match="area failed"),
    ):
        after_split("random", population, labels)
    assert area.call_args.args[0] == list(range(0, 101, 5))


@pytest.mark.parametrize(
    ("position", "step", "cost"),
    [
        (1, 1, 5), (5, 1, 5), (6, 2, 10), (49, 10, 50), (50, 10, 50),
        (51, 11, 55), (95, 19, 95), (96, 20, 100), (99, 20, 100),
        (100, 20, 100), (None, None, None),
    ],
)
def test_discovery_boundaries(
    population: FeatureCache, forward: dict[str, Trace],
    position: int | None, step: int | None, cost: int | None,
) -> None:
    reference = forward["random"]
    labels = _controlled_labels(population, reference, position)
    trace = after_split("random", population, labels)
    assert trace.record.acquired_indices == reference.record.acquired_indices
    _check_discovery(trace)
    result = trace.record.discovery
    assert result.discovery_position == position
    assert result.discovery_round == step
    assert result.discovery_cost == cost
    assert result.right_censored is (position is None)


@pytest.mark.parametrize(
    ("predictions", "expected"),
    [
        ((0, 1, 2, 5, 4, 5, 6, 7, 8, 9), (0.9, 1.0, 0.0, 13 / 15)),
        (tuple(range(10)), (1.0, 1.0, 1.0, 1.0)),
    ],
)
def test_supplied_classification(
    predictions: Ids, expected: tuple[float, ...]
) -> None:
    targets = np.arange(10)
    reference = pytest.approx(expected, abs=ATOL, rel=0)
    assert _counts(targets, predictions) == reference
    actual = (
        metrics.overall_accuracy(targets, predictions),
        metrics.represented_accuracy(targets, predictions, 3),
        metrics.missing_class_recall(targets, predictions, 3),
        metrics.macro_f1(targets, predictions),
    )
    assert actual == reference


def test_supplied_trapezoids() -> None:
    x, y = [0, 5, 10, 15, 20], [0.60, 0.65, 0.64, 0.70, 0.71]
    expected = pytest.approx(0.66125, abs=ATOL, rel=0)
    assert _area(x, y) == expected
    assert metrics.normalized_aulc(x, y, 20) == expected


def test_metric_corruption_detected(
    population: FeatureCache, forward: dict[str, Trace]
) -> None:
    trace = forward["random"]
    point = trace.record.checkpoints[0]
    corrupt = replace(point, macro_f1=point.macro_f1 - 1e-6)
    with pytest.raises(AssertionError, match="checkpoint metrics"):
        _check_point(
            corrupt, population.partitions["test"].labels,
            trace.snapshots[0].predictions,
        )
