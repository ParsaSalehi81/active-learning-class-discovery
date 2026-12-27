"""Held-out classification and discovery summaries, independent of selection."""

import math
from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import f1_score

from .discovery import DiscoveryOutcome
from .sampling import _class_id, _integer, _validate_labels
from .state import _batch_settings


def _vector(values: ArrayLike) -> NDArray:
    # Mixed Python sequences can silently promote Boolean entries to integers.
    if np.ma.isMaskedArray(values) or (
        isinstance(values, (list, tuple))
        and any(isinstance(v, (bool, np.bool_)) for v in values)
    ):
        raise ValueError("Expected unmasked numeric values")
    vector = np.asarray(values)
    if vector.ndim != 1 or not vector.size:
        raise ValueError("Expected a nonempty vector")
    return vector


def _pair(targets: ArrayLike, predictions: ArrayLike) -> tuple[NDArray, NDArray]:
    actual, predicted = _vector(targets), _vector(predictions)
    _validate_labels(actual)
    _validate_labels(predicted)
    if actual.shape != predicted.shape:
        raise ValueError("Expected one prediction per target")
    return actual, predicted


def overall_accuracy(targets: ArrayLike, predictions: ArrayLike) -> float:
    """Fraction correct over all held-out examples."""
    actual, predicted = _pair(targets, predictions)
    return float(np.mean(actual == predicted))


def missing_class_recall(
    targets: ArrayLike, predictions: ArrayLike, missing_class: int
) -> float:
    """Fraction correct on initially missing targets. Undefined if absent."""
    actual, predicted = _pair(targets, predictions)
    mask = actual == _class_id(missing_class)
    if not mask.any():
        raise ValueError("Missing-class recall requires reference targets")
    return float(np.mean(predicted[mask] == missing_class))


def represented_accuracy(
    targets: ArrayLike, predictions: ArrayLike, missing_class: int
) -> float:
    """Accuracy excluding the same withheld ID even after discovery."""
    actual, predicted = _pair(targets, predictions)
    mask = actual != _class_id(missing_class)
    if not mask.any():
        raise ValueError("Represented accuracy requires reference targets")
    return float(np.mean(actual[mask] == predicted[mask]))


def macro_f1(targets: ArrayLike, predictions: ArrayLike) -> float:
    """Mean F1 across original IDs 0–9, assigning zero to undefined terms."""
    actual, predicted = _pair(targets, predictions)
    return float(
        f1_score(actual, predicted, labels=range(10), average="macro", zero_division=0)
    )


def normalized_aulc(
    budgets: ArrayLike, accuracies: ArrayLike, annotation_budget: int
) -> float:
    """Integrate checkpoint accuracy over actual label counts from 0 to B."""
    total = _integer(annotation_budget, "annotation_budget", 1)
    x, y = _vector(budgets), _vector(accuracies)
    if (
        x.dtype.kind not in "iu"
        or len(x) < 2
        or x.shape != y.shape
        or x[0] != 0
        or int(x[-1]) != total
        or np.any(x[1:] <= x[:-1])
    ):
        raise ValueError("Expected increasing integer budgets from 0 to B")
    if (
        y.dtype.kind not in "iuf"
        or not np.isfinite(y).all()
        or np.any((y < 0) | (y > 1))
    ):
        raise ValueError("Expected finite accuracies in [0, 1]")
    y = y.astype(np.float64)
    areas = np.diff(x) * ((y[:-1] + y[1:]) / 2)
    return math.fsum(areas) / total


def discovery_curve(
    outcomes: Iterable[DiscoveryOutcome],
    budgets: Sequence[int],
    *,
    batch_size: int = 5,
) -> dict[int, float]:
    """Empirical completed-batch CDF, retaining censored runs at every b."""
    runs = list(outcomes)
    if not runs or not all(isinstance(r, DiscoveryOutcome) for r in runs):
        raise ValueError("Expected discovery outcomes")
    size, total = _batch_settings(batch_size, runs[0].annotation_budget)
    costs = []
    for run in runs:
        if run.completed is not True or run.annotation_budget != total:
            raise ValueError("Expected completed outcomes at a common budget")
        cost = run.discovery_cost
        if run.discovered is True:
            cost = _integer(cost, "discovery_cost", 1)
            if cost > total or cost % size or run.right_censored:
                raise ValueError("Invalid completed discovery")
            costs.append(cost)
        elif cost is not None or not run.right_censored:
            raise ValueError("Expected a censored miss")
    curve = {}
    for value in budgets:
        b = _integer(value, "budget")
        if b > total or b % size:
            raise ValueError("Expected a completed budget within the run")
        curve[b] = sum(cost <= b for cost in costs) / len(runs)
    if not curve:
        raise ValueError("Expected at least one budget")
    return curve


def _population(
    pool_size: int, missing_count: int, budget: int
) -> tuple[int, int, int]:
    n = _integer(pool_size, "pool_size", 1)
    m = _integer(missing_count, "missing_count")
    b = _integer(budget, "budget")
    if m > n or b > n:
        raise ValueError("Missing count and budget cannot exceed the pool")
    return n, m, b


def _log_survival(n: int, m: int, b: int) -> float:
    if b > n - m:
        return -math.inf
    # Interchanging m and b leaves the no-hit probability unchanged.
    draws, hits = min(m, b), max(m, b)
    return math.fsum(
        math.log1p(-hits / remaining)
        if 2 * hits <= remaining
        else math.log((remaining - hits) / remaining)
        for remaining in range(n, n - draws, -1)
    )


def random_discovery_probability(
    pool_size: int, missing_count: int, budget: int
) -> float:
    """Probability of at least one hit in b uniform draws without replacement."""
    n, m, b = _population(pool_size, missing_count, budget)
    if not m or not b:
        return 0.0
    return -math.expm1(_log_survival(n, m, b))


def expected_random_cost(
    pool_size: int, missing_count: int, annotation_budget: int, batch_size: int
) -> float:
    """Expected capped completed-batch cost via pre-batch survival."""
    q, total = _batch_settings(batch_size, annotation_budget)
    n, m, _ = _population(pool_size, missing_count, total)
    if not m:
        return float(total)
    # Update survival once per batch, stopping after the last possible miss.
    survival = 1.0
    terms = [survival]
    for b in range(q, min(total, n - m + 1), q):
        survival *= math.exp(_log_survival(n - b + q, m, q))
        terms.append(survival)
    return q * math.fsum(terms)
