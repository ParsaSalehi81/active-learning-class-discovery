"""Small independent numerical examples for the descriptive extensions."""

from types import SimpleNamespace

import numpy as np
import pytest

from al_discovery.efficiency import (
    decompose_runtime,
    pareto_membership,
    runtime_efficiency,
)
from al_discovery.exploratory import associations


def _observation(
    missing: int, count: int, accuracy: float, cost: int = 5
) -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(missing_class=missing),
        discovery=SimpleNamespace(
            capped_discovery_cost=cost, right_censored=count == 0,
        ),
        checkpoints=[SimpleNamespace(
            acquired_missing_count=count, accuracy=accuracy,
            missing_recall=1 - accuracy if count else 0,
        )],
        naulc=0.1,
    )


def _association(
    runs: list[SimpleNamespace],
    method: str = "within_class",
    predictor: str = "final_acquired_missing_count",
    outcome: str = "final_accuracy",
) -> dict:
    row, = (
        row for row in associations("margin", runs)
        if row["method"] == method and row["predictor"] == predictor
        and row["outcome"] == outcome
    )
    return row


def test_center_before_pooling() -> None:
    counts = [1, 2, 3, 8, 9, 10]
    accuracy = [0.7, 0.8, 0.9, 0.1, 0.2, 0.3]
    runs = [
        _observation(c, x, y)
        for c, x, y in zip([2] * 3 + [7] * 3, counts, accuracy, strict=True)
    ]
    assert np.corrcoef(counts, accuracy)[0, 1] < 0
    for method in ("within_class", "within_class_rank"):
        row = _association(runs, method)
        assert (row["n"], row["n_classes"]) == (6, 2)
        assert row["correlation"] == pytest.approx(1)
        inverse = _association(runs, method, outcome="final_missing_recall")
        assert inverse["correlation"] == pytest.approx(-1)

    # Opposite slopes with unequal spreads. Averaging the two r's gives zero.
    runs = [_observation(2, 1, 0.1), _observation(2, 3, 0.3),
            _observation(7, 1, 0.6), _observation(7, 5, 0.2)]
    assert _association(runs)["correlation"] == pytest.approx(-0.6)


def test_tied_ranks_and_constant_columns() -> None:
    runs = [
        _observation(4, x, y)
        for x, y in zip([1, 1, 3, 4, 4], [0.2, 0.5, 0.2, 0.1, 0.4], strict=True)
    ]
    # Average ranks (1.5, 1.5, 3, 4.5, 4.5) and (2.5, 5, 2.5, 1, 4).
    row = _association(runs, "within_class_rank")
    assert row["correlation"] == pytest.approx(-3.75 / (9 * 9.5) ** 0.5)
    for row in associations("entropy", runs):
        if row["outcome"] == "naulc" or row["predictor"].startswith("negative"):
            assert row["correlation"] is None
    # Even distinct class means alone provide no within-class variation.
    constant = [_observation(1, 3, 0.1), _observation(8, 7, 0.4)] * 10
    assert all(r["correlation"] is None for r in associations("margin", constant))


def test_filter_before_centering_keeps_final_batch_hits() -> None:
    runs = [
        _observation(3, 1, 0.1, 5), _observation(3, 1, 0.2, 10),
        _observation(3, 0, 0.9, 100), _observation(6, 1, 0.3, 95),
        _observation(6, 1, 0.4, 100), _observation(6, 0, 0.1, 100),
        _observation(8, 0, 0.5, 100),
    ]
    predictor = "negative_capped_discovery_cost"
    all_runs = _association(runs, predictor=predictor)
    assert (all_runs["n"], all_runs["n_classes"]) == (7, 3)
    hits = _association(runs, "discovered_only", predictor)
    assert (hits["n"], hits["n_classes"]) == (4, 2)
    assert hits["correlation"] == pytest.approx(-1)
    empty = _association(runs[-1:], "discovered_only", predictor)
    assert (empty["n"], empty["n_classes"], empty["correlation"]) == (0, 0, None)


def _timed(wall: float) -> SimpleNamespace:
    return SimpleNamespace(
        wall_seconds=wall, initialization_seconds=1.0,
        checkpoints=[
            SimpleNamespace(
                fit_seconds=2.0, pool_prediction_seconds=0.0,
                acquisition_seconds=0.0, annotation_seconds=0.0,
                evaluation_seconds=1.0,
            ),
            SimpleNamespace(
                fit_seconds=3.0, pool_prediction_seconds=4.0,
                acquisition_seconds=5.0, annotation_seconds=6.0,
                evaluation_seconds=7.0,
            ),
        ],
    )


def test_recorded_components_and_residual() -> None:
    assert decompose_runtime(_timed(31)) == {
        "initialization_seconds": 1, "fit_seconds": 5,
        "pool_prediction_seconds": 4, "acquisition_seconds": 5,
        "annotation_seconds": 6, "evaluation_seconds": 8,
        "bookkeeping_seconds": 2, "wall_seconds": 31,
    }
    assert decompose_runtime(_timed(29 - 1e-12))["bookkeeping_seconds"] == 0
    assert decompose_runtime(_timed(29 - 1e-9))["bookkeeping_seconds"] == 0
    with pytest.raises(ValueError, match="exceed"):
        decompose_runtime(_timed(29 - 1e-6))


@pytest.mark.parametrize("bad", [-1.0, np.inf, np.nan, True])
def test_bad_timing(bad: float) -> None:
    for field in ("wall_seconds", "initialization_seconds", "fit_seconds"):
        run = _timed(40)
        target = run.checkpoints[0] if field == "fit_seconds" else run
        setattr(target, field, bad)
        with pytest.raises(ValueError):
            decompose_runtime(run)


def test_aggregate_shares_and_relative_cost() -> None:
    summaries = [
        {"strategy": "entropy", "wall_seconds_mean": 60},
        {"strategy": "random", "wall_seconds_mean": 30},
    ]
    timings = [
        {"strategy": s, **decompose_runtime(_timed(t))}
        for s, t in [("entropy", 30), ("random", 30), ("entropy", 90)]
    ]
    row, baseline = runtime_efficiency(summaries, timings)
    assert row["n"] == 2
    assert row["wall_seconds_total"] == 120
    assert row["fit_seconds_share"] == 10 / 120
    assert row["bookkeeping_seconds_share"] == 62 / 120
    assert sum(v for k, v in row.items() if k.endswith("_share")) == pytest.approx(1)
    assert row["runtime_factor_vs_random"] == 2
    assert row["additional_mean_seconds_vs_random"] == 30
    assert baseline["runtime_factor_vs_random"] == 1
    assert baseline["additional_mean_seconds_vs_random"] == 0


def test_zero_wall_denominators() -> None:
    timing = dict.fromkeys(decompose_runtime(_timed(31)), 0.0)
    summary = {"strategy": "random", "wall_seconds_mean": 0.0}
    row, = runtime_efficiency([summary], [{"strategy": "random", **timing}])
    assert row["runtime_factor_vs_random"] is None
    assert row["additional_mean_seconds_vs_random"] == 0
    assert all(v is None for k, v in row.items() if k.endswith("_share"))


def test_frontiers_use_strict_unrounded_dominance() -> None:
    summaries = [
        {
            "strategy": strategy, "wall_seconds_mean": wall,
            "naulc_mean": area, "final_accuracy_mean": accuracy,
            "capped_discovery_cost_mean": cost, "unsuccessful_rate": 0.1,
        }
        for strategy, wall, area, accuracy, cost in [
            ("a", 1, 0.5, 0.6, 20), ("b", 1, 0.5, 0.6, 20),
            ("c", 2, 0.500000000001, 0.6, 15), ("d", 1, 0.4, 0.7, 25),
            ("e", 3, 0.5, 0.7, 15),
        ]
    ]
    rows = list(pareto_membership(summaries))
    assert len(rows) == 15
    assert all(r["unsuccessful_rate"] == 0.1 for r in rows)
    for metric, expected in [
        ("naulc", "abc"), ("final_accuracy", "d"),
        ("capped_discovery_cost", "abc"),
    ]:
        assert {r["strategy"] for r in rows
                if r["metric"] == metric and r["nondominated"]} == set(expected)
