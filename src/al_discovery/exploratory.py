"""Descriptive within-class associations for completed primary runs."""

from collections import defaultdict
from collections.abc import Iterator, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

from .records import RunRecord

PREDICTORS = ("negative_capped_discovery_cost", "final_acquired_missing_count")
OUTCOMES = ("final_missing_recall", "final_accuracy", "naulc")
METHODS = {
    "within_class": "all runs, center raw values",
    "discovered_only": "exclude censored runs before centering raw values",
    "within_class_rank": "all runs, center independent average ranks per class",
}


def _center(runs: list[RunRecord], ranked: bool) -> NDArray[np.float64]:
    # Rows are seeds for one original class. Predictors precede outcomes.
    values = np.array([
        [
            -run.discovery.capped_discovery_cost,
            run.checkpoints[-1].acquired_missing_count,
            run.checkpoints[-1].missing_recall,
            run.checkpoints[-1].accuracy,
            run.naulc,
        ]
        for run in runs
    ], dtype=np.float64)
    if ranked:
        values = rankdata(values, method="average", axis=0)
    # Translation before centering keeps constant decimal columns exactly zero.
    values -= values[0]
    return values - values.mean(axis=0)


def _correlation(x: NDArray, y: NDArray) -> float | None:
    if not x.any() or not y.any():
        return None
    return float(np.corrcoef(x, y)[0, 1])


def associations(strategy: str, runs: Sequence[RunRecord]) -> Iterator[dict]:
    """Pool centered observations for one strategy, retaining undefined rows.

    Empty subsets and zero within-class variation in either variable give
    None (blank CSV). Singleton groups count as represented and contribute
    zero deviations.
    """
    for method in METHODS:
        groups: dict[int, list[RunRecord]] = defaultdict(list)
        for run in runs:
            if method == "discovered_only" and run.discovery.right_censored:
                continue
            groups[run.config.missing_class].append(run)

        blocks = [
            _center(group, method == "within_class_rank")
            for group in groups.values()
        ]
        pooled = np.vstack(blocks) if blocks else np.empty(
            (0, len(PREDICTORS) + len(OUTCOMES))
        )
        for i, predictor in enumerate(PREDICTORS):
            for j, outcome in enumerate(OUTCOMES, start=len(PREDICTORS)):
                yield {
                    "strategy": strategy,
                    "predictor": predictor,
                    "outcome": outcome,
                    "method": method,
                    "n": len(pooled),
                    "n_classes": len(groups),
                    "correlation": _correlation(pooled[:, i], pooled[:, j]),
                }
