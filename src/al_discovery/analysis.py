"""Descriptive tables and paired seed-block inference for the primary study."""

from collections.abc import Iterator
from dataclasses import asdict

import numpy as np
from numpy.typing import NDArray

from .analysis_input import AnalysisConfig, PrimaryStudy
from .efficiency import pareto_membership, runtime_decomposition, runtime_efficiency
from .exploratory import associations
from .metrics import discovery_curve
from .records import RunRecord
from .study_config import RunKey

COST = "capped_discovery_cost"
PRIMARY = (COST, "naulc")
PERCENTILES = (0.025, 0.975)
LEARNING = ("accuracy", "missing_recall", "macro_f1")


def bootstrap_indices(config: AnalysisConfig) -> NDArray[np.int64]:
    """Draw positions in the approved seed order once per analysis."""
    return np.random.Generator(np.random.PCG64(config.bootstrap_seed)).integers(
        0, 10, size=(config.replications, 10), dtype=np.int64
    )


def _outcomes(run: RunRecord) -> dict:
    final = run.checkpoints[-1]
    return {
        COST: run.discovery.capped_discovery_cost,
        "naulc": run.naulc,
        "final_accuracy": final.accuracy,
        "final_missing_recall": final.missing_recall,
        "final_macro_f1": final.macro_f1,
        "wall_seconds": run.wall_seconds,
    }


def paired_runs(study: PrimaryStudy) -> Iterator[dict]:
    """Keep observed costs nullable and link each run to its matched control."""
    for key in study.design.schedule():
        run = study.runs[key]
        control = study.runs[RunKey(key.missing_class, key.seed, "random")]
        values, baseline = _outcomes(run), _outcomes(control)
        yield {
            "study_id": study.identity["study_id"],
            **key._asdict(),
            "split_id": run.identity.split_id,
            "run_id": run.identity.run_id,
            "random_run_id": control.identity.run_id,
            **asdict(run.discovery),
            **values,
            **{
                f"{name}_difference": values[name] - baseline[name]
                for name in PRIMARY
            },
        }


def _describe(values: list[float], name: str) -> dict:
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
    return {
        f"{name}_mean": np.mean(values),
        f"{name}_sd": np.std(values, ddof=1),
        f"{name}_median": median,
        f"{name}_q1": q1,
        f"{name}_q3": q3,
        f"{name}_iqr": q3 - q1,
    }


def _curves(
    runs: list[RunRecord], group: dict
) -> Iterator[tuple[dict, dict, dict]]:
    budgets = [point.annotations for point in runs[0].checkpoints]
    probabilities = discovery_curve((r.discovery for r in runs), budgets)
    for points in zip(*(run.checkpoints for run in runs), strict=True):
        budget = points[0].annotations
        common = {**group, "annotations": budget}
        learning = common.copy()
        for name in LEARNING:
            values = [getattr(point, name) for point in points]
            learning[f"{name}_mean"] = np.mean(values)
            learning[f"{name}_sd"] = np.std(values, ddof=1)
        counts = [point.acquired_missing_count for point in points]
        discovery = {
            **common,
            "discovered_count": sum(count > 0 for count in counts),
            "discovery_probability": probabilities[budget],
        }
        yield learning, discovery, {
            **common,
            "acquired_missing_count_mean": np.mean(counts),
            "acquired_missing_count_sd": np.std(counts, ddof=1),
        }


def _estimate(
    metric: str,
    values: NDArray,
    control: NDArray,
    misses: NDArray,
    control_misses: NDArray,
) -> dict:
    difference = (values - control).mean()
    baseline = control.mean()
    direction = -1 if metric == COST else 1
    return {
        "n_pairs": values.size,
        "strategy_unsuccessful_rate": misses.mean(),
        "random_unsuccessful_rate": control_misses.mean(),
        "metric": metric,
        "unit": "annotations" if metric == COST else "proportion",
        "strategy_mean": values.mean(),
        "random_mean": baseline,
        "difference": difference,
        "difference_pp": None if metric == COST else 100 * difference,
        "better": "lower" if metric == COST else "higher",
        "relative_improvement_pct": (
            direction * 100 * difference / baseline if baseline else None
        ),
    }


def _matrices(runs: list[RunRecord], seed_count: int) -> dict[str, NDArray]:
    # Rows are fixed classes, columns are matched seeds in YAML order.
    return {
        name: np.asarray(values).reshape(-1, seed_count)
        for name, values in {
            COST: [r.discovery.capped_discovery_cost for r in runs],
            "naulc": [r.naulc for r in runs],
            "miss": [r.discovery.right_censored for r in runs],
        }.items()
    }


def _leave_one_class_out(
    treatment: dict[str, NDArray],
    control: dict[str, NDArray],
    classes: tuple[int, ...],
) -> Iterator[dict]:
    for metric in PRIMARY:
        for omitted in classes:
            keep = np.asarray(classes) != omitted
            yield {
                "omitted_class": omitted,
                **_estimate(
                    metric, treatment[metric][keep], control[metric][keep],
                    treatment["miss"][keep], control["miss"][keep],
                ),
            }


def _comparisons(
    treatment: dict[str, NDArray],
    control: dict[str, NDArray],
    seeds: tuple[int, ...],
    draws: NDArray[np.int64],
    config: AnalysisConfig,
) -> Iterator[tuple[dict, list[dict]]]:
    for metric in PRIMARY:
        values, random = treatment[metric], control[metric]
        misses, random_misses = treatment["miss"], control["miss"]
        effect = _estimate(metric, values, random, misses, random_misses)
        # Average fixed classes within each seed before indexing the seed axis.
        paired = (values - random).mean(axis=0)
        replicates = paired[draws].mean(axis=1)
        low, high = np.quantile(
            replicates, PERCENTILES, method=config.quantile_method
        )
        effect.update(
            ci_low=low, ci_high=high,
            ci_low_pp=None if metric == COST else 100 * low,
            ci_high_pp=None if metric == COST else 100 * high,
        )
        sensitivity = []
        for omitted in seeds:
            keep = np.array(seeds) != omitted
            estimate = _estimate(
                metric, values[:, keep], random[:, keep],
                misses[:, keep], random_misses[:, keep],
            )
            sensitivity.append({"omitted_seed": omitted, **estimate})
        yield effect, sensitivity


def analysis_tables(
    study: PrimaryStudy, config: AnalysisConfig, draws: NDArray[np.int64]
) -> dict[str, list[dict]]:
    """Build deterministic rows overall and for each fixed missing class."""
    tables: dict[str, list[dict]] = {
        "paired_runs": list(paired_runs(study)),
        "strategy_summary": [],
        "class_summary": [],
        "learning_curves": [],
        "discovery_curves": [],
        "paired_effects": [],
        "leave_one_seed_out": [],
        "exploratory_associations": [],
        "leave_one_class_out": [],
        "acquisition_curves": [],
        "runtime_decomposition": list(runtime_decomposition(study)),
    }
    design = study.design
    for missing in (None, *design.missing_classes):
        classes = design.missing_classes if missing is None else (missing,)
        table = "strategy_summary" if missing is None else "class_summary"
        by_strategy = {
            strategy: [
                study.runs[RunKey(c, seed, strategy)]
                for c in classes for seed in design.seeds
            ]
            for strategy in design.strategies
        }
        control = _matrices(by_strategy["random"], len(design.seeds))
        for strategy, runs in by_strategy.items():
            group = {
                "strategy": strategy,
                "missing_class": "all" if missing is None else missing,
            }
            failures = sum(r.discovery.right_censored for r in runs)
            sample = {**group, "n": len(runs)}
            summary = {
                **sample,
                "unsuccessful_count": failures,
                "unsuccessful_rate": failures / len(runs),
            }
            outcomes = [_outcomes(run) for run in runs]
            for name in outcomes[0]:
                summary.update(_describe([row[name] for row in outcomes], name))
            tables[table].append(summary)
            for learning, discovery, acquisition in _curves(runs, sample):
                tables["learning_curves"].append(learning)
                tables["discovery_curves"].append(discovery)
                tables["acquisition_curves"].append(acquisition)
            if missing is None:
                tables["exploratory_associations"].extend(
                    associations(strategy, runs)
                )
            if strategy == "random":
                continue
            treatment = _matrices(runs, len(design.seeds))
            if missing is None:
                tables["leave_one_class_out"].extend(
                    {"strategy": strategy, **row}
                    for row in _leave_one_class_out(treatment, control, classes)
                )
            for effect, sensitivity in _comparisons(
                treatment, control, design.seeds, draws, config
            ):
                tables["paired_effects"].append({**group, **effect})
                tables["leave_one_seed_out"].extend(
                    {**group, **row} for row in sensitivity
                )
    summaries = tables["strategy_summary"]
    tables["runtime_efficiency"] = list(
        runtime_efficiency(summaries, tables["runtime_decomposition"])
    )
    tables["pareto_membership"] = list(pareto_membership(summaries))
    return tables
