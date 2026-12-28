"""Recorded runtime accounting and descriptive two-objective frontiers."""

import math
from collections.abc import Iterator, Sequence

from .analysis_input import PrimaryStudy
from .records import RunRecord, _number

# Match the absolute tolerance in schema 1 record validation.
RESIDUAL_TOLERANCE_SECONDS = 1e-9
CHECKPOINT_TIMES = (
    "fit_seconds", "pool_prediction_seconds", "acquisition_seconds",
    "annotation_seconds", "evaluation_seconds",
)
COMPONENTS = ("initialization_seconds", *CHECKPOINT_TIMES, "bookkeeping_seconds")
OBJECTIVES = {
    "naulc": "maximize",
    "final_accuracy": "maximize",
    "capped_discovery_cost": "minimize",
}


def decompose_runtime(run: RunRecord) -> dict[str, float]:
    """Sum every checkpoint, including budget zero, in recorded seconds."""
    _number(run.initialization_seconds)
    _number(run.wall_seconds)
    times = {"initialization_seconds": run.initialization_seconds}
    for name in CHECKPOINT_TIMES:
        seconds = [getattr(point, name) for point in run.checkpoints]
        for value in seconds:
            _number(value)
        times[name] = math.fsum(seconds)
    measured = math.fsum(times.values())
    if measured > run.wall_seconds + RESIDUAL_TOLERANCE_SECONDS:
        raise ValueError("Component times exceed wall time")
    times["bookkeeping_seconds"] = max(0.0, run.wall_seconds - measured)
    times["wall_seconds"] = run.wall_seconds
    return times


def runtime_decomposition(study: PrimaryStudy) -> Iterator[dict]:
    """Keep the same run keys and schedule order as the paired run export."""
    for key in study.design.schedule():
        run = study.runs[key]
        yield {
            "study_id": study.identity["study_id"],
            **key._asdict(),
            "run_id": run.identity.run_id,
            **decompose_runtime(run),
        }


def runtime_efficiency(
    summaries: Sequence[dict], timings: Sequence[dict]
) -> Iterator[dict]:
    """Reuse overall wall statistics and report shares of aggregate seconds."""
    baseline = next(
        s["wall_seconds_mean"] for s in summaries if s["strategy"] == "random"
    )
    for summary in summaries:
        strategy = summary["strategy"]
        runs = [r for r in timings if r["strategy"] == strategy]
        wall = math.fsum(r["wall_seconds"] for r in runs)
        mean = summary["wall_seconds_mean"]
        row = {
            "strategy": strategy,
            "n": len(runs),
            **{k: v for k, v in summary.items() if k.startswith("wall_seconds_")},
            "wall_seconds_total": wall,
            "runtime_factor_vs_random": mean / baseline if baseline else None,
            "additional_mean_seconds_vs_random": mean - baseline,
        }
        for name in COMPONENTS:
            total = math.fsum(r[name] for r in runs)
            row[f"{name}_total"] = total
            row[f"{name}_mean"] = total / len(runs)
            row[f"{name}_share"] = total / wall if wall else None
        yield row


def pareto_membership(summaries: Sequence[dict]) -> Iterator[dict]:
    """Compare unrounded strategy means, minimizing time in each frontier."""
    for metric, direction in OBJECTIVES.items():
        sign = 1 if direction == "minimize" else -1
        # Both coordinates now have the same minimization direction.
        points = [
            (s["wall_seconds_mean"], sign * s[f"{metric}_mean"])
            for s in summaries
        ]
        for summary, (wall, value) in zip(summaries, points, strict=True):
            dominated = any(
                t <= wall and v <= value and (t < wall or v < value)
                for t, v in points
            )
            yield {
                "strategy": summary["strategy"],
                "wall_seconds_mean": wall,
                "metric": metric,
                "direction": direction,
                "metric_mean": summary[f"{metric}_mean"],
                "unsuccessful_rate": summary["unsuccessful_rate"],
                "nondominated": not dominated,
            }
