"""Cross-table invariants for the published units, counts and labels."""

import math

from ..analysis import COST
from ..efficiency import COMPONENTS, RESIDUAL_TOLERANCE_SECONDS, pareto_membership


def _equal(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is right
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def _require(condition: bool, context: object) -> None:
    if not condition:
        raise ValueError(f"Inconsistent analysis values for {context}")


def _runs(tables: dict, study_id: str) -> None:
    runs = tables["paired_runs"]
    _require(len({r["run_id"] for r in runs.values()}) == len(runs), "run IDs")
    for key, row in runs.items():
        control = runs["random", key[1], key[2]]
        timing = tables["runtime_decomposition"][key]
        _require(
            row["study_id"] == timing["study_id"] == study_id
            and timing["run_id"] == row["run_id"]
            and row["random_run_id"] == control["run_id"]
            and row["split_id"] == control["split_id"]
            and row["completed"] and row["annotation_budget"] == 100
            and row["discovered"] != row["right_censored"]
            and all(0 <= row[m] <= 1 for m in (
                "naulc", "final_accuracy", "final_macro_f1", "final_missing_recall"
            ))
            and all(_equal(row[f"{m}_difference"], row[m] - control[m])
                    for m in (COST, "naulc")), key,
        )
        position = row["discovery_position"]
        step = row["discovery_round"]
        if row["discovered"]:
            _require(1 <= position <= 100 and step == (position + 4) // 5
                     and row["discovery_cost"] == row[COST] == 5 * step, key)
        else:
            _require(position is step is row["discovery_cost"] is None
                     and row[COST] == 100 and row["final_missing_recall"] == 0, key)
        wall = row["wall_seconds"]
        measured = math.fsum(timing[c] for c in COMPONENTS[:-1])
        _require(
            timing["wall_seconds"] == row["wall_seconds"] >= 0
            and all(timing[c] >= 0 for c in COMPONENTS)
            and measured <= wall + RESIDUAL_TOLERANCE_SECONDS
            and _equal(timing["bookkeeping_seconds"], max(0, wall - measured)), key,
        )


def _curves(tables: dict, summary: dict, budgets: tuple[int, ...]) -> None:
    s, group = summary["strategy"], summary["missing_class"]
    n = 100 if group == "all" else 10
    runs = [r for (strategy, c, _), r in tables["paired_runs"].items()
            if strategy == s and group in ("all", c)]
    _require(summary["n"] == n and 0 <= summary["unsuccessful_count"] <= n
             and _equal(summary["unsuccessful_rate"],
                        summary["unsuccessful_count"] / n), (s, group))
    for metric in ("naulc", "final_accuracy", "final_missing_recall",
                   "final_macro_f1", COST, "wall_seconds"):
        low, high = {COST: (5, 100), "wall_seconds": (0, math.inf)}.get(metric, (0, 1))
        q1, median, q3 = (summary[f"{metric}_{k}"] for k in ("q1", "median", "q3"))
        _require(low <= q1 <= median <= q3 <= high
                 and low <= summary[f"{metric}_mean"] <= high
                 and _equal(summary[f"{metric}_mean"],
                            math.fsum(r[metric] for r in runs) / n)
                 and _equal(summary[f"{metric}_iqr"], q3 - q1)
                 and summary[f"{metric}_sd"] >= 0, (s, group, metric))
    hits = count = 0
    for budget in budgets:
        key = (s, group, budget)
        d = tables["discovery_curves"][key]
        a = tables["acquisition_curves"][key]
        learning = tables["learning_curves"][key]
        acquired = a["acquired_missing_count_mean"]
        _require(
            d["n"] == a["n"] == learning["n"] == n
            and hits <= d["discovered_count"] <= n
            and d["discovered_count"] == sum(
                r["discovered"] and r[COST] <= budget for r in runs
            )
            and _equal(d["discovery_probability"], d["discovered_count"] / n)
            and count <= acquired <= min(budget, count + 5 + 1e-12)
            and d["discovery_probability"] <= acquired <= budget * (
                d["discovery_probability"] + 1e-12
            )
            and learning["missing_recall_mean"] <= d["discovery_probability"] + 1e-12
            and a["acquired_missing_count_sd"] >= 0
            and all(0 <= learning[f"{m}_mean"] <= 1 and learning[f"{m}_sd"] >= 0
                    for m in ("accuracy", "macro_f1", "missing_recall")), key,
        )
        hits, count = d["discovered_count"], acquired
    _require(hits == n - summary["unsuccessful_count"]
             and all(_equal(learning[f"{m}_mean"], summary[f"final_{m}_mean"])
                     for m in ("accuracy", "macro_f1", "missing_recall")), (s, group))


def _effects(tables: dict) -> None:
    for name in ("paired_effects", "leave_one_seed_out", "leave_one_class_out"):
        for key, row in tables[name].items():
            group = row.get("missing_class", "all")
            n = 100 if group == "all" else 10
            if name != "paired_effects":
                n = n * 9 // 10
            cost = row["metric"] == COST
            mean, baseline = row["strategy_mean"], row["random_mean"]
            delta = row["difference"]
            _require(
                row["n_pairs"] == n
                and row["unit"] == ("annotations" if cost else "proportion")
                and row["better"] == ("lower" if cost else "higher")
                and all(0 <= row[f"{s}_unsuccessful_rate"] <= 1
                        for s in ("strategy", "random"))
                and all(5 <= x <= 100 if cost else 0 <= x <= 1
                        for x in (mean, baseline))
                and _equal(delta, mean - baseline)
                and _equal(row["difference_pp"], None if cost else 100 * delta)
                and _equal(row["relative_improvement_pct"],
                           (-100 if cost else 100) * delta / baseline
                           if baseline else None), key,
            )
            if name == "paired_effects":
                limit = 95 if cost else 1
                summary = "strategy_summary" if group == "all" else "class_summary"
                for label, s in (("strategy", row["strategy"]), ("random", "random")):
                    source = tables[summary][s, group]
                    _require(
                        _equal(row[f"{label}_mean"], source[row["metric"] + "_mean"])
                        and _equal(row[f"{label}_unsuccessful_rate"],
                                   source["unsuccessful_rate"]), key,
                    )
                _require(
                    -limit <= row["ci_low"] <= row["ci_high"] <= limit
                    and all(_equal(row[f"ci_{k}_pp"], None if cost else
                                   100 * row[f"ci_{k}"]) for k in ("low", "high")), key,
                )


def _runtime(tables: dict) -> None:
    summaries = tables["strategy_summary"]
    baseline = summaries["random", "all"]["wall_seconds_mean"]
    for (s,), row in tables["runtime_efficiency"].items():
        wall = row["wall_seconds_total"]
        mean = row["wall_seconds_mean"]
        runs = [r for r in tables["runtime_decomposition"].values()
                if r["strategy"] == s]
        _require(
            row["n"] == len(runs) == 100 and _equal(wall, mean * 100)
            and _equal(wall, math.fsum(r["wall_seconds"] for r in runs))
            and all(_equal(row[k], v) for k, v in summaries[s, "all"].items()
                    if k.startswith("wall_seconds_"))
            and _equal(row["runtime_factor_vs_random"],
                       mean / baseline if baseline else None)
            and _equal(row["additional_mean_seconds_vs_random"], mean - baseline), s,
        )
        for c in COMPONENTS:
            total = row[f"{c}_total"]
            _require(total >= 0 and _equal(total, math.fsum(r[c] for r in runs))
                     and _equal(row[f"{c}_mean"], total / len(runs))
                     and _equal(row[f"{c}_share"], total / wall if wall else None),
                     (s, c))
    for expected in pareto_membership(list(summaries.values())):
        key = expected["strategy"], expected["metric"]
        _require(tables["pareto_membership"][key] == expected, key)


def validate_values(tables: dict, study_id: str, budgets: tuple[int, ...]) -> None:
    """Check linked observations after validating complete key coverage."""
    _runs(tables, study_id)
    for name in ("strategy_summary", "class_summary"):
        for row in tables[name].values():
            _curves(tables, row, budgets)
    _effects(tables)
    _runtime(tables)
    for key, row in tables["exploratory_associations"].items():
        s = row["strategy"]
        summaries = [tables["class_summary"][s, c] for c in range(10)]
        hits = [r["n"] - r["unsuccessful_count"] for r in summaries]
        only = row["method"] == "discovered_only"
        r = row["correlation"]
        _require(
            row["n"] == (sum(hits) if only else 100)
            and row["n_classes"] == (sum(h > 0 for h in hits) if only else 10)
            and (r is None or (-1 <= r <= 1 and row["n"] > row["n_classes"])), key,
        )
