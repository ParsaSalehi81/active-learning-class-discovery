"""Publication tables with lossless numeric cells and rounded Markdown."""

import csv
import io
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from ..analysis import COST, PRIMARY
from ..efficiency import COMPONENTS
from .inputs import Analysis, omission_range
from .style import ALTERNATIVES, COMPONENT_LABELS, STYLES


def _percent(value: float | None) -> Decimal | None:
    return None if value is None else Decimal(str(value)) * 100


def _format(value: object, places: int) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, (float, Decimal)):
        text = f"{value:.{places}f}"
        return text.lstrip("-") if float(text) == 0 else text
    return str(value)


@dataclass
class Table:
    """One CSV and a Markdown view, optionally split into narrower panels."""

    title: str
    note: str
    rows: list[dict]
    panels: tuple[tuple[str, int, int], ...] = ()
    places: int = 2

    def write(self, folder: Path, name: str) -> None:
        """Write full precision CSV, reserving rounding for display."""
        fields = list(self.rows[0])
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(self.rows)
        (folder / f"{name}.csv").write_bytes(stream.getvalue().encode())
        lines = [f"# {self.title}", "", self.note, ""]
        for heading, start, end in self.panels or (("", 1, len(fields)),):
            columns = [fields[0], *fields[start:end]]
            if heading:
                lines += [f"## {heading}", ""]
            lines.append("| " + " | ".join(columns) + " |")
            alignment = ["---" if isinstance(self.rows[0][k], str) else "---:"
                         for k in columns]
            lines.append("| " + " | ".join(alignment) + " |")
            for row in self.rows:
                cells = [_format(row[k], self.places) for k in columns]
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
        (folder / f"{name}.md").write_bytes("\n".join(lines).encode())


def _configuration(data: Analysis) -> Table:
    design = data.manifest["design"]
    config = data.manifest["configuration"]
    classifier = design["classifier"]
    settings = {
        "Dataset": "CIFAR-10, 50,000 training and 10,000 held-out images",
        "Missing classes": "Original IDs 0–9, one per run",
        "Seeds": ", ".join(map(str, design["seeds"])),
        "Strategies": ", ".join(style.label for style in STYLES.values()),
        "Primary runs": data.manifest["input"]["runs"],
        "Initial labels per represented class": design["initial_samples_per_class"],
        "Additional labels per run": design["annotation_budget"],
        "Labels per batch": design["batch_size"],
        "Representation": "Frozen ResNet-18, ImageNet V1, L2-normalized 512-D features",
        "Classifier": (f"Logistic regression, {classifier['solver']}, "
                       f"L2 penalty, C = {classifier['C']}"),
        "Fit limits": f"{classifier['max_iter']} iterations, tol = {classifier['tol']}",
        "Primary outcomes": "Capped completed-batch cost and nAULC",
        "Bootstrap": f"{config['replications']:,} matched seed-block replicates, "
                     f"PCG64 seed {config['bootstrap_seed']}",
        "Intervals": "95% percentile, linear quantiles",
    }
    return Table(
        "T01. Experimental configuration",
        "Primary study design and fixed settings from the analysis manifest "
        "and approved experimental protocol. All strategies share each start.",
        [{"Setting": k, "Value": v} for k, v in settings.items()],
    )


def _discovery(data: Analysis) -> Table:
    rows = []
    for s, style in STYLES.items():
        r = data.row("strategy_summary", s, "all")
        rows.append({
            "Strategy": style.label, "Runs": r["n"],
            **{stat: r[f"{COST}_{stat.lower()}"]
               for stat in ("Mean", "SD", "Median", "Q1", "Q3", "IQR")},
            "Misses": r["unsuccessful_count"],
            "Misses (%)": _percent(r["unsuccessful_rate"]),
        })
    return Table(
        "T02. Discovery efficiency",
        "Capped cost in additional annotations. A final-batch hit and an "
        "unsuccessful run both cost 100. Only the latter counts as a miss. "
        "SD is the sample standard deviation.", rows,
    )


def _classification(data: Analysis) -> Table:
    rows = []
    for s, style in STYLES.items():
        r = data.row("strategy_summary", s, "all")
        row = {"Strategy": style.label}
        for metric, label in [
            ("naulc", "nAULC"), ("final_accuracy", "Accuracy"),
            ("final_macro_f1", "Macro F1"), ("final_missing_recall", "Recall"),
        ]:
            row[f"{label} (%)"] = _percent(r[f"{metric}_mean"])
            row[f"{label} SD (pp)"] = _percent(r[f"{metric}_sd"])
        rows.append(row)
    return Table(
        "T03. Classification performance",
        "Means over 100 runs per strategy with sample SDs in percentage points "
        "(pp). Normalized area under the accuracy learning curve (nAULC) "
        "spans budgets 0–100. Accuracy, macro F1 and missing-class recall "
        "use the final checkpoint.", rows,
    )


def _contrasts(data: Analysis, sensitivity: bool) -> Table:
    rows = []
    for metric in PRIMARY:
        suffix = "" if metric == COST else "_pp"
        for s in ALTERNATIVES:
            r = data.row("paired_effects", s, metric, "all")
            row = {
                "Strategy": STYLES[s].label,
                "Outcome": "Cost (annotations)" if metric == COST else "nAULC (pp)",
                "Full difference": r["difference" + suffix],
            }
            if sensitivity:
                for axis in ("seed", "class"):
                    low, high = omission_range(data, s, metric, axis)
                    row[f"{axis.title()} min"] = low
                    row[f"{axis.title()} max"] = high
            else:
                row.update({
                    "95% CI lower": r["ci_low" + suffix],
                    "95% CI upper": r["ci_high" + suffix],
                    "Misses (%)": _percent(r["strategy_unsuccessful_rate"]),
                    "Random misses (%)": _percent(r["random_unsuccessful_rate"]),
                })
            rows.append(row)
    note = ("Strategy minus random over 100 matched pairs. Negative capped "
            "cost and positive nAULC differences favor the strategy. "
            "pp denotes percentage points. ")
    if sensitivity:
        return Table(
            "T05. Omission sensitivity",
            note + "Ranges span ten estimates of 90 pairs each, omitting one "
            "seed or one class. They are not confidence intervals. See T02 "
            "for unsuccessful discovery rates.", rows,
        )
    return Table(
        "T04. Paired primary effects",
        note + "Confidence intervals use 10,000 paired seed-block bootstrap "
        "replicates and the 2.5th and 97.5th percentiles.", rows,
    )


def _runtime(data: Analysis) -> Table:
    rows = []
    for s, style in STYLES.items():
        r = data.row("runtime_efficiency", s)
        row = {
            "Strategy": style.label, "Runs": r["n"],
            **{f"{stat} (s)": r[f"wall_seconds_{stat.lower()}"]
               for stat in ("Mean", "SD", "Median", "Q1", "Q3", "Total")},
            "Ratio to random": r["runtime_factor_vs_random"],
            "Extra s/run": r["additional_mean_seconds_vs_random"],
        }
        for c, label in zip(COMPONENTS, COMPONENT_LABELS, strict=True):
            row[f"{label} (%)"] = _percent(r[f"{c}_share"])
        for metric, label in (("naulc", "nAULC"), ("final_accuracy", "Accuracy"),
                              (COST, "Cost")):
            point = data.row("pareto_membership", s, metric)
            row[f"{label} frontier"] = "Yes" if point["nondominated"] else "No"
        rows.append(row)
    return Table(
        "T06. Recorded runtime and Pareto membership",
        "Wall times in seconds. Ratios and extra seconds compare means "
        "with random. Shares divide component totals by total wall time. "
        "N/A indicates a zero denominator. Each descriptive frontier "
        "minimizes time and either maximizes nAULC or final accuracy, or "
        "minimizes capped cost. See T02 for misses.",
        rows, (("Wall time", 1, 10), ("Time shares", 10, 17),
               ("Nondominated strategies", 17, 20)), places=3,
    )


def publication_tables(data: Analysis) -> dict[str, Table]:
    """Build the six approved tables in publication order."""
    return {
        "T01_experimental_configuration": _configuration(data),
        "T02_discovery_efficiency": _discovery(data),
        "T03_classification_performance": _classification(data),
        "T04_paired_primary_effects": _contrasts(data, False),
        "T05_omission_sensitivity": _contrasts(data, True),
        "T06_computational_efficiency": _runtime(data),
    }
