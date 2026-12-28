"""Read the sealed Phase 9G.2 tables once, indexed by scientific keys."""

import csv
import hashlib
import io
import json
import math
import re
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from ..analysis import COST, PRIMARY
from ..analysis_input import AnalysisConfig
from ..efficiency import COMPONENTS, OBJECTIVES
from ..exploratory import METHODS, OUTCOMES, PREDICTORS
from ..preflight_environment import ROOT
from ..records import _unique_keys
from ..run_config import _digest
from ..study_config import load_study_config
from .checks import validate_values

CLASSES = (
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck",
)
BUDGETS = tuple(range(0, 101, 5))
STATS = ("mean", "sd", "median", "q1", "q3", "iqr")
TEXT = {
    "study_id", "run_id", "split_id", "random_run_id", "strategy", "metric",
    "unit", "better", "direction", "method", "predictor", "outcome",
}
FLAGS = {"completed", "discovered", "right_censored", "nondominated"}
INTEGERS = {
    "missing_class", "seed", "omitted_seed", "omitted_class", "annotations",
    "n", "n_pairs", "n_classes", "unsuccessful_count", "discovered_count",
    "discovery_position", "discovery_round", "discovery_cost",
    "capped_discovery_cost", "annotation_budget",
}
NULLABLE = {
    "discovery_position", "discovery_round", "discovery_cost", "correlation",
    "difference_pp", "ci_low_pp", "ci_high_pp", "relative_improvement_pct",
    "runtime_factor_vs_random", *(f"{name}_share" for name in COMPONENTS),
}


@dataclass(frozen=True)
class Analysis:
    """Verified source identity and rows keyed in schema order."""

    manifest: dict
    sha256: str
    tables: dict[str, dict[tuple, dict]]

    def row(self, table: str, *key: object) -> dict:
        """Look up one observation independently of CSV order."""
        return self.tables[table][key]


def omission_range(data: Analysis, strategy: str, metric: str,
                   axis: str) -> tuple[float, float]:
    """Extrema of the ten overall omissions in annotations or percentage points."""
    field = "difference" if metric == COST else "difference_pp"
    values = [
        row[field] for row in data.tables[f"leave_one_{axis}_out"].values()
        if row["strategy"] == strategy and row["metric"] == metric
        and row.get("missing_class", "all") == "all"
    ]
    return min(values), max(values)


@dataclass(frozen=True)
class _Schema:
    axes: dict
    fields: str


def _schemas(design: dict) -> dict[str, _Schema]:
    strategies = design["strategies"]
    seeds = design["seeds"]
    classes = design["missing_classes"]
    groups = ["all", *classes]
    overall = dict(strategy=strategies)
    curves = dict(**overall, missing_class=groups, annotations=BUDGETS)
    runs = dict(**overall, missing_class=classes, seed=seeds)
    effects = dict(strategy=strategies[1:], metric=PRIMARY)
    metrics = (COST, "naulc", "final_accuracy", "final_missing_recall",
               "final_macro_f1", "wall_seconds")
    summary = "n unsuccessful_count unsuccessful_rate " + " ".join(
        f"{metric}_{stat}" for metric in metrics for stat in STATS
    )
    estimate = (
        "n_pairs strategy_unsuccessful_rate random_unsuccessful_rate unit "
        "strategy_mean random_mean difference difference_pp better "
        "relative_improvement_pct"
    )
    runtime = (
        "n wall_seconds_total runtime_factor_vs_random "
        "additional_mean_seconds_vs_random "
        + " ".join(f"wall_seconds_{stat}" for stat in STATS)
        + " " + " ".join(f"{c}_{stat}" for c in COMPONENTS
                         for stat in ("mean", "total", "share"))
    )
    return {
        "strategy_summary": _Schema(dict(**overall, missing_class=["all"]), summary),
        "class_summary": _Schema(dict(**overall, missing_class=classes), summary),
        "paired_runs": _Schema(runs, (
            "study_id split_id run_id random_run_id discovered discovery_position "
            "discovery_round discovery_cost capped_discovery_cost annotation_budget "
            "completed right_censored naulc final_accuracy final_missing_recall "
            "final_macro_f1 wall_seconds capped_discovery_cost_difference "
            "naulc_difference"
        )),
        "discovery_curves": _Schema(curves, "n discovered_count discovery_probability"),
        "acquisition_curves": _Schema(
            curves, "n acquired_missing_count_mean acquired_missing_count_sd"
        ),
        "learning_curves": _Schema(curves, (
            "n accuracy_mean accuracy_sd missing_recall_mean missing_recall_sd "
            "macro_f1_mean macro_f1_sd"
        )),
        "paired_effects": _Schema(
            dict(**effects, missing_class=groups),
            estimate + " ci_low ci_high ci_low_pp ci_high_pp",
        ),
        "leave_one_seed_out": _Schema(
            dict(**effects, missing_class=groups, omitted_seed=seeds), estimate
        ),
        "leave_one_class_out": _Schema(
            dict(**effects, omitted_class=classes), estimate
        ),
        "exploratory_associations": _Schema(
            dict(**overall, predictor=PREDICTORS, outcome=OUTCOMES, method=METHODS),
            "n n_classes correlation",
        ),
        "runtime_decomposition": _Schema(
            runs, "study_id run_id wall_seconds " + " ".join(COMPONENTS)
        ),
        "runtime_efficiency": _Schema(overall, runtime),
        "pareto_membership": _Schema(
            dict(**overall, metric=OBJECTIVES),
            "wall_seconds_mean direction metric_mean unsuccessful_rate nondominated",
        ),
    }


def _parse(field: str, value: str) -> object:
    if value == "" and field in NULLABLE:
        return None
    if not value or value.strip() != value:
        raise ValueError(f"Missing or malformed {field}")
    if field in TEXT or (field == "missing_class" and value == "all"):
        return value
    if field in FLAGS:
        if value not in ("True", "False"):
            raise ValueError(f"Invalid flag {field}")
        return value == "True"
    if field in INTEGERS:
        return int(value)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite {field}")
    return number


def _index(path: Path, schema: _Schema, seal: dict) -> dict[tuple, dict]:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != seal["sha256"]:
        raise ValueError(f"Checksum mismatch for {path.name}")
    rows = csv.reader(io.StringIO(payload.decode(), newline=""), strict=True)
    header = next(rows, [])
    required = set(schema.axes).union(schema.fields.split())
    if set(header) != required or len(header) != len(required):
        raise ValueError(f"Incompatible columns in {path.name}")
    expected = set(product(*schema.axes.values()))
    if seal["rows"] != len(expected):
        raise ValueError(f"Incorrect row count for {path.name}")
    result = {}
    for fields in rows:
        row = {k: _parse(k, v) for k, v in zip(header, fields, strict=True)}
        key = tuple(row[name] for name in schema.axes)
        if key not in expected or key in result:
            raise ValueError(f"Unexpected or duplicate key in {path.name}: {key}")
        result[key] = row
    if result.keys() != expected:
        raise ValueError(f"Incomplete coverage in {path.name}")
    return result


def _check_manifest(manifest: dict) -> None:
    config = asdict(AnalysisConfig())
    design = asdict(load_study_config(ROOT / "configs/primary.yaml"))
    source = manifest["input"]
    bootstrap = manifest["bootstrap"]
    methods = manifest["exploratory_associations"]
    hashes = manifest["analysis_source_sha256"]
    modules = {"analysis", "analysis_export", "analysis_input", "efficiency",
               "exploratory"}
    if (
        manifest["schema_version"] != 1
        or _digest(manifest["configuration"]) != _digest(config)
        or manifest["configuration_sha256"] != _digest(config)
        or _digest(manifest["design"]) != _digest(design)
        or source["source_commit"] != config["source_commit"]
        or not source["study_id"] or source["runs"] != 500
        or source["checkpoints"] != 10500
        or not re.fullmatch("[0-9a-f]{64}", source["manifest_sha256"])
        or any(not re.fullmatch("[0-9a-f]{64}", hashes[f"{m}.py"]) for m in modules)
        or bootstrap["seed_order"] != list(design["seeds"])
        or bootstrap["master_seed"] != config["bootstrap_seed"]
        or bootstrap["shape"] != [config["replications"], len(design["seeds"])]
        or bootstrap["interval"] != "percentile"
        or bootstrap["unit"] != "matched seed across all fixed classes and strategies"
        or bootstrap["algorithm"] != "numpy.random.Generator(PCG64)"
        or bootstrap["quantiles"] != [0.025, 0.975]
        or not re.fullmatch("[0-9a-f]{64}", bootstrap["indices_sha256"])
        or manifest["primary_outcomes"] != list(PRIMARY)
        or manifest["sd_ddof"] != 1
        or manifest["contrast"] != "strategy minus random"
        or methods["methods"] != METHODS
        or methods["estimator"] != (
            "Pearson on pooled within-class deviations by strategy"
        )
        or methods["ranks"] != "scipy.stats.rankdata(method='average') within class"
        or methods["predictors"] != list(PREDICTORS)
        or methods["outcomes"] != list(OUTCOMES)
        or manifest["runtime"]["components"] != list(COMPONENTS)
        or manifest["pareto"]["other_objective_means"] != OBJECTIVES
        or manifest["pareto"]["wall_seconds_mean"] != "minimize"
        or manifest["pareto"]["precision"] != "unrounded"
    ):
        raise ValueError("Incompatible analysis manifest")


def load_analysis(folder: Path) -> Analysis:
    """Reject incomplete, altered or incompatible evidence without writing."""
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected an analysis directory")
    if any(p.is_symlink() or not p.is_file() for p in folder.iterdir()):
        raise ValueError("Expected regular analysis files")
    path = folder / "manifest.json"
    if not path.is_file():
        raise ValueError("Missing analysis manifest")
    payload = path.read_bytes()
    try:
        manifest = json.loads(payload, object_pairs_hook=_unique_keys)
        # Reject nonfinite metadata before any rendering or output creation.
        json.dumps(manifest, allow_nan=False)
        _check_manifest(manifest)
        schemas = _schemas(manifest["design"])
        files = {f"{name}.csv" for name in schemas}
        if (set(manifest["tables"]) != files
                or {p.name for p in folder.iterdir()} != files | {path.name}):
            raise ValueError("Unexpected or missing analysis files")
        tables = {}
        for name, schema in schemas.items():
            csv_path = folder / f"{name}.csv"
            tables[name] = _index(csv_path, schema, manifest["tables"][csv_path.name])
        validate_values(tables, manifest["input"]["study_id"], BUDGETS)
    except (csv.Error, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid analysis input: {exc}") from exc
    return Analysis(manifest, hashlib.sha256(payload).hexdigest(), tables)
