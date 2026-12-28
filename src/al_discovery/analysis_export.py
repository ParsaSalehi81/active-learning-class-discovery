"""Publish deterministic statistical tables outside the evidence directory."""

import hashlib
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .analysis import PERCENTILES, PRIMARY, analysis_tables, bootstrap_indices
from .analysis_input import AnalysisConfig, load_primary
from .efficiency import COMPONENTS, OBJECTIVES, RESIDUAL_TOLERANCE_SECONDS
from .exploratory import METHODS, OUTCOMES, PREDICTORS
from .run_config import _digest
from .storage import json_bytes, publish
from .summary import _csv


def run_analysis(folder: Path, output: Path, config: AnalysisConfig) -> None:
    """Validate first, then write a fresh set of CSVs and a final manifest."""
    if output.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Analysis output must be outside the input directory")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Expected an unused output path at {output}")
    study = load_primary(folder, config)
    draws = bootstrap_indices(config)
    tables = analysis_tables(study, config, draws)
    source = Path(__file__).parent
    modules = [
        *source.glob("analysis*.py"), source / "exploratory.py",
        source / "efficiency.py",
    ]
    manifest = {
        "schema_version": 1,
        "input": study.identity,
        "design": asdict(study.design),
        "configuration": asdict(config),
        "configuration_sha256": _digest(asdict(config)),
        "analysis_source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(modules)
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            **{name: version(name) for name in (
                "scipy", "scikit-learn", "PyYAML", "torch", "torchvision"
            )},
        },
        "bootstrap": {
            "algorithm": "numpy.random.Generator(PCG64)",
            "master_seed": config.bootstrap_seed,
            "seed_order": study.design.seeds,
            "unit": "matched seed across all fixed classes and strategies",
            "shape": draws.shape,
            "encoding": "little-endian int64, C order",
            "indices_sha256": hashlib.sha256(
                draws.astype("<i8", copy=False).tobytes(order="C")
            ).hexdigest(),
            "interval": "percentile",
            "quantiles": PERCENTILES,
        },
        "primary_outcomes": PRIMARY,
        "contrast": "strategy minus random",
        "relative_improvement": "direction-adjusted difference / random mean (%)",
        "zero_denominator": "blank",
        "sd_ddof": 1,
        "exploratory_associations": {
            "predictors": PREDICTORS,
            "outcomes": OUTCOMES,
            "methods": METHODS,
            "estimator": "Pearson on pooled within-class deviations by strategy",
            "ranks": "scipy.stats.rankdata(method='average') within class",
            "undefined": "blank for empty subset or zero within-class variation",
        },
        "leave_one_class_out": "omit each original class, keep all paired seeds",
        "acquisition_curves": "cumulative acquired_missing_count at each budget",
        "runtime": {
            "components": COMPONENTS,
            "bookkeeping_seconds": "wall minus measured times, floored at zero",
            "negative_residual_tolerance_seconds": RESIDUAL_TOLERANCE_SECONDS,
            "share": "component total / wall total by strategy",
            "vs_random": "ratio and signed difference of mean wall seconds",
            "quartiles": "linear",
        },
        "pareto": {
            "wall_seconds_mean": "minimize",
            "other_objective_means": OBJECTIVES,
            "dominance": "no worse on both and strictly better on at least one",
            "precision": "unrounded",
        },
        "tables": {},
    }
    output = output.resolve()
    output.mkdir(parents=True)
    for name, rows in tables.items():
        filename = f"{name}.csv"
        payload = _csv(iter(rows))
        publish(output / filename, payload)
        manifest["tables"][filename] = {
            "rows": len(rows),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    publish(output / "manifest.json", json_bytes(manifest))
