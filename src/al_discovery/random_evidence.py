"""One-shot execution and isolated publication of random validation evidence."""

import csv
import platform
import re
import time
from dataclasses import asdict, fields
from importlib.metadata import version
from io import StringIO
from pathlib import Path

from .random_audit import Checkpoint, MethodResult, audit_method
from .random_simulation import (
    PRODUCTION_KEY,
    REFERENCE_KEY,
    InvariantFailure,
    simulate_production,
    simulate_reference,
)
from .random_validation import (
    COST_TOLERANCE,
    PROBABILITY_TOLERANCE,
    MathematicalFailure,
    ValidationConfig,
    audit_math,
)
from .run_config import _digest
from .storage import json_bytes, publish, utc_now
from .study_plan import _source


def _manifest(config: ValidationConfig, validation_id: str) -> dict:
    commit, origin = (None, "synthetic") if config.synthetic else _source(None)
    settings = asdict(config)
    return {
        "schema_version": 1,
        "validation_id": validation_id,
        "created_utc": utc_now(),
        "source_commit": commit,
        "source_origin": origin,
        "configuration": settings,
        "configuration_sha256": _digest(settings),
        "checkpoints": list(config.checkpoints),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            **{name: version(name) for name in (
                "numpy", "scipy", "matplotlib", "scikit-learn", "PyYAML"
            )},
        },
        "rng": {
            "algorithm": "PCG64",
            "master_seed": config.master_seed,
            "seed_sequence_spawn_keys": {
                "production": [PRODUCTION_KEY, "zero-based replication"],
                "reference": [REFERENCE_KEY],
            },
        },
        "production": {
            "method": "al_discovery.acquisition.select_random",
            "oracle": "zero-based original IDs below missing_count are targets",
        },
        "reference": {
            "method": "scipy.stats.nhypergeom.rvs + 1",
            "M": config.population_size,
            "n": config.population_size - config.missing_count,
            "r": 1,
        },
        "criteria": {
            "max_probability_error": PROBABILITY_TOLERANCE,
            "max_cost_error": COST_TOLERANCE,
            "test": "scipy.stats.binomtest",
            "alternative": "two-sided",
            "correction": "Bonferroni",
            "test_count": config.test_count,
            "familywise_alpha": config.familywise_alpha,
            "review_if_raw_p_at_most": config.individual_alpha,
        },
    }


def _csv(results: dict[str, MethodResult]) -> bytes:
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=[f.name for f in fields(Checkpoint)])
    writer.writeheader()
    for result in results.values():
        writer.writerows(asdict(row) for row in result.curve)
    return output.getvalue().encode()


def _report(manifest: dict, audit: dict, results: dict[str, MethodResult]) -> bytes:
    criteria = manifest["criteria"]
    threshold = criteria["review_if_raw_p_at_most"]
    lines = [
        f"# Random baseline validation · {manifest['validation_id']}",
        "",
        f"**{manifest['statistical_status']}** ({manifest['source_origin']})",
        "",
        f"Maximum absolute CDF error {audit['max_absolute_probability_error']:.6g}. "
        f"Absolute capped cost error {audit['absolute_capped_cost_error']:.6g}.",
        "",
        f"Expected uncapped position {audit['expected_first_position']:.8g}. "
        f"Expected capped batch cost {audit['expected_capped_cost']:.8g} labels.",
        "",
        "| Method | n | Misses | Miss rate | Mean capped cost | MCSE | Max abs. Δ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in results.items():
        se = result.capped_cost_mcse
        lines.append(
            f"| {name} | {result.simulations:,} | {result.unsuccessful_count} "
            f"| {result.unsuccessful_rate:.6g} | {result.mean_capped_cost:.8g} "
            f"| {'undefined' if se is None else format(se, '.6g')} "
            f"| {result.max_absolute_difference:.6g} |"
        )
    lines.extend([
        "",
        f"Review raw two-sided exact binomial p ≤ {threshold} "
        f"across {criteria['test_count']} Bonferroni tests. See `discovery_curve.csv`.",
        "",
        "Finite simulations cannot prove correctness. Investigate flagged budgets "
        "without changing the design or rerunning for a pass.",
        "",
    ])
    for name, result in results.items():
        for row in result.curve:
            if row.status == "review":
                lines.append(f"- {name} at {row.budget} labels, raw p = {row.raw_p}")
    return ("\n".join(lines) + "\n").encode()


def run_validation(
    config: ValidationConfig, output_root: Path, validation_id: str
) -> str:
    """Reserve a fresh ID, preserve discrepancies and publish status last."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", validation_id):
        raise ValueError("Unsafe validation ID")
    manifest = _manifest(config, validation_id)
    folder = output_root / validation_id
    folder.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    manifest["status"] = "technical_failure"
    manifest["statistical_status"] = None
    try:
        audit = audit_math(config)
        results = {}
        for name, simulate in (
            ("production", simulate_production), ("reference", simulate_reference)
        ):
            results[name] = audit_method(config, name, simulate(config))
        review = any(result.status == "review" for result in results.values())
        status = "review" if review else "consistent"
        manifest["statistical_status"] = status
        data = {
            "schema_version": 1,
            "validation_id": validation_id,
            "mathematics": audit,
            "statistical_status": status,
            "methods": {name: asdict(result) for name, result in results.items()},
        }
        publish(folder / "results.json", json_bytes(data))
        publish(folder / "discovery_curve.csv", _csv(results))
        publish(folder / "validation_report.md", _report(manifest, audit, results))
        # Keep inspection free of font-cache writes and publish the numbers
        # even if the graphical backend fails to initialize.
        from .random_plots import save_figures

        save_figures(folder / "figures", results)
        manifest["status"] = status
        return status
    except (Exception, KeyboardInterrupt) as exc:
        if isinstance(exc, MathematicalFailure):
            manifest["status"] = "mathematical_failure"
        elif isinstance(exc, InvariantFailure):
            manifest["status"] = "invariant_failure"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest["elapsed_seconds"] = time.perf_counter() - start
        publish(folder / "manifest.json", json_bytes(manifest))
