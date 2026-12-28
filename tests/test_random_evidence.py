"""Temporary validation evidence, failure preservation and CLI boundaries."""

import csv
import hashlib
import json
import runpy
import statistics
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from al_discovery import random_evidence as evidence
from al_discovery import random_plots
from al_discovery.random_simulation import FirstHits, InvariantFailure
from al_discovery.random_validation import (
    MathematicalFailure,
    SyntheticConfig,
    load_validation_config,
)

ROOT = Path(__file__).resolve().parents[1]
MAIN = runpy.run_path(str(ROOT / "scripts/validate_random_baseline.py"))["main"]
CONFIG = ["--config", str(ROOT / "configs/random_validation.yaml")]
SMALL = SyntheticConfig(10, 2, 2, 6, 45, 45, 81007, 0.01)
ENUMERATED = FirstHits((9, 8, 7, 6, 5, 4), 6)


def _strict(path: Path) -> dict:
    return json.loads(path.read_text(), parse_constant=pytest.fail)


def test_review_preserves_counts_curves_and_zero_survival_plots(tmp_path: Path) -> None:
    biased = FirstHits((45, 0, 0, 0, 0, 0), 0)
    with (
        patch.object(evidence, "simulate_production", return_value=biased) as sampler,
        patch.object(evidence, "simulate_reference", return_value=ENUMERATED) as draw,
    ):
        assert evidence.run_validation(SMALL, tmp_path, "offline") == "review"
        with pytest.raises(FileExistsError):
            evidence.run_validation(SMALL, tmp_path, "offline")
    sampler.assert_called_once_with(SMALL)
    draw.assert_called_once_with(SMALL)
    folder = tmp_path / "offline"
    manifest = _strict(folder / "manifest.json")
    results = _strict(folder / "results.json")
    assert manifest["schema_version"] == results["schema_version"] == 1
    assert manifest["status"] == results["statistical_status"] == "review"
    assert manifest["validation_id"] == results["validation_id"] == "offline"
    assert manifest["configuration"] == asdict(SMALL)
    canonical = json.dumps(asdict(SMALL), sort_keys=True).encode()
    assert manifest["configuration_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert manifest["source_origin"] == "synthetic"
    assert manifest["source_commit"] is None
    assert datetime.fromisoformat(manifest["created_utc"]).tzinfo == timezone.utc
    assert manifest["elapsed_seconds"] >= 0
    assert manifest["environment"]["scipy"] == version("scipy")
    assert manifest["rng"]["algorithm"] == "PCG64"
    assert manifest["rng"]["master_seed"] == 81007
    assert manifest["criteria"]["test_count"] == 6
    report = (folder / "validation_report.md").read_text()
    assert "production at 2 labels" in report and "review" in report
    with (folder / "discovery_curve.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8
    for name in ("production", "reference"):
        data = results["methods"][name]
        hits = data["hits"]
        assert sum(hits["counts"]) + hits["censored"] == data["simulations"] == 45
        costs = [6] * hits["censored"]
        for t, count in enumerate(hits["counts"], 1):
            costs.extend([t + t % 2] * count)
        assert statistics.mean(costs) == data["mean_capped_cost"]
        assert statistics.stdev(costs) == pytest.approx(data["capped_cost_sd"])
        curve = [row for row in rows if row["method"] == name]
        assert [int(row["budget"]) for row in curve] == [0, 2, 4, 6]
        assert [int(row["round_number"]) for row in curve] == [0, 1, 2, 3]
        charges = sum(int(r["budget"]) * int(r["new_discoveries"]) for r in curve)
        assert charges + 6 * hits["censored"] == sum(costs)
        assert data["curve"][0]["raw_p"] is data["curve"][0]["adjusted_p"] is None
        for row, point in zip(curve, data["curve"], strict=True):
            assert row == {k: "" if v is None else str(v) for k, v in point.items()}
            k = sum(hits["counts"][:int(row["budget"])])
            assert k == int(row["discoveries"]) == 45 - int(row["survivors"])
            assert k / 45 == float(row["empirical_discovery"])
    assert float(rows[3]["empirical_survival"]) == 0
    assert results["methods"]["reference"]["status"] == "consistent"
    for stem in ("discovery", "deviations", "survival"):
        with Image.open(folder / "figures" / f"{stem}.png") as image:
            assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
            image.verify()
        pdf = (folder / "figures" / f"{stem}.pdf").read_bytes()
        assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    assert not list(folder.rglob("*.tmp"))


def test_production_manifest_without_simulation() -> None:
    config = load_validation_config(CONFIG[1])
    with patch.object(evidence, "_source", return_value=("a" * 40, "local Git HEAD")):
        manifest = evidence._manifest(config, "planned")
    assert manifest["source_commit"] == "a" * 40
    assert manifest["reference"] == {
        "method": "scipy.stats.nhypergeom.rvs + 1", "M": 49820, "n": 44820, "r": 1,
    }
    assert manifest["criteria"]["review_if_raw_p_at_most"] == 0.00025
    assert manifest["criteria"]["test_count"] == 40


def test_single_replication_and_undefined_variance(tmp_path: Path) -> None:
    config = replace(
        SMALL, missing_count=10, production_simulations=1, reference_simulations=1
    )
    with patch.object(random_plots, "save_figures"):
        assert evidence.run_validation(config, tmp_path, "one") == "consistent"
    results = _strict(tmp_path / "one/results.json")
    for result in results["methods"].values():
        assert result["capped_cost_sd"] is result["capped_cost_mcse"] is None
        assert result["mean_capped_cost"] == 2


@pytest.mark.parametrize("name", ["", "..", "/absolute", "a/b", "?", "a" * 81])
def test_unsafe_id(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        evidence.run_validation(SMALL, tmp_path, name)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("phase,error,status", [
    ("audit_math", MathematicalFailure, "mathematical_failure"),
    ("simulate_production", InvariantFailure, "invariant_failure"),
    ("save_figures", OSError, "technical_failure"),
])
def test_failures_are_distinct(
    tmp_path: Path, phase: str, error: type[Exception], status: str
) -> None:
    module = random_plots if phase == "save_figures" else evidence
    with (
        patch.object(module, phase, side_effect=error("fixture")),
        pytest.raises(error),
    ):
        evidence.run_validation(SMALL, tmp_path, "failure")
    manifest = _strict(tmp_path / "failure/manifest.json")
    assert manifest["status"] == status and "fixture" in manifest["error"]
    if phase == "save_figures":
        assert (tmp_path / "failure/results.json").exists()
        assert manifest["statistical_status"] in ("review", "consistent")
    else:
        assert manifest["statistical_status"] is None


@pytest.mark.parametrize("mode", ["dry-run", "check-config"])
def test_inspection_is_offline(
    mode: str, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    with patch.dict(MAIN.__globals__, run_validation=Mock(side_effect=AssertionError)):
        MAIN([mode, *CONFIG, "--output-root", str(tmp_path)])
    assert not list(tmp_path.iterdir())
    output = capsys.readouterr().out
    if mode == "dry-run":
        for text in ("10000", "1000000", "81007", "E[C]=12.1724", "E[T]=9.9622",
                     "tests=40", "0.00025", "manifest.json", "S(B)="):
            assert text in output
    else:
        assert "Valid" in output


@pytest.mark.parametrize("args,code", [
    (["--help"], 0), ([], 2), (["run", *CONFIG], 2),
    (["run", *CONFIG, "--output-root", "here"], 2),
    (["run", *CONFIG, "--validation-id", "id"], 2),
    (["check-config", "--config", "absent.yaml"], 2),
    (["dry-run", *CONFIG, "--synthetic"], 2),
])
def test_usage_errors_and_help(args: list[str], code: int) -> None:
    with patch.dict(MAIN.__globals__, run_validation=Mock(side_effect=AssertionError)):
        with pytest.raises(SystemExit) as exc:
            MAIN(args)
    assert exc.value.code == code


@pytest.mark.parametrize("status,code", [
    ("consistent", 0), ("review", 3), (MathematicalFailure, 4),
    (InvariantFailure, 5), (OSError, 1), (KeyboardInterrupt, 130),
])
def test_mocked_execution_exit_codes(
    status: str | type[BaseException], code: int, tmp_path: Path
) -> None:
    if isinstance(status, str):
        runner = Mock(return_value=status)
    else:
        runner = Mock(side_effect=status)
    args = ["run", *CONFIG, "--output-root", str(tmp_path), "--validation-id", "test"]
    with patch.dict(MAIN.__globals__, run_validation=runner):
        if code:
            with pytest.raises(SystemExit) as exc:
                MAIN(args)
            assert exc.value.code == code
        else:
            MAIN(args)
    runner.assert_called_once_with(load_validation_config(CONFIG[1]), tmp_path, "test")
    assert not list(tmp_path.iterdir())
