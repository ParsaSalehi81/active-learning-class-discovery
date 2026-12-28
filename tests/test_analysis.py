"""Offline primary-shaped evidence and independent statistical references."""

import csv
import hashlib
import json
import runpy
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from al_discovery import analysis_input, study_plan
from al_discovery.analysis import analysis_tables, bootstrap_indices
from al_discovery.analysis_export import run_analysis
from al_discovery.analysis_input import (
    AnalysisConfig,
    PrimaryStudy,
    load_analysis_config,
    load_primary,
)
from al_discovery.cache import FeatureCache, _specification
from al_discovery.discovery import DiscoveryOutcome
from al_discovery.features import Embeddings
from al_discovery.preflight_environment import ROOT, Profile, load_environment_profile
from al_discovery.records import Checkpoint, RunRecord, run_identity, validate_record
from al_discovery.run_config import _digest
from al_discovery.storage import IntegrityError, _filename, bind_manifest, json_bytes
from al_discovery.study_config import RunKey, load_study_config
from al_discovery.summary import SummaryError, export_summaries

CONFIG = ROOT / "configs/analysis.yaml"
SEEDS = (81, 42, 123, 2023, 2026, 17, 314, 512, 1024, 2025)
INDEX_HASH = "c8e7c908310b616bdfdecd25e48759dea48e726271b08c0497615a48d4cdb69d"


def _cache() -> FeatureCache:
    # Only IDs and labels are used to construct the plan. No model or cache I/O.
    metadata = {
        "schema_version": 1,
        "specification": _specification(),
        "provenance": {
            "created_utc": "2026-01-01T00:00:00+00:00",
            "source_commit": load_environment_profile().feature_source_commit,
            "batch_size": 128, "num_workers": 2, "device": "cpu",
            "hardware": "fixture", "pin_memory": False,
            "shuffle": False, "drop_last": False,
            "versions": dict.fromkeys(("python", "numpy", "torch", "torchvision"), "x"),
        },
        "arrays": {},
    }
    partitions = {}
    for split, size in (("train", 50000), ("test", 10000)):
        ids = np.arange(size)
        partitions[split] = Embeddings(np.empty((size, 0)), ids % 10, ids)
        for name in ("features", "labels", "indices"):
            features = name == "features"
            metadata["arrays"][f"{split}_{name}.npy"] = {
                "shape": [size, 512] if features else [size],
                "dtype": "float32" if features else "int64",
                "sha256": "a" * 64,
            }
    return FeatureCache(partitions, metadata)


def _record(expected: study_plan.ExpectedRun, manifest: dict) -> RunRecord:
    config = expected.config
    missing = config.missing_class
    index = SEEDS.index(config.seed)
    cost = [None, 100] + [50] * 8
    if config.strategy == "entropy":
        cost[2] = 90 if missing % 2 else 10
    elif config.strategy == "margin":
        cost = list(range(5, 51, 5))
    elif config.strategy == "least_confidence":
        cost = [None] * 10
    hit = cost[index]
    outcome = DiscoveryOutcome(
        hit is not None, hit, hit // 5 if hit else None, hit, hit or 100,
        100, True, hit is None,
    )
    other = (missing + 1) % 10
    labels = tuple(missing if i == hit else other for i in range(1, 101))
    pool = (i for i in range(50000) if i % 10 == other and i not in expected.indices)
    indices = tuple(missing if label == missing else next(pool) for label in labels)
    accuracy = 0.6 if config.strategy == "entropy" else 0.5
    points = []
    for step in range(21):
        end = step * 5
        batch = slice(max(0, end - 5), end)
        found = hit is not None and hit <= end
        observed = tuple(i for i in range(10) if found or i != missing)
        points.append(Checkpoint(
            step, end, 180 + end, 49820 - end, len(observed), observed,
            indices[batch], labels[batch], int(found),
            accuracy if step else 0.5, 0.25 if found else 0.0, 0.45,
            1, 0.0, 0.0, 0.0, 0.0, 0.0,
        ))
    return RunRecord(
        1, run_identity(config, expected.indices, expected.labels), config,
        manifest["feature_metadata"], manifest["environment"],
        expected.indices, expected.labels, indices, labels, tuple(points), outcome,
        0.5975 if accuracy == 0.6 else 0.5, 0.0, float(index),
    )


@pytest.fixture(scope="module")
def evidence(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("extracted") / "primary" / "fixture"
    runs = folder / "runs"
    runs.mkdir(parents=True)
    (folder / "summaries").mkdir()
    design = load_study_config(ROOT / "configs/primary.yaml")
    source = AnalysisConfig().source_commit
    environment = dict.fromkeys(
        ("python", "numpy", "scipy", "sklearn", "threadpoolctl", "platform",
         "machine", "blas"), "fixture"
    )
    environment["sklearn"] = "1.6.1"
    with (
        patch.object(study_plan, "_source", return_value=(source, "local Git HEAD")),
        patch.object(study_plan, "_environment", return_value=environment),
    ):
        plan = study_plan.build_plan(design, "fixture", _cache(), source)
    manifest_id = bind_manifest(folder, plan.manifest, create=True)
    records = {}
    for key, expected in plan.runs.items():
        record = _record(expected, plan.manifest)
        payload = record.to_json().encode()
        (runs / _filename(manifest_id, key, payload)).write_bytes(payload)
        records[key] = record
    export_summaries(
        folder / "summaries", "fixture", "primary", manifest_id, tuple(records), records
    )
    return folder


def _fixture_profile() -> Profile:
    raw = json.dumps(_cache().metadata, indent=2) + "\n"
    return replace(
        load_environment_profile(),
        metadata_file_sha256=hashlib.sha256(raw.encode()).hexdigest(),
    )


@pytest.fixture
def trusted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analysis_input, "load_environment_profile", _fixture_profile)


@pytest.fixture(scope="module")
def study(evidence: Path) -> PrimaryStudy:
    with patch.object(analysis_input, "load_environment_profile", _fixture_profile):
        return load_primary(evidence, AnalysisConfig())


@pytest.fixture(scope="module")
def tables(study: PrimaryStudy) -> dict:
    config = AnalysisConfig()
    return analysis_tables(study, config, bootstrap_indices(config))


def _one(rows: list[dict], **match: object) -> dict:
    result, = (r for r in rows if all(r[k] == v for k, v in match.items()))
    return result


def test_draws() -> None:
    config = load_analysis_config(CONFIG)
    draws = bootstrap_indices(config)
    assert draws.shape == (10000, 10)
    assert draws.dtype == np.int64
    assert draws[0].tolist() == [2, 8, 8, 1, 1, 0, 9, 3, 1, 9]
    assert hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest() == INDEX_HASH


def test_censoring_and_checkpoint_denominators(tables: dict) -> None:
    random = _one(tables["strategy_summary"], strategy="random")
    assert random["n"] == 100
    assert random["unsuccessful_count"] == 10
    assert random["unsuccessful_rate"] == 0.1
    assert random["capped_discovery_cost_mean"] == 60
    assert random["final_missing_recall_mean"] == 0.225
    assert random["wall_seconds_mean"] == 4.5
    assert random["final_macro_f1_mean"] == pytest.approx(0.45)
    curve = [r for r in tables["discovery_curves"]
             if r["strategy"] == "random" and r["missing_class"] == 0]
    assert [r["annotations"] for r in curve] == list(range(0, 101, 5))
    assert [r["discovery_probability"] for r in curve] == [0] * 10 + [0.8] * 10 + [0.9]
    assert all(r["n"] == 10 for r in curve)
    assert curve[-1]["discovered_count"] == 9
    for seed, observed in [(81, None), (42, 100)]:
        row = _one(tables["paired_runs"], strategy="random", missing_class=0, seed=seed)
        assert row["discovery_cost"] == observed
        assert row["right_censored"] is (observed is None)
        assert row["capped_discovery_cost"] == 100


def test_sample_statistics_and_learning(tables: dict) -> None:
    row = _one(tables["class_summary"], strategy="margin", missing_class=3)
    assert row["n"] == 10
    assert row["capped_discovery_cost_sd"] == pytest.approx((2062.5 / 9) ** 0.5)
    assert row["capped_discovery_cost_q1"] == 16.25
    assert row["capped_discovery_cost_median"] == 27.5
    assert row["capped_discovery_cost_q3"] == 38.75
    assert row["capped_discovery_cost_iqr"] == 22.5
    for budget, expected in ((0, 0.5), (5, 0.6), (100, 0.6)):
        point = _one(tables["learning_curves"], strategy="entropy",
                     missing_class="all", annotations=budget)
        assert point["accuracy_mean"] == pytest.approx(expected)


def test_paired_contrasts_and_seed_blocks(tables: dict) -> None:
    rows = tables["paired_effects"]
    cost = dict(strategy="entropy", metric="capped_discovery_cost")
    # Seed 123 alone changes by -40 in even classes and +40 in odd ones.
    # Shared draws cancel this for every overall replicate.
    for missing, bounds in [(0, (-4, -12, 0)), (1, (4, 0, 12)), ("all", (0, 0, 0))]:
        row = _one(rows, missing_class=missing, **cost)
        assert (row["difference"], row["ci_low"], row["ci_high"]) == bounds
        assert row["difference_pp"] is None
        assert row["relative_improvement_pct"] == pytest.approx(-100 * bounds[0] / 60)
    effect = _one(rows, strategy="entropy", missing_class="all", metric="naulc")
    # One half-weight endpoint at 0.5, remaining 19.5 weights at 0.6.
    assert effect["difference"] == pytest.approx(0.0975)
    assert effect["difference_pp"] == pytest.approx(9.75)
    assert effect["ci_low_pp"] == pytest.approx(9.75)
    assert effect["ci_high_pp"] == pytest.approx(9.75)
    assert effect["relative_improvement_pct"] == pytest.approx(19.5)
    assert effect["n_pairs"] == 100


def test_leave_one_seed_out(tables: dict) -> None:
    rows = tables["leave_one_seed_out"]
    match = dict(strategy="entropy", metric="capped_discovery_cost")
    for seed in SEEDS:
        row = _one(rows, missing_class=0, omitted_seed=seed, **match)
        assert row["n_pairs"] == 9
        assert row["difference"] == pytest.approx(0 if seed == 123 else -40 / 9)
        overall = _one(rows, missing_class="all", omitted_seed=seed, **match)
        assert overall["n_pairs"] == 90
        assert overall["difference"] == 0
        assert overall["random_unsuccessful_rate"] == (0 if seed == 81 else 1 / 9)


def test_leave_one_class_out(tables: dict) -> None:
    rows = tables["leave_one_class_out"]
    assert all(r["n_pairs"] == 90 for r in rows)
    for omitted in range(10):
        for strategy in ("margin", "entropy", "least_confidence", "k_center"):
            match = dict(strategy=strategy, omitted_class=omitted)
            cost = _one(rows, metric="capped_discovery_cost", **match)
            area = _one(rows, metric="naulc", **match)
            # Entropy changes one seed by -40 in even and +40 in odd classes.
            expected = {
                "entropy": (40 if omitted % 2 == 0 else -40) / 90,
                "margin": 27.5 - 60, "least_confidence": 100 - 60, "k_center": 0,
            }
            assert cost["difference"] == pytest.approx(expected[strategy])
            assert cost["random_unsuccessful_rate"] == 0.1
            assert cost["strategy_unsuccessful_rate"] == {
                "margin": 0, "least_confidence": 1,
            }.get(strategy, 0.1)
            assert area["difference"] == pytest.approx(
                0.0975 if strategy == "entropy" else 0
            )


def test_timing_alignment(tables: dict) -> None:
    for run, timing in zip(
        tables["paired_runs"], tables["runtime_decomposition"], strict=True
    ):
        for field in ("study_id", "run_id", "strategy", "seed", "missing_class"):
            assert timing[field] == run[field]
        assert timing["bookkeeping_seconds"] == timing["wall_seconds"]
        assert timing["wall_seconds"] == run["wall_seconds"]


def test_acquisition_trajectories(study: PrimaryStudy) -> None:
    # Add two later hits to a seed that already has a hit at 50.
    key = RunKey(7, 123, "random")
    run = study.runs[key]
    indices = list(run.acquired_indices)
    indices[54], indices[64] = 17, 27
    labels = tuple(i % 10 for i in indices)
    points = []
    for point in run.checkpoints:
        end = point.annotations
        batch = slice(max(0, end - 5), end)
        points.append(replace(
            point, acquired_missing_count=labels[:end].count(7),
            batch_indices=tuple(indices[batch]), batch_labels=labels[batch],
        ))
    changed = replace(
        run, acquired_indices=tuple(indices), acquired_labels=labels,
        checkpoints=tuple(points),
    )
    validate_record(changed)
    modified = replace(study, runs={**study.runs, key: changed})
    config = AnalysisConfig()
    rows = analysis_tables(modified, config, bootstrap_indices(config))[
        "acquisition_curves"
    ]
    starts = [r for r in rows if r["annotations"] == 0]
    assert len(starts) == 55
    assert all(r["acquired_missing_count_mean"] == r["acquired_missing_count_sd"]
               == 0 for r in starts)
    curve = [r for r in rows if r["strategy"] == "random" and r["missing_class"] == 7]
    expected = [0] * 10 + [0.8, 0.9, 0.9] + [1.0] * 7 + [1.1]
    assert [r["acquired_missing_count_mean"] for r in curve] == expected
    assert all(r["n"] == 10 for r in curve)
    # Final counts are one zero, eight ones and one three.
    assert curve[-1]["acquired_missing_count_sd"] == pytest.approx((4.9 / 9) ** 0.5)
    final = _one(rows, strategy="random", missing_class="all", annotations=100)
    assert final["n"] == 100
    assert final["acquired_missing_count_mean"] == 0.92


def test_linear_percentiles_and_zero_baseline(study: PrimaryStudy) -> None:
    runs = dict(study.runs)
    for seed in SEEDS:
        key = RunKey(0, seed, "random")
        runs[key] = replace(runs[key], naulc=0.0)
    # A two-replicate numerical fixture isolates interpolation between -40 and 0.
    draws = np.array([[2] * 10, [0] * 10], dtype=np.int64)
    tables = analysis_tables(replace(study, runs=runs), AnalysisConfig(), draws)
    rows = tables["paired_effects"]
    cost = _one(rows, strategy="entropy", missing_class=0,
                metric="capped_discovery_cost")
    assert (cost["ci_low"], cost["ci_high"]) == pytest.approx((-39, -1))
    area = _one(rows, strategy="entropy", missing_class=0, metric="naulc")
    assert area["relative_improvement_pct"] is None
    assert area["difference"] == pytest.approx(0.5975)


def _hashes(folder: Path) -> dict:
    return {
        p.relative_to(folder): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob("*") if p.is_file()
    }


def test_repeatable_exports(evidence: Path, tmp_path: Path, trusted: None) -> None:
    original = _hashes(evidence)
    first, second = tmp_path / "first", tmp_path / "second"
    with patch("al_discovery.analysis_export.bootstrap_indices",
               wraps=bootstrap_indices) as generate:
        run_analysis(evidence, first, load_analysis_config(CONFIG))
        generate.assert_called_once()
    main = runpy.run_path(str(ROOT / "scripts/analyze_study.py"))["main"]
    main(["--input-dir", str(evidence), "--output-dir", str(second),
          "--config", str(CONFIG)])
    assert _hashes(first) == _hashes(second)
    assert _hashes(evidence) == original
    manifest = json.loads((first / "manifest.json").read_bytes())
    assert manifest["input"]["checkpoints"] == 10500
    assert manifest["input"]["runs"] == 500
    assert manifest["bootstrap"]["seed_order"] == list(SEEDS)
    assert manifest["bootstrap"]["indices_sha256"] == INDEX_HASH
    for module in ("analysis", "analysis_export", "analysis_input",
                   "efficiency", "exploratory"):
        path = ROOT / "src/al_discovery" / f"{module}.py"
        assert manifest["analysis_source_sha256"][path.name] == hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    assert set(manifest["exploratory_associations"]["methods"]) == {
        "within_class", "discovered_only", "within_class_rank",
    }
    assert manifest["runtime"]["negative_residual_tolerance_seconds"] == 1e-9
    assert manifest["pareto"]["other_objective_means"]["naulc"] == "maximize"
    counts = {
        "strategy_summary": 5, "class_summary": 50, "paired_runs": 500,
        "paired_effects": 88, "leave_one_seed_out": 880,
        "learning_curves": 1155, "discovery_curves": 1155,
        "exploratory_associations": 90, "leave_one_class_out": 80,
        "acquisition_curves": 1155, "runtime_decomposition": 500,
        "runtime_efficiency": 5, "pareto_membership": 15,
    }
    assert set(manifest["tables"]) == {f"{name}.csv" for name in counts}
    for name, count in counts.items():
        path = first / f"{name}.csv"
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == count
        assert manifest["tables"][path.name] == {
            "rows": count, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        if name == "paired_runs":
            assert rows[0]["discovery_cost"] == ""
            assert rows[0]["right_censored"] == "True"
            assert rows[1]["random_run_id"] == rows[0]["run_id"]
            assert rows[1]["split_id"] == rows[0]["split_id"]
        if name == "exploratory_associations":
            empty = [r for r in rows if r["strategy"] == "least_confidence"
                     and r["method"] == "discovered_only"]
            assert len(empty) == 6
            assert all(r["correlation"] == "" and r["n"] == r["n_classes"] == "0"
                       for r in empty)
            assert all(r["n"] == "100" and r["n_classes"] == "10"
                       for r in rows if r["method"] != "discovered_only")
        if name == "runtime_efficiency":
            random = _one(rows, strategy="random")
            assert random["n"] == "100"
            for stat, expected in {
                "mean": 4.5, "median": 4.5, "q1": 2, "q3": 7,
                "sd": (825 / 99) ** 0.5, "total": 450,
            }.items():
                assert float(random[f"wall_seconds_{stat}"]) == pytest.approx(expected)
    with pytest.raises(FileExistsError):
        run_analysis(evidence, first, AnalysisConfig())


def test_output_isolation(evidence: Path, tmp_path: Path) -> None:
    shortcut = tmp_path / "shortcut"
    shortcut.symlink_to(evidence)
    with pytest.raises(ValueError, match="outside"):
        run_analysis(evidence, shortcut / "results", AnalysisConfig())
    assert not (evidence / "results").exists()


@pytest.mark.parametrize("setting", ["replications", "bootstrap_seed", "source_commit"])
def test_locked_config(tmp_path: Path, setting: str) -> None:
    path = tmp_path / "analysis.yaml"
    path.write_text(json.dumps({**asdict(AnalysisConfig()), setting: 1}))
    with pytest.raises(ValueError, match="Unapproved"):
        load_analysis_config(path)


def test_wrong_feature_identity(evidence: Path) -> None:
    with pytest.raises(IntegrityError, match="feature metadata"):
        load_primary(evidence, AnalysisConfig())


@pytest.mark.parametrize("change", ["pilot", "source_commit", "feature_source_commit"])
def test_wrong_manifest(evidence: Path, tmp_path: Path, change: str) -> None:
    manifest = json.loads((evidence / "manifest.json").read_bytes())
    del manifest["manifest_sha256"]
    if change == "pilot":
        settings = asdict(load_study_config(ROOT / "configs/pilot.yaml"))
        manifest.update(study_type="pilot", configuration=settings,
                        configuration_sha256=_digest(settings), expected_runs=5)
    elif change == "source_commit":
        manifest[change] = "b" * 40
    else:
        manifest[change] = "b" * 40
        manifest["feature_metadata"]["provenance"]["source_commit"] = manifest[change]
        manifest["feature_manifest_sha256"] = _digest(manifest["feature_metadata"])
    (tmp_path / "runs").mkdir()
    (tmp_path / "summaries").mkdir()
    (tmp_path / "manifest.json").write_bytes(
        json_bytes(dict(manifest, manifest_sha256=_digest(manifest)))
    )
    with pytest.raises(IntegrityError, match="design or source"):
        load_primary(tmp_path, AnalysisConfig())


@pytest.mark.parametrize("change", ["censor", "accuracy", "budget", "incomplete"])
def test_bad_sealed_record(evidence: Path, tmp_path: Path, change: str) -> None:
    shutil.copy(evidence / "manifest.json", tmp_path)
    (tmp_path / "summaries").mkdir()
    runs = tmp_path / "runs"
    runs.mkdir()
    original = next((evidence / "runs").iterdir())
    record = json.loads(original.read_bytes())
    if change == "censor":
        discovery = record["discovery"]
        discovery["right_censored"] = not discovery["right_censored"]
    elif change == "incomplete":
        record["checkpoints"].pop()
    else:
        metric = "accuracy" if change == "accuracy" else "annotations"
        record["checkpoints"][1][metric] = 2
    payload = json.dumps(record).encode()
    digest = json.loads((tmp_path / "manifest.json").read_bytes())["manifest_sha256"]
    filename = _filename(digest, record["identity"]["run_id"], payload)
    (runs / filename).write_bytes(payload)
    with pytest.raises(IntegrityError, match="Invalid record"):
        load_primary(tmp_path, AnalysisConfig())


@pytest.mark.parametrize("change", ["missing", "duplicate", "split", "initial", "env"])
def test_bad_run_set(
    study: PrimaryStudy, evidence: Path, change: str, trusted: None
) -> None:
    records = {r.identity.run_id: r for r in study.runs.values()}
    run = study.runs[RunKey(0, 81, "entropy")]
    del records[run.identity.run_id]
    if change == "duplicate":
        records["extra"] = study.runs[RunKey(0, 42, "entropy")]
    elif change == "split":
        other = study.runs[RunKey(0, 42, "entropy")]
        identity = run_identity(run.config, other.initial_indices, other.initial_labels)
        records[identity.run_id] = replace(
            run, identity=identity, initial_indices=other.initial_indices,
            initial_labels=other.initial_labels,
        )
    elif change == "initial":
        first, *rest = run.checkpoints
        records[run.identity.run_id] = replace(
            run, checkpoints=(replace(first, macro_f1=0.3), *rest)
        )
    elif change == "env":
        records[run.identity.run_id] = replace(
            run, environment={**run.environment, "python": "different"}
        )
    with patch.object(analysis_input, "read_records", return_value=records):
        with pytest.raises(IntegrityError, match="500|Duplicate|Unpaired|provenance"):
            load_primary(evidence, AnalysisConfig())


def test_resealed_summary_mismatch(
    evidence: Path, tmp_path: Path, trusted: None
) -> None:
    folder = shutil.copytree(evidence, tmp_path / "study")
    summaries = folder / "summaries"
    csv_file = summaries / "checkpoints.csv"
    csv_file.write_bytes(csv_file.read_bytes() + b"\n")
    marker = summaries / "complete.json"
    data = json.loads(marker.read_bytes())
    data["sha256"][csv_file.name] = hashlib.sha256(csv_file.read_bytes()).hexdigest()
    marker.write_bytes(json_bytes(data))
    before = _hashes(folder)
    output = tmp_path / "result"
    with pytest.raises(SummaryError, match="CSV differs"):
        run_analysis(folder, output, AnalysisConfig())
    assert _hashes(folder) == before
    assert not output.exists()
