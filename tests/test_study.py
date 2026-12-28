"""Independent design checks, paired execution and recovery on synthetic data."""

import json
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import yaml

from al_discovery import experiment, study, study_plan
from al_discovery.cache import FeatureCache, _provenance, _specification
from al_discovery.features import Embeddings
from al_discovery.records import RunRecord, run_identity
from al_discovery.run_config import RunConfig
from al_discovery.storage import (
    CompatibilityError,
    IntegrityError,
    read_records,
    write_record,
)
from al_discovery.study import run_study
from al_discovery.study_config import StudyConfig, load_study_config
from al_discovery.study_plan import build_plan
from al_discovery.summary import SummaryError

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
STRATEGIES = ("random", "least_confidence", "margin", "entropy", "k_center")
SEEDS = (81, 42, 123, 2023, 2026, 17, 314, 512, 1024, 2025)


@pytest.mark.parametrize(
    "name,classes,seeds,runs,pairs,rounds,annotations,fits",
    [
        ("pilot", [3], (81,), 5, 1, 100, 500, 105),
        ("primary", list(range(10)), SEEDS, 500, 100, 10000, 50000, 10500),
    ],
)
def test_approved_schedule(
    name: str,
    classes: list,
    seeds: tuple,
    runs: int,
    pairs: int,
    rounds: int,
    annotations: int,
    fits: int,
) -> None:
    config = load_study_config(CONFIGS / f"{name}.yaml")
    keys = config.schedule()
    assert keys == tuple(product(classes, seeds, STRATEGIES)) == config.schedule()
    assert len(set(keys)) == runs
    assert len({k[:2] for k in keys}) == pairs
    assert Counter(k.strategy for k in keys) == dict.fromkeys(STRATEGIES, pairs)
    if name == "primary":
        assert Counter(k.missing_class for k in keys) == dict.fromkeys(classes, 50)
        assert Counter(k.seed for k in keys) == dict.fromkeys(SEEDS, 50)
    assert config.initial_samples_per_class == 20
    steps = config.annotation_budget // config.batch_size
    assert steps + 1 == 21
    assert runs * steps == rounds
    assert runs * config.annotation_budget == annotations
    assert runs * (1 + steps) == fits


@pytest.mark.parametrize(
    "field,value",
    [
        ("study_type", "synthetic"),
        ("study_type", "primary"),
        ("study_type", "unknown"),
        ("study_type", []),
        ("synthetic", True),
        ("annotation_budget", 95),
        ("annotation_budget", 100.0),
        ("annotation_budget", True),
        ("batch_size", 1),
        ("batch_size", False),
        ("initial_samples_per_class", 1),
        ("initial_samples_per_class", 20.0),
        ("missing_classes", [3, 3]),
        ("missing_classes", [False]),
        ("missing_classes", [2]),
        ("missing_classes", [3.0]),
        ("seeds", 81),
        ("seeds", [81, 81]),
        ("seeds", [42]),
        ("seeds", [True]),
        ("seeds", []),
        ("strategies", ["random", "random"]),
        ("strategies", ["other"]),
        ("strategies", list(reversed(STRATEGIES))),
        ("strategies", [None]),
        ("classifier", "../classifier.yaml"),
        ("classifier", {}),
        ("extra", 0),
    ],
)
def test_invalid_production_yaml(tmp_path: Path, field: str, value: object) -> None:
    settings = yaml.safe_load((CONFIGS / "pilot.yaml").read_text())
    settings[field] = value
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(settings))
    (tmp_path / "classifier.yaml").write_bytes(
        (CONFIGS / "classifier.yaml").read_bytes()
    )
    with pytest.raises(ValueError):
        load_study_config(path)


@pytest.mark.parametrize(
    "old,new",
    [
        ("annotation_budget: 100", "annotation_budget: 10"),
        ("batch_size: 5", ""),
        ("batch_size: 5", "batch_size: 1\nbatch_size: 5"),
        ("0, 1", "false, 1"),
        ("81, 42", "42, 81"),
        ("2025]", "2026]"),
        ("primary", "pilot"),
    ],
)
def test_primary_configuration(tmp_path: Path, old: str, new: str) -> None:
    path = tmp_path / "primary.yaml"
    path.write_text((CONFIGS / "primary.yaml").read_text().replace(old, new))
    (tmp_path / "classifier.yaml").write_bytes(
        (CONFIGS / "classifier.yaml").read_bytes()
    )
    with pytest.raises(ValueError):
        load_study_config(path)


@pytest.mark.parametrize("line", ["C: 2.0\nC: 1.0", "C: true", "C: 2.0", ""])
def test_classifier_strict(tmp_path: Path, line: str) -> None:
    path = tmp_path / "pilot.yaml"
    path.write_bytes((CONFIGS / path.name).read_bytes())
    (tmp_path / "classifier.yaml").write_text(
        (CONFIGS / "classifier.yaml").read_text().replace("C: 1.0", line)
    )
    with pytest.raises(ValueError):
        load_study_config(path)


def _fake_production_cache() -> FeatureCache:
    # Broadcast synthetic rows and descriptors only. No actual cache files.
    arrays, partitions = {}, {}
    for split, size in (("train", 50000), ("test", 10000)):
        ids = np.arange(size, dtype=np.int64)
        rows = Embeddings(
            np.broadcast_to(np.eye(1, 512, dtype=np.float32), (size, 512)),
            ids % 10,
            ids,
        )
        partitions[split] = rows
        for name, array in vars(rows).items():
            arrays[f"{split}_{name}.npy"] = {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "sha256": "a" * 64,
            }
    return FeatureCache(
        partitions,
        {
            "specification": _specification(),
            "schema_version": 1,
            "arrays": arrays,
            "provenance": _provenance(128, 0, torch.device("cpu"), "b" * 40),
        },
    )


def test_production_binding_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = _fake_production_cache()
    monkeypatch.setattr(study_plan, "_git_commit", lambda: None)
    monkeypatch.setattr(study_plan, "__file__", str(tmp_path / "src/al_discovery/p.py"))
    pilot, primary = [
        load_study_config(CONFIGS / f"{name}.yaml") for name in ("pilot", "primary")
    ]
    for bad in (None, "short", "z" * 40):
        with pytest.raises(ValueError):
            build_plan(pilot, "id", cache, bad)
    plans = [build_plan(c, "id", cache, "c" * 40) for c in (pilot, primary)]
    first, second = plans
    assert len(first.runs) == 5 and len(second.runs) == 500
    assert first.runs.keys() < second.runs.keys()
    assert first.manifest["source_origin"] == "caller-supplied snapshot"
    assert first.manifest["source_commit"] == "c" * 40
    assert first.manifest["feature_source_commit"] == "b" * 40
    assert first.manifest["feature_metadata"] == cache.metadata
    assert first.manifest["schedule_sha256"] != second.manifest["schedule_sha256"]
    assert len({r.indices for r in second.runs.values()}) == 100
    assert len({r.indices for r in first.runs.values()}) == 1
    # Abort at the boundary, before any production-configured fit.
    with patch.object(study, "run_experiment", side_effect=KeyboardInterrupt):
        for config in (pilot, primary):
            with pytest.raises(KeyboardInterrupt):
                run_study(
                    config,
                    cache,
                    output_root=tmp_path,
                    study_id="id",
                    mode="start",
                    source_commit="c" * 40,
                )
            assert (tmp_path / config.study_type / "id/manifest.json").is_file()
    with pytest.raises(CompatibilityError):
        run_study(
            pilot,
            cache,
            output_root=tmp_path,
            study_id="id",
            mode="resume",
            source_commit="d" * 40,
        )
    cache.metadata["provenance"]["num_workers"] = 1
    with pytest.raises(CompatibilityError):
        run_study(
            pilot,
            cache,
            output_root=tmp_path,
            study_id="id",
            mode="resume",
            source_commit="c" * 40,
        )


def _science(record: RunRecord) -> dict:
    data = asdict(record)
    for row in (data, *data["checkpoints"]):
        for name in list(row):
            if name.endswith("_seconds"):
                del row[name]
    return data


def _records(path: Path) -> dict[str, RunRecord]:
    manifest = json.loads((path / "manifest.json").read_bytes())
    return read_records(path / "runs", manifest["manifest_sha256"])


def test_interrupted_equivalence(
    tmp_path: Path,
    study_config: StudyConfig,
    study_cache: FeatureCache,
    capsys: pytest.CaptureFixture,
) -> None:
    config = replace(study_config, annotation_budget=100, initial_samples_per_class=20)
    options = dict(config=config, cache=study_cache, output_root=tmp_path)
    with patch.object(
        experiment, "fit_classifier", wraps=experiment.fit_classifier
    ) as fit:
        run_study(**options, study_id="continuous", mode="start")
        assert fit.call_count == 105
    reference = _records(tmp_path / "synthetic/continuous")
    assert len(reference) == 5
    assert len({r.initial_indices for r in reference.values()}) == 1
    assert sum(len(r.checkpoints) for r in reference.values()) == 105
    assert sum(len(r.acquired_indices) for r in reference.values()) == 500
    assert sum(r.checkpoints[-1].round_number for r in reference.values()) == 100

    path = tmp_path / "synthetic/recovery"
    options["study_id"] = "recovery"

    def interrupt(settings: RunConfig, cache: FeatureCache) -> RunRecord:
        assert (path / "manifest.json").is_file()
        if settings.strategy == "margin":
            raise KeyboardInterrupt
        return experiment.run_experiment(settings, cache)

    with (
        patch.object(study, "run_experiment", interrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        run_study(**options, mode="start")
    protected = {p: p.read_bytes() for p in (path / "runs").iterdir()}
    assert len(protected) == 2
    protected[path / "manifest.json"] = (path / "manifest.json").read_bytes()
    assert not list((path / "summaries").iterdir())
    (path / "progress.json").unlink()
    partial = run_study(**options, mode="validate")
    assert (partial.expected, partial.previous, partial.pending) == (5, 2, 3)
    (path / "progress.json").write_text('{"pending":0}')
    stale = path / "runs/.study-old_123.tmp"
    stale.write_text("{")
    with patch.object(
        study, "run_experiment", wraps=experiment.run_experiment
    ) as execute:
        result = run_study(**options, mode="resume")
        assert (result.previous, result.new, result.pending) == (2, 3, 0)
        assert [c.args[0].strategy for c in execute.call_args_list] == list(
            STRATEGIES[2:]
        )
        assert not stale.exists()
        assert {p: p.read_bytes() for p in protected} == protected
        (path / "progress.json").write_text("{")
        second = run_study(**options, mode="resume")
        assert (second.previous, second.new, second.pending) == (5, 0, 0)
        assert execute.call_count == 3
    assert {k: _science(r) for k, r in _records(path).items()} == {
        k: _science(r) for k, r in reference.items()
    }
    output = capsys.readouterr().out
    assert "previous=2 new=0 pending=3" in output
    assert not any(word in output for word in ("accuracy", "discovery", "naulc"))


def test_failure_diagnostics_and_resume(
    tmp_path: Path, study_config: StudyConfig, study_cache: FeatureCache
) -> None:
    options = dict(
        config=study_config, cache=study_cache, output_root=tmp_path, study_id="x"
    )
    path = tmp_path / "synthetic/x"
    with patch.object(
        study, "run_experiment", side_effect=RuntimeError("private text")
    ) as run:
        with pytest.raises(RuntimeError, match="private text"):
            run_study(**options, mode="start")
        assert run.call_count == 1
    assert not _records(path)
    (diagnostic,) = (path / "failures").iterdir()
    data = json.loads(diagnostic.read_bytes())
    assert data["phase"] == "execution" and data["exception"] == "RuntimeError"
    assert data["utc"].endswith("+00:00") and len(data["run_id"]) == 64
    assert data["frames"] and "private text" not in diagnostic.read_text()
    assert json.loads((path / "progress.json").read_bytes())["technical_failures"] == 1
    with pytest.raises(FileExistsError):
        run_study(**options, mode="start")
    assert run_study(**options, mode="resume").new == 5
    assert diagnostic.exists()


@pytest.fixture
def complete(
    tmp_path: Path, study_config: StudyConfig, study_cache: FeatureCache
) -> tuple:
    study_config = replace(study_config, strategies=("random", "margin"))
    options = dict(
        config=study_config, cache=study_cache, output_root=tmp_path, study_id="x"
    )
    run_study(**options, mode="start")
    path = tmp_path / "synthetic/x"
    return path, options


@pytest.mark.parametrize(
    "damage", ["json", "duplicate", "unexpected", "timing", "foreign"]
)
def test_corrupt_record_stops_before_execution(complete: tuple, damage: str) -> None:
    path, options = complete
    file = next((path / "runs").iterdir())
    if damage == "json":
        file.write_text("{")
    elif damage == "timing":
        data = json.loads(file.read_bytes())
        data["wall_seconds"] += 1
        file.write_text(json.dumps(data))
    elif damage == "foreign":
        run_study(**dict(options, study_id="other"), mode="start")
        other = path.parent / "other/runs"
        foreign = next(other.glob(file.name[:64] + ".*"))
        file.unlink()
        file = file.with_name(foreign.name)
        file.write_bytes(foreign.read_bytes())
    else:
        copy = file.with_name(
            file.name[:65] + "0" * 64 + ".json"
            if damage == "duplicate"
            else "extra.json"
        )
        copy.write_bytes(file.read_bytes())
    before = file.read_bytes()
    with patch.object(study, "run_experiment", Mock(side_effect=AssertionError)):
        with pytest.raises(IntegrityError):
            run_study(**options, mode="resume")
    assert file.read_bytes() == before
    assert not list((path / "summaries").glob("*.csv"))
    assert not (path / "summaries/complete.json").exists()


@pytest.mark.parametrize(
    "damage",
    ["seed", "strategy", "split", "initial", "labels", "metric", "environment"],
)
def test_valid_but_wrong_evidence(complete: tuple, damage: str) -> None:
    path, options = complete
    record = next(r for r in _records(path).values() if r.config.strategy == "random")
    folder = path / "runs"
    next(folder.glob(record.identity.run_id + ".*")).unlink()
    if damage in ("seed", "strategy"):
        value = "entropy" if damage == "strategy" else 82
        record = replace(record, config=replace(record.config, **{damage: value}))
    elif damage == "initial":
        a, b, *tail = record.initial_labels
        record = replace(record, initial_labels=(b, a, *tail))
    elif damage == "split":
        occupied = set(record.initial_indices + record.acquired_indices)
        other = next(
            i
            for i in range(300)
            if i not in occupied and i % 10 == record.initial_labels[0]
        )
        indices = tuple(sorted((other, *record.initial_indices[1:])))
        record = replace(
            record,
            initial_indices=indices,
            initial_labels=tuple(i % 10 for i in indices),
        )
    elif damage == "labels":
        labels = tuple(i if i == 3 else (0 if i else 1) for i in record.acquired_labels)
        point = replace(record.checkpoints[1], batch_labels=labels)
        record = replace(
            record, acquired_labels=labels, checkpoints=(record.checkpoints[0], point)
        )
    elif damage == "metric":
        first, last = record.checkpoints
        record = replace(record, checkpoints=(replace(first, macro_f1=0.87654), last))
    else:
        record = replace(record, environment=dict(record.environment, numpy="other"))
    identity = run_identity(
        record.config, record.initial_indices, record.initial_labels
    )
    record = replace(record, identity=identity)
    assert RunRecord.from_json(record.to_json()) == record
    manifest = json.loads((path / "manifest.json").read_bytes())
    write_record(folder, manifest["manifest_sha256"], record)
    with pytest.raises(IntegrityError):
        run_study(**options, mode="validate")


@pytest.mark.parametrize(
    "field",
    [
        "schema_version",
        "schedule_sha256",
        "source_commit",
        "environment",
        "created_utc",
    ],
)
def test_damaged_manifest(complete: tuple, field: str) -> None:
    path, options = complete
    file = path / "manifest.json"
    values = json.loads(file.read_bytes())
    values[field] = "altered"
    file.write_text(json.dumps(values))
    before = file.read_bytes()
    with pytest.raises(IntegrityError, match="manifest"):
        run_study(**options, mode="resume")
    assert file.read_bytes() == before
    assert not (path / "summaries/complete.json").exists()


def test_changed_inputs(complete: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    path, options = complete
    config = options["config"]
    for change in ({"annotation_budget": 10}, {"seeds": (42,)}):
        with pytest.raises(CompatibilityError):
            run_study(**dict(options, config=replace(config, **change)), mode="resume")
    environment = study_plan._environment()
    monkeypatch.setattr(
        study_plan, "_environment", lambda: dict(environment, blas="other")
    )
    with pytest.raises(CompatibilityError):
        run_study(**options, mode="resume")


def test_missing_run_directory_withdraws_tables(complete: tuple) -> None:
    path, options = complete
    (path / "runs").rename(path / "detached")
    with pytest.raises(IntegrityError, match="folder"):
        run_study(**options, mode="validate")
    assert not list((path / "summaries").glob("*.csv"))
    assert not (path / "summaries/complete.json").exists()


def test_source_checks_in_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    head = "1" * 40
    monkeypatch.setattr(study_plan, "_git_commit", lambda: head)
    with patch.object(study_plan.subprocess, "check_output", return_value=b""):
        assert study_plan._source(None) == (head, "local Git HEAD")
        with pytest.raises(ValueError, match="HEAD"):
            study_plan._source("2" * 40)
    with patch.object(study_plan.subprocess, "check_output", return_value=b" M src"):
        with pytest.raises(ValueError, match="source"):
            study_plan._source(head)


def test_interrupted_publication_recovers_visible_record(
    tmp_path: Path, study_config: StudyConfig, study_cache: FeatureCache
) -> None:
    options = dict(
        config=study_config, cache=study_cache, output_root=tmp_path, study_id="recover"
    )
    path = tmp_path / "synthetic/recover"

    def stop_after_publish(folder: Path, digest: str, record: RunRecord) -> None:
        write_record(folder, digest, record)
        if record.config.strategy == "least_confidence":
            raise OSError("failure after publication")

    with patch.object(study, "write_record", stop_after_publish):
        with pytest.raises(OSError):
            run_study(**options, mode="start")
    assert len(_records(path)) == 2
    (diagnostic,) = (path / "failures").iterdir()
    assert json.loads(diagnostic.read_bytes())["phase"] == "publication"
    assert json.loads((path / "progress.json").read_bytes())["new"] == 1
    resumed = run_study(**options, mode="resume")
    assert (resumed.previous, resumed.new, resumed.technical_failures) == (2, 3, 1)


def test_wrong_run_provenance_despite_consistent_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One synthetic broadcast fixture with production dimensions. Keep all
    # records in memory and change only provenance, recomputing each identity.
    cache = _fake_production_cache()
    monkeypatch.setattr(study_plan, "_source", lambda _: ("1" * 40, "fixture"))
    plan = build_plan(load_study_config(CONFIGS / "pilot.yaml"), "fixture", cache, None)
    key, expected = next(iter(plan.runs.items()))
    original = experiment.run_experiment(expected.config, cache)
    plan.check(key, original, cache, {})
    changed = dict(
        cache.metadata, provenance=dict(cache.metadata["provenance"], num_workers=1)
    )
    alternate = build_plan(
        load_study_config(CONFIGS / "pilot.yaml"),
        "fixture",
        replace(cache, metadata=changed),
        None,
    )
    for settings, metadata in (
        (replace(expected.config, source_commit="2" * 40), cache.metadata),
        (next(iter(alternate.runs.values())).config, changed),
    ):
        identity = run_identity(
            settings, original.initial_indices, original.initial_labels
        )
        other = replace(
            original, config=settings, feature_metadata=metadata, identity=identity
        )
        restored = RunRecord.from_json(other.to_json())
        with pytest.raises(IntegrityError, match="Unexpected run"):
            plan.check(identity.run_id, restored, cache, {})


def _snapshot(path: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}


def test_incompatible_resume_preserves_files(complete: tuple) -> None:
    path, options = complete
    before = _snapshot(path)
    options["config"] = replace(options["config"], seeds=(42,))
    with pytest.raises(CompatibilityError):
        run_study(**options, mode="resume")
    assert _snapshot(path) == before


def test_validate_detects_truncated_table(complete: tuple) -> None:
    path, options = complete
    (path / "summaries/runs.csv").write_bytes(b"truncated")
    with pytest.raises(SummaryError):
        run_study(**options, mode="validate")


@pytest.mark.parametrize("change", ["configuration", "environment", "schedule"])
def test_input_rejection_keeps_evidence(complete: tuple, change: str) -> None:
    path, options = complete
    before = _snapshot(path)
    plan = build_plan(options["config"], "x", options["cache"], None)
    if change == "configuration":
        options["config"] = replace(options["config"], annotation_budget=10)
        plan = build_plan(options["config"], "x", options["cache"], None)
    elif change == "environment":
        plan.manifest["environment"]["numpy"] = "different"
    else:
        plan.manifest["schedule_sha256"] = "0" * 64
    with (
        patch.object(study, "build_plan", return_value=plan),
        patch.object(study, "run_experiment", side_effect=AssertionError),
        pytest.raises(CompatibilityError),
    ):
        run_study(**options, mode="resume")
    assert _snapshot(path) == before
    assert not list((path / "summaries").glob("invalid-*"))


def test_production_provenance_rejection_preserves_complete_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Entirely in-memory broadcast unit vectors with synthetic cyclic labels.
    cache = _fake_production_cache()
    monkeypatch.setattr(study_plan, "_source", lambda sha: (sha, "fixture"))
    options = dict(
        config=load_study_config(CONFIGS / "pilot.yaml"),
        cache=cache, output_root=tmp_path, study_id="fixture",
    )
    run_study(**options, mode="start", source_commit="1" * 40)
    path = tmp_path / "pilot/fixture"
    before = _snapshot(path)
    with patch.object(study, "run_experiment", side_effect=AssertionError):
        for commit, workers in (("2" * 40, 0), ("1" * 40, 1)):
            cache.metadata["provenance"]["num_workers"] = workers
            with pytest.raises(CompatibilityError):
                run_study(**options, mode="resume", source_commit=commit)
            assert _snapshot(path) == before
            assert not list((path / "summaries").glob("invalid-*"))


@pytest.mark.parametrize("target", ["manifest.json", "runs", "runs.csv"])
def test_transient_read_failure(complete: tuple, target: str) -> None:
    path, options = complete
    before = _snapshot(path)
    read = Path.read_bytes

    def fail(file: Path) -> bytes:
        if file.name == target or file.parent.name == target:
            raise PermissionError("temporary")
        return read(file)

    with patch.object(Path, "read_bytes", fail), pytest.raises(PermissionError):
        run_study(**options, mode="validate")
    assert _snapshot(path) == before
    assert not list((path / "summaries").glob("invalid-*"))


@pytest.mark.parametrize(
    "damage", ["duplicate", "noncanonical", "unsupported", "missing", "utc", "digest"]
)
def test_independent_manifest_validation(complete: tuple, damage: str) -> None:
    path, options = complete
    file = path / "manifest.json"
    values = json.loads(file.read_bytes())
    del values["manifest_sha256"]
    if damage == "unsupported":
        values["schema_version"] = 2
    elif damage == "missing":
        del values["execution"]
    elif damage == "utc":
        values["created_utc"] = "2026-01-01T00:00:00+01:00"
    values["manifest_sha256"] = study_plan._digest(values)
    if damage == "digest":
        values["manifest_sha256"] = "0" * 64
    raw = json.dumps(values, sort_keys=True) + "\n"
    if damage == "duplicate":
        raw = '{"schema_version": 1, ' + raw[1:]
    elif damage == "noncanonical":
        raw += " "
    file.write_text(raw)
    with pytest.raises(IntegrityError, match="manifest"):
        run_study(**options, mode="validate")
    assert file.read_text() == raw
    assert not (path / "summaries/complete.json").exists()
