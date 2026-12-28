"""Reproducible CSVs, complete-only publication and boundary discoveries."""

import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from al_discovery import experiment
from al_discovery.cache import FeatureCache
from al_discovery.records import RunRecord
from al_discovery.sampling import initial_partition
from al_discovery.storage import IntegrityError
from al_discovery.study import run_study
from al_discovery.study_config import StudyConfig
from al_discovery.summary import SummaryError, export_summaries


def _table(file: Path) -> list[dict]:
    with file.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_boundary_discovery_and_censoring(
    tmp_path: Path, study_config: StudyConfig, study_cache: FeatureCache
) -> None:
    config = replace(
        study_config, seeds=(81, 42), strategies=("random",), annotation_budget=100
    )
    labels = study_cache.partitions["train"].labels
    # Script synthetic oracle histories independently of all acquisition scores.
    batches = []
    for seed in config.seeds:
        pool = initial_partition(
            labels, 3, seed, initial_samples_per_class=1
        ).unlabeled_indices
        queries = pool[labels[pool] != 3][:100].copy()
        if seed == 81:
            queries[-1] = 3
        batches.extend(queries.reshape(20, 5))
    options = dict(
        config=config, cache=study_cache, output_root=tmp_path, study_id="cost"
    )
    with patch.object(experiment, "select_random", side_effect=batches):
        run_study(**options, mode="start")
    folder = tmp_path / "synthetic/cost/summaries"
    hit, miss = _table(folder / "runs.csv")
    names = (
        "seed",
        "discovered",
        "right_censored",
        "discovery_position",
        "discovery_round",
        "discovery_cost",
        "capped_discovery_cost",
    )
    assert tuple(hit[k] for k in names) == (
        "81",
        "True",
        "False",
        "100",
        "20",
        "100",
        "100",
    )
    assert tuple(miss[k] for k in names) == ("42", "False", "True", "", "", "", "100")
    points = _table(folder / "checkpoints.csv")
    assert len(points) == 42
    assert points[20]["observed_count"] == "10"
    assert points[41]["observed_count"] == "9"
    assert points[20]["acquired_missing_count"] == "1"
    assert points[41]["acquired_missing_count"] == "0"
    with patch("al_discovery.study.run_experiment", side_effect=AssertionError):
        assert run_study(**options, mode="resume").previous == 2


def test_csv_order_precision_uniqueness_and_regeneration(
    tmp_path: Path, study_config: StudyConfig, study_cache: FeatureCache
) -> None:
    config = replace(study_config, annotation_budget=100)
    options = dict(
        config=config, cache=study_cache, output_root=tmp_path, study_id="csv"
    )
    run_study(**options, mode="start")
    path = tmp_path / "synthetic/csv"
    folder = path / "summaries"
    runs, points = [_table(folder / f"{name}.csv") for name in ("runs", "checkpoints")]
    assert len(runs) == len({row["run_id"] for row in runs}) == 5
    assert [row["strategy"] for row in runs] == [
        "random",
        "least_confidence",
        "margin",
        "entropy",
        "k_center",
    ]
    assert len(points) == 105
    keys = [(row["run_id"], int(row["round_number"])) for row in points]
    assert len(set(keys)) == 105
    assert keys == [(r["run_id"], i) for r in runs for i in range(21)]
    records = {}
    for file in (path / "runs").iterdir():
        record = RunRecord.from_json(file.read_text())
        records[record.identity.run_id] = record
    for row in points:
        point = records[row["run_id"]].checkpoints[int(row["round_number"])]
        assert float(row["fit_seconds"]) == point.fit_seconds
        assert float(row["macro_f1"]) == point.macro_f1
    for row in runs:
        assert float(row["naulc"]) == records[row["run_id"]].naulc
    marker = json.loads((folder / "complete.json").read_bytes())
    for name in ("runs.csv", "checkpoints.csv"):
        assert (
            hashlib.sha256((folder / name).read_bytes()).hexdigest()
            == marker["sha256"][name]
        )
    before = {p: p.read_bytes() for p in folder.iterdir()}
    (folder / "runs.csv").write_text("stale")
    (folder / "checkpoints.csv").unlink()
    run_study(**options, mode="summarize")
    assert {p: p.read_bytes() for p in folder.iterdir() if p.is_file()} == before
    (saved,) = folder.glob("invalid-*")
    assert (saved / "runs.csv").read_text() == "stale"
    with pytest.raises(IntegrityError):
        export_summaries(folder, "csv", "synthetic", "id", (keys[0][0],) * 5, records)


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_no_stale_final_tables(
    tmp_path: Path, study_config: StudyConfig, study_cache: FeatureCache, damage: str
) -> None:
    options = dict(
        config=study_config, cache=study_cache, output_root=tmp_path, study_id="x"
    )
    run_study(**options, mode="start")
    path = tmp_path / "synthetic/x"
    file = next((path / "runs").iterdir())
    if damage == "missing":
        file.unlink()
    else:
        file.write_text("invalid")
    with pytest.raises(IntegrityError):
        run_study(**options, mode="summarize")
    assert not list((path / "summaries").glob("*.csv"))
    assert not (path / "summaries/complete.json").exists()


@pytest.mark.parametrize(
    "damage",
    [
        "absent", "complete.json", "runs.csv", "checkpoints.csv", "digest",
        "identity", "malformed", "extra", "duplicate", "filename", "symlink",
        "header", "duplicate row", "missing row", "extra run", "metric",
    ],
)
def test_summary_audit_and_repair(
    tmp_path: Path, study_config: StudyConfig, study_cache: FeatureCache, damage: str
) -> None:
    options = dict(
        config=replace(study_config, strategies=("random",)),
        cache=study_cache, output_root=tmp_path, study_id="audit",
    )
    run_study(**options, mode="start")
    path = tmp_path / "synthetic/audit"
    folder = path / "summaries"
    marker = folder / "complete.json"
    original = {p: p.read_bytes() for p in folder.iterdir()}
    authoritative = {p: p.read_bytes() for p in (path / "runs").iterdir()}
    data = json.loads(marker.read_bytes())
    if damage == "absent":
        for file in original:
            file.unlink()
    elif damage.endswith(".csv") or damage == "complete.json":
        (folder / damage).unlink()
    elif damage == "malformed":
        marker.write_text("{")
    elif damage == "duplicate":
        marker.write_text('{"sha256": {},' + marker.read_text()[1:])
    elif damage == "symlink":
        csv_file = folder / "runs.csv"
        outside = tmp_path / "external"
        csv_file.rename(outside)
        csv_file.symlink_to(outside)
    else:
        if damage == "digest":
            data["sha256"]["runs.csv"] = "0" * 64
        elif damage == "identity":
            data["manifest_sha256"] = "0" * 64
        elif damage == "extra":
            data["unknown"] = 1
        elif damage == "filename":
            data["sha256"]["other.csv"] = data["sha256"].pop("runs.csv")
        else:
            file = folder / ("runs.csv" if damage == "extra run" else "checkpoints.csv")
            rows = list(csv.reader(file.read_text().splitlines()))
            if damage == "header":
                rows[0][0] = "incorrect"
            elif damage == "missing row":
                rows.pop()
            elif damage == "duplicate row":
                rows[-1] = rows[1]
            elif damage == "extra run":
                rows.append(rows[1])
            else:
                rows[1][rows[0].index("accuracy")] = "0.123456"
            with file.open("w", newline="") as stream:
                csv.writer(stream, lineterminator="\n").writerows(rows)
            data["sha256"][file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        marker.write_text(json.dumps(data))
    with (
        patch.object(experiment, "fit_classifier", side_effect=AssertionError) as fit,
        patch("al_discovery.study.run_experiment", side_effect=AssertionError),
    ):
        with pytest.raises(SummaryError):
            run_study(**options, mode="validate")
        run_study(**options, mode="summarize")
        run_study(**options, mode="validate")
        fit.assert_not_called()
    for file, payload in {**original, **authoritative}.items():
        assert file.read_bytes() == payload
        assert not file.is_symlink()
