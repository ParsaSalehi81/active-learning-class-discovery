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
from al_discovery.summary import export_summaries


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
    assert {p: p.read_bytes() for p in folder.iterdir()} == before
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
