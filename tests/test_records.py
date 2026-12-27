"""Portable records and tampering checks independent of the experiment loop."""

import json
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from al_discovery.classifier import ClassifierConfig
from al_discovery.discovery import discovery_outcome
from al_discovery.records import Checkpoint, RunRecord, run_identity, validate_record
from al_discovery.run_config import RunConfig


@pytest.fixture
def record() -> RunRecord:
    config = RunConfig(
        "random",
        3,
        81,
        ClassifierConfig(),
        synthetic=True,
        train_size=20,
        test_size=10,
        initial_samples_per_class=1,
        batch_size=2,
        annotation_budget=4,
    )
    initial = (0, 1, 2, 4, 5, 6, 7, 8, 9)
    indices = (15, 11, 3, 12)
    labels = (5, 1, 3, 2)
    first = Checkpoint(
        round_number=0,
        annotations=0,
        labeled_size=9,
        pool_size=11,
        observed_count=9,
        observed_classes=initial,
        batch_indices=(),
        batch_labels=(),
        acquired_missing_count=0,
        accuracy=0.6,
        missing_recall=0.0,
        macro_f1=0.5,
        iterations=3,
        fit_seconds=0.1,
        pool_prediction_seconds=0.0,
        acquisition_seconds=0.0,
        annotation_seconds=0.0,
        evaluation_seconds=0.1,
    )
    second = replace(
        first,
        round_number=1,
        annotations=2,
        labeled_size=11,
        pool_size=9,
        batch_indices=indices[:2],
        batch_labels=labels[:2],
        accuracy=0.5,
        macro_f1=0.4,
        iterations=4,
        acquisition_seconds=0.1,
        annotation_seconds=0.1,
    )
    last = replace(
        second,
        round_number=2,
        annotations=4,
        labeled_size=13,
        pool_size=7,
        observed_count=10,
        observed_classes=tuple(range(10)),
        batch_indices=indices[2:],
        batch_labels=labels[2:],
        acquired_missing_count=1,
        accuracy=0.8,
        missing_recall=1.0,
        macro_f1=0.7,
        iterations=5,
    )
    return RunRecord(
        schema_version=1,
        identity=run_identity(config, initial, initial),
        config=config,
        feature_metadata={},
        environment=dict.fromkeys(
            (
                "python",
                "numpy",
                "scipy",
                "sklearn",
                "threadpoolctl",
                "platform",
                "machine",
                "blas",
            ),
            "fixture",
        ),
        initial_indices=initial,
        initial_labels=initial,
        acquired_indices=indices,
        acquired_labels=labels,
        checkpoints=(first, second, last),
        discovery=discovery_outcome(
            np.array(labels), 3, batch_size=2, annotation_budget=4
        ),
        naulc=0.6,
        initialization_seconds=0.1,
        wall_seconds=2.0,
    )


def test_order_and_original_ids(record: RunRecord) -> None:
    validate_record(record)
    restored = RunRecord.from_json(record.to_json())
    assert restored == record
    assert restored.acquired_indices == (15, 11, 3, 12)
    assert restored.checkpoints[0].observed_classes == (0, 1, 2, 4, 5, 6, 7, 8, 9)
    assert restored.discovery.discovery_cost == 4
    assert not restored.discovery.right_censored


def test_numpy_conversion(record: RunRecord) -> None:
    values = replace(
        record,
        acquired_indices=np.array(record.acquired_indices, dtype=np.int32),
        naulc=np.float64(0.6),
        initialization_seconds=np.float32(0.125),
        schema_version=np.int32(1),
    )
    decoded = json.loads(values.to_json())
    assert decoded["acquired_indices"] == [15, 11, 3, 12]
    assert decoded["initialization_seconds"] == 0.125
    assert RunRecord.from_json(values.to_json()) == replace(
        record, initialization_seconds=0.125
    )


def test_censored(record: RunRecord) -> None:
    labels = (5, 1, 1, 2)
    last = replace(
        record.checkpoints[-1],
        batch_labels=labels[2:],
        observed_count=9,
        observed_classes=record.initial_labels,
        acquired_missing_count=0,
        missing_recall=0.0,
    )
    miss = replace(
        record,
        acquired_labels=labels,
        checkpoints=(*record.checkpoints[:2], last),
        discovery=discovery_outcome(
            np.array(labels), 3, batch_size=2, annotation_budget=4
        ),
    )
    result = RunRecord.from_json(miss.to_json())
    assert result.discovery.right_censored
    assert result.discovery.capped_discovery_cost == 4
    assert result.discovery.discovery_cost is None


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("schema_version", True),
        ("schema_version", 2),
        ("environment.numpy", ""),
        ("identity.algorithm", "MT19937"),
        ("identity.spawn_key", [3, True, 1]),
        ("identity.split_id", "bogus"),
        ("identity.run_id", "wrong"),
        ("config.seed", 82),
        ("config.annotation_budget", 6),
        ("config.classifier.max_iter", 501),
        ("config.synthetic", False),
        ("initial_indices.1", 0),
        ("initial_labels.1", 0),
        ("initial_labels.1", 3),
        ("acquired_indices.1", 15),
        ("acquired_indices.1", 9),
        ("acquired_indices.1", 20),
        ("acquired_indices.0", -1),
        ("acquired_labels.0", 10),
        ("acquired_labels.1", True),
        ("acquired_indices", [15, 11]),
        ("acquired_labels", [5, 1]),
        ("checkpoints", []),
        ("checkpoints.0.batch_labels", [1]),
        ("checkpoints.0.round_number", False),
        ("checkpoints.1.round_number", 2),
        ("checkpoints.1.batch_indices", [11, 15]),
        ("checkpoints.1.batch_labels", [1, 5]),
        ("checkpoints.1.observed_count", 10),
        ("checkpoints.1.annotations", 1),
        ("checkpoints.1.labeled_size", 12),
        ("checkpoints.1.pool_size", 10),
        ("checkpoints.1.missing_recall", 0.1),
        ("checkpoints.2.observed_classes", list(range(9))),
        ("checkpoints.2.acquired_missing_count", 0),
        ("checkpoints.0.iterations", -1),
        ("checkpoints.2.accuracy", 0.7),
        ("checkpoints.2.macro_f1", np.inf),
        ("checkpoints.2.missing_recall", 1.01),
        ("checkpoints.1.accuracy", np.nan),
        ("checkpoints.1.fit_seconds", -1),
        ("checkpoints.2.evaluation_seconds", np.nan),
        ("checkpoints.0.acquisition_seconds", 0.1),
        ("checkpoints.1.pool_prediction_seconds", 0.1),
        ("initialization_seconds", -1),
        ("wall_seconds", 0.5),
        ("wall_seconds", np.inf),
        ("naulc", 0.60001),
        ("naulc", False),
        ("discovery.discovery_cost", 2),
        ("discovery.discovery_position", 4),
        ("discovery.discovery_round", 1),
        ("discovery.capped_discovery_cost", None),
        ("discovery.completed", False),
        ("discovery.discovered", 1),
        ("discovery.right_censored", True),
    ],
)
def test_corrupt_json(record: RunRecord, path: str, value: Any) -> None:
    data = json.loads(record.to_json())
    parts = path.split(".")
    target = data
    for key in parts[:-1]:
        target = target[int(key) if isinstance(target, list) else key]
    target[int(parts[-1]) if isinstance(target, list) else parts[-1]] = value
    with pytest.raises(ValueError):
        RunRecord.from_json(json.dumps(data))


@pytest.mark.parametrize(
    "key", ["initial_indices", "config", "checkpoints", "discovery"]
)
def test_missing_fields(record: RunRecord, key: str) -> None:
    data = json.loads(record.to_json())
    del data[key]
    with pytest.raises(ValueError):
        RunRecord.from_json(json.dumps(data))


def test_strict_schema(record: RunRecord) -> None:
    data = json.loads(record.to_json())
    del data["config"]["classifier"]["C"]
    for payload in (
        json.dumps(data),
        "[]",
        "null",
        "{",
        '{"config": {}, "config": {}}',
        record.to_json().replace('"naulc"', '"unexpected": 1, "naulc"'),
    ):
        with pytest.raises(ValueError):
            RunRecord.from_json(payload)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_serialization(record: RunRecord, value: float) -> None:
    with pytest.raises(ValueError):
        replace(record, wall_seconds=value).to_json()
