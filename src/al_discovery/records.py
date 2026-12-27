"""Schema 1 for completed single runs, with replayable consistency checks."""

import json
import math
from dataclasses import asdict, dataclass, fields
from numbers import Real
from typing import Any

import numpy as np

from .classifier import ClassifierConfig
from .discovery import DiscoveryOutcome, discovery_outcome
from .metrics import normalized_aulc
from .run_config import RunConfig, _digest
from .sampling import _PURPOSE_IDS, _STRATEGY_IDS, _integer

SCHEMA_VERSION = 1
Ids = tuple[int, ...]


@dataclass(frozen=True)
class RunIdentity:
    """The base seed initializes PCG64 directly. Only acquisition uses a key."""

    run_id: str
    split_id: str
    algorithm: str
    purpose: str
    spawn_key: Ids


def run_identity(config: RunConfig, indices: Ids, labels: Ids) -> RunIdentity:
    """Identify a split independently of strategy and a run by effective inputs."""
    split_id = _digest([config.train_size, indices, labels])
    key = (
        config.missing_class,
        _STRATEGY_IDS[config.strategy],
        _PURPOSE_IDS[config.purpose],
    )
    return RunIdentity(
        _digest([asdict(config), split_id]), split_id, "PCG64", config.purpose, key
    )


@dataclass(frozen=True)
class Checkpoint:
    """One held-out evaluation after zero or more complete batches."""

    round_number: int
    annotations: int
    labeled_size: int
    pool_size: int
    observed_count: int
    observed_classes: Ids
    batch_indices: Ids
    batch_labels: Ids
    acquired_missing_count: int
    accuracy: float
    missing_recall: float
    macro_f1: float
    iterations: int
    fit_seconds: float
    pool_prediction_seconds: float
    acquisition_seconds: float
    annotation_seconds: float
    evaluation_seconds: float


@dataclass(frozen=True)
class RunRecord:
    """Ordered training row IDs and aligned original labels, excluding test rows."""

    schema_version: int
    identity: RunIdentity
    config: RunConfig
    feature_metadata: dict[str, Any]
    environment: dict[str, str]
    initial_indices: Ids
    initial_labels: Ids
    acquired_indices: Ids
    acquired_labels: Ids
    checkpoints: tuple[Checkpoint, ...]
    discovery: DiscoveryOutcome
    naulc: float
    initialization_seconds: float
    wall_seconds: float

    def to_json(self) -> str:
        """Serialize a validated completed run as strict JSON."""
        validate_record(self)
        return json.dumps(asdict(self), default=_portable, allow_nan=False)

    @classmethod
    def from_json(cls, payload: str) -> "RunRecord":
        """Reconstruct all typed fields and reject incomplete or corrupt runs."""
        try:
            data = json.loads(payload, object_pairs_hook=_unique_keys)
            settings = data["config"]
            # Even fields with construction defaults are mandatory on disk.
            for kind, values in (
                (RunConfig, settings),
                (ClassifierConfig, settings["classifier"]),
            ):
                if values.keys() != {field.name for field in fields(kind)}:
                    raise ValueError(f"Incorrect {kind.__name__} fields")
            settings["classifier"] = ClassifierConfig(**settings["classifier"])
            data["config"] = RunConfig(**settings)
            _restore_arrays(data["identity"], "spawn_key")
            data["identity"] = RunIdentity(**data["identity"])
            data["discovery"] = DiscoveryOutcome(**data["discovery"])
            _restore_arrays(
                data,
                "initial_indices",
                "initial_labels",
                "acquired_indices",
                "acquired_labels",
                "checkpoints",
            )
            for point in data["checkpoints"]:
                _restore_arrays(
                    point, "observed_classes", "batch_indices", "batch_labels"
                )
            data["checkpoints"] = tuple(Checkpoint(**p) for p in data["checkpoints"])
            result = cls(**data)
            validate_record(result)
            return result
        except (KeyError, AttributeError, TypeError, OverflowError) as exc:
            raise ValueError("Malformed run record") from exc


def _portable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value {type(value)}")


def _unique_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(items)
    if len(values) != len(items):
        raise ValueError("Duplicate JSON keys")
    return values


def _restore_arrays(data: dict, *names: str) -> None:
    for name in names:
        if not isinstance(data[name], list):
            raise TypeError(f"Expected array for {name}")
        data[name] = tuple(data[name])


def _ids(values: Ids, limit: int) -> Ids:
    if not isinstance(values, (tuple, np.ndarray)) or np.ma.isMaskedArray(values):
        raise ValueError("Expected ordered IDs")
    if isinstance(values, np.ndarray) and (
        values.ndim != 1 or values.dtype.kind not in "iu"
    ):
        raise ValueError("Expected integer ID vector")
    result = tuple(_integer(i, "ID") for i in values)
    if any(i >= limit for i in result):
        raise ValueError("Out-of-range ID")
    return result


def _number(value: float, *, metric: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < 0
        or (metric and value > 1)
    ):
        raise ValueError("Invalid metric or time")


def _check_point(
    point: Checkpoint,
    step: int,
    config: RunConfig,
    indices: Ids,
    labels: Ids,
    observed: set[int],
) -> float:
    q = config.batch_size
    end = step * q
    batch = slice(max(0, end - q), end)
    observed.update(labels[batch])
    if not isinstance(point, Checkpoint) or (
        _ids(point.batch_indices, config.train_size) != indices[batch]
        or _ids(point.batch_labels, 10) != labels[batch]
        or _ids(point.observed_classes, 10) != tuple(sorted(observed))
    ):
        raise ValueError("Incorrect batch or observed classes")
    labeled = 9 * config.initial_samples_per_class + end
    for name, expected in (
        ("round_number", step),
        ("annotations", end),
        ("labeled_size", labeled),
        ("pool_size", config.train_size - labeled),
        ("observed_count", len(observed)),
        ("acquired_missing_count", labels[:end].count(config.missing_class)),
    ):
        if _integer(getattr(point, name), name) != expected:
            raise ValueError(f"Inconsistent {name} at checkpoint {step}")
    if _integer(point.iterations, "iterations") > config.classifier.max_iter:
        raise ValueError("Invalid iteration count")
    for value in (point.accuracy, point.missing_recall, point.macro_f1):
        _number(value, metric=True)
    if config.missing_class not in observed and point.missing_recall != 0:
        raise ValueError("Nonzero recall before discovery")

    times = (
        point.pool_prediction_seconds,
        point.acquisition_seconds,
        point.annotation_seconds,
        point.fit_seconds,
        point.evaluation_seconds,
    )
    for value in times:
        _number(value)
    if step == 0 and any(times[:3]):
        raise ValueError("Acquisition timing at initialization")
    if config.strategy in ("random", "k_center") and point.pool_prediction_seconds:
        raise ValueError("Unexpected pool prediction time")
    return math.fsum(times)


def validate_record(record: RunRecord) -> None:
    """Check all redundant histories, counts, summaries, identities and timings."""
    if not isinstance(record, RunRecord) or (
        _integer(record.schema_version, "schema_version") != SCHEMA_VERSION
    ):
        raise ValueError("Unsupported run schema")
    config = record.config
    if type(config) is not RunConfig:
        raise ValueError("Invalid configuration")
    config.check_manifest(record.feature_metadata)
    env = record.environment
    if (
        not isinstance(env, dict)
        or env.keys()
        != {
            "python",
            "numpy",
            "scipy",
            "sklearn",
            "threadpoolctl",
            "platform",
            "machine",
            "blas",
        }
        or not all(isinstance(v, str) and v.strip() for v in env.values())
    ):
        raise ValueError("Incomplete environment")

    initial = _ids(record.initial_indices, config.train_size)
    revealed = _ids(record.initial_labels, 10)
    indices = _ids(record.acquired_indices, config.train_size)
    labels = _ids(record.acquired_labels, 10)
    represented = set(range(10)) - {config.missing_class}
    if (
        initial != tuple(sorted(initial))
        or len(initial) != len(revealed)
        or set(revealed) != represented
        or any(
            revealed.count(i) != config.initial_samples_per_class for i in represented
        )
    ):
        raise ValueError("Invalid balanced initialization")
    identity = run_identity(config, initial, revealed)
    if (
        not isinstance(record.identity, RunIdentity)
        or _ids(record.identity.spawn_key, 10) != identity.spawn_key
        or record.identity.algorithm != identity.algorithm
        or record.identity.purpose != identity.purpose
        or record.identity.split_id != identity.split_id
        or record.identity.run_id != identity.run_id
    ):
        raise ValueError("Incorrect run identity or stream")
    total = config.annotation_budget
    if (
        len(indices) != total
        or len(labels) != total
        or len(set(initial + indices)) != len(initial) + total
    ):
        raise ValueError("Incomplete or overlapping acquisitions")
    points = record.checkpoints
    if not isinstance(points, tuple) or len(points) != 1 + total // config.batch_size:
        raise ValueError("Incorrect checkpoint count")
    _number(record.initialization_seconds)
    _number(record.wall_seconds)
    measured = record.initialization_seconds
    for step, point in enumerate(points):
        measured += _check_point(point, step, config, indices, labels, represented)
    if measured > record.wall_seconds + 1e-9:
        raise ValueError("Component times exceed wall time")

    expected = discovery_outcome(
        np.asarray(labels),
        config.missing_class,
        batch_size=config.batch_size,
        annotation_budget=total,
    )
    # Python equality alone would accept true as position 1.
    if not isinstance(record.discovery, DiscoveryOutcome) or json.dumps(
        asdict(record.discovery), default=_portable, allow_nan=False
    ) != json.dumps(asdict(expected)):
        raise ValueError("Discovery disagrees with acquired labels")
    _number(record.naulc, metric=True)
    area = normalized_aulc(
        [p.annotations for p in points], [p.accuracy for p in points], total
    )
    if not math.isclose(record.naulc, area, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Inconsistent normalized area")
