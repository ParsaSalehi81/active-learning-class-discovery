"""Bind a schedule to its provenance and verify evidence against trusted inputs."""

import hashlib
import math
import platform
import subprocess
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .cache import SOURCE_SHA, FeatureCache, _git_commit
from .experiment import _single_threaded_blas
from .records import Checkpoint, RunRecord, run_identity, validate_record
from .run_config import RunConfig, _digest, _manifest_id
from .sampling import initial_partition
from .storage import IntegrityError
from .study_config import StudyConfig


def _source(supplied: str | None) -> tuple[str, str]:
    if supplied is not None and not SOURCE_SHA.fullmatch(supplied):
        raise ValueError("Expected a full 40-character experiment commit")
    head = _git_commit()
    root = Path(__file__).resolve().parents[2]
    if head is None:
        if (root / ".git").exists() or supplied is None:
            raise ValueError("Cannot determine HEAD. Snapshots need --source-commit")
        return supplied.lower(), "caller-supplied snapshot"
    if supplied is not None and head != supplied.lower():
        raise ValueError("Experiment commit differs from HEAD")
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "scripts", "pyproject.toml"],
        cwd=root,
        timeout=10,
    )
    if dirty:
        raise ValueError("Experiment source differs from HEAD")
    return head, "local Git HEAD"


def _environment() -> dict[str, str]:
    with _single_threaded_blas() as blas:
        return {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": version("scipy"),
            "sklearn": version("scikit-learn"),
            "threadpoolctl": version("threadpoolctl"),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "blas": blas,
        }


@dataclass(frozen=True)
class ExpectedRun:
    """Trusted start in original training order, independent of stored data."""

    config: RunConfig
    indices: tuple[int, ...]
    labels: tuple[int, ...]


@dataclass(frozen=True)
class StudyPlan:
    """Schedule in insertion order, with immutable manifest inputs."""

    runs: dict[str, ExpectedRun]
    manifest: dict

    def check(
        self,
        key: str,
        record: RunRecord,
        cache: FeatureCache,
        paired: dict[str, Checkpoint],
    ) -> None:
        """Check a record against the schedule, original labels and paired fits."""
        validate_record(record)
        expected = self.runs.get(key)
        if (
            expected is None
            or record.identity.run_id != key
            or record.config != expected.config
            or record.environment != self.manifest["environment"]
            or record.initial_indices != expected.indices
            or record.initial_labels != expected.labels
        ):
            raise IntegrityError(f"Unexpected run, environment or split {key}")
        labels = cache.partitions["train"].labels
        if not np.array_equal(
            labels[list(record.acquired_indices)], record.acquired_labels
        ):
            raise IntegrityError(f"Acquired labels differ from training rows {key}")
        first = record.checkpoints[0]
        reference = paired.setdefault(record.identity.split_id, first)
        if any(
            not math.isclose(
                getattr(first, metric),
                getattr(reference, metric),
                rel_tol=0,
                abs_tol=1e-12,
            )
            for metric in ("accuracy", "macro_f1", "missing_recall")
        ):
            raise IntegrityError(f"Inconsistent paired initial metrics {key}")


def build_plan(
    config: StudyConfig, study_id: str, cache: FeatureCache, source_commit: str | None
) -> StudyPlan:
    """Resolve each stable run ID before executing any classifier fits."""
    synthetic = config.study_type == "synthetic"
    environment = _environment()
    if synthetic:
        if cache.metadata or source_commit is not None:
            raise ValueError("Synthetic studies must omit production provenance")
        commit, origin, feature_id = None, "synthetic", None
        fixture = {
            split: [
                hashlib.sha256(array.tobytes()).hexdigest()
                for array in (rows.features, rows.labels, rows.indices)
            ]
            for split, rows in cache.partitions.items()
        }
    else:
        if environment["sklearn"] != "1.6.1":
            raise ValueError("Expected scikit-learn 1.6.1")
        commit, origin = _source(source_commit)
        feature_id = _manifest_id(cache.metadata)
        fixture = None

    train = cache.partitions["train"]
    runs = {}
    starts = {}
    schedule = config.schedule()
    for missing, seed, strategy in schedule:
        settings = RunConfig(
            strategy=strategy,
            missing_class=missing,
            seed=seed,
            classifier=config.classifier,
            source_commit=commit,
            feature_manifest_sha256=feature_id,
            initial_samples_per_class=config.initial_samples_per_class,
            batch_size=config.batch_size,
            annotation_budget=config.annotation_budget,
            train_size=len(train.labels),
            test_size=len(cache.partitions["test"].labels),
            synthetic=synthetic,
        )
        pair = missing, seed
        if pair not in starts:
            split = initial_partition(
                train.labels,
                missing,
                seed,
                initial_samples_per_class=config.initial_samples_per_class,
            )
            starts[pair] = (
                tuple(split.labeled_indices.tolist()),
                tuple(split.revealed_labels.tolist()),
            )
        indices, labels = starts[pair]
        key = run_identity(settings, indices, labels).run_id
        if key in runs:
            raise ValueError("Duplicate run ID")
        runs[key] = ExpectedRun(settings, indices, labels)

    effective = asdict(config)
    return StudyPlan(
        runs,
        {
            "schema_version": 1,
            "study_id": study_id,
            "study_type": config.study_type,
            "source_commit": commit,
            "source_origin": origin,
            "feature_source_commit": cache.metadata.get("provenance", {}).get(
                "source_commit"
            ),
            "feature_manifest_sha256": feature_id,
            "feature_metadata": cache.metadata,
            "synthetic_array_sha256": fixture,
            "configuration": effective,
            "configuration_sha256": _digest(effective),
            "expected_runs": len(schedule),
            "schedule_sha256": _digest(list(runs)),
            "environment": environment,
            "blas_threads": 1,
            "execution": "sequential CPU",
        },
    )
