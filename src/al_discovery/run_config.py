"""Immutable single-run settings and binding to a verified feature manifest."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .cache import SOURCE_SHA, _validate_metadata
from .classifier import ClassifierConfig, load_classifier_config
from .data import PARTITION_SIZES
from .features import FEATURE_DIM
from .sampling import _STRATEGY_IDS, _class_id, _integer
from .state import _batch_settings


def _digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _manifest_id(metadata: dict[str, Any]) -> str:
    """Check schema and file descriptors. File verification belongs to load_cache."""
    try:
        _validate_metadata(metadata)
        for split, size in PARTITION_SIZES.items():
            for kind in ("labels", "indices", "features"):
                entry = metadata["arrays"][f"{split}_{kind}.npy"]
                features = kind == "features"
                if (
                    entry["shape"] != ([size, FEATURE_DIM] if features else [size])
                    or entry["dtype"] != ("float32" if features else "int64")
                    or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
                ):
                    raise ValueError(f"Invalid manifest for {split} {kind}")
        return _digest(metadata)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid feature manifest") from exc


@dataclass(frozen=True)
class RunConfig:
    """One paired run. Only explicit synthetic fixtures may vary the design."""

    strategy: str
    missing_class: int
    seed: int
    classifier: ClassifierConfig
    source_commit: str | None = None
    feature_manifest_sha256: str | None = None
    initial_samples_per_class: int = 20
    batch_size: int = 5
    annotation_budget: int = 100
    train_size: int = 50_000
    test_size: int = 10_000
    synthetic: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.strategy, str) or self.strategy not in _STRATEGY_IDS:
            raise ValueError("Unknown acquisition strategy")
        if type(self.classifier) is not ClassifierConfig:
            raise ValueError("Expected the approved classifier configuration")
        if type(self.synthetic) is not bool:
            raise ValueError("Expected a Boolean synthetic flag")
        _class_id(self.missing_class)
        _batch_settings(self.batch_size, self.annotation_budget)
        for name in (
            "seed",
            "missing_class",
            "initial_samples_per_class",
            "batch_size",
            "annotation_budget",
            "train_size",
            "test_size",
        ):
            minimum = 0 if name in ("seed", "missing_class") else 1
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum))
        if (
            self.train_size
            < 9 * self.initial_samples_per_class + self.annotation_budget
        ):
            raise ValueError("Training partition too small for budget")
        if self.synthetic:
            if (
                self.source_commit is not None
                or self.feature_manifest_sha256 is not None
            ):
                raise ValueError("Synthetic fixtures must omit production provenance")
            return
        if (
            self.initial_samples_per_class != 20
            or self.batch_size != 5
            or self.annotation_budget != 100
            or self.train_size != 50_000
            or self.test_size != 10_000
        ):
            raise ValueError("Unsupported production design")
        if (
            not isinstance(self.source_commit, str)
            or not SOURCE_SHA.fullmatch(self.source_commit)
            or not isinstance(self.feature_manifest_sha256, str)
            or not re.fullmatch("[0-9a-f]{64}", self.feature_manifest_sha256)
        ):
            raise ValueError("Expected full experiment commit and feature manifest ID")

    def check_manifest(self, metadata: dict[str, Any]) -> None:
        """Require the exact feature manifest bound at configuration time."""
        if not isinstance(metadata, dict):
            raise TypeError("Expected feature metadata")
        if self.synthetic:
            if metadata:
                raise ValueError("Expected empty metadata for synthetic fixtures")
        elif _manifest_id(metadata) != self.feature_manifest_sha256:
            raise ValueError("Feature manifest differs from configuration")

    @property
    def purpose(self) -> str:
        """Dedicated acquisition stream used throughout this run."""
        return "random_acquisition" if self.strategy == "random" else "tie_breaking"


def load_run_config(
    path: str | Path = "configs/single_run.yaml",
    *,
    source_commit: str,
    feature_metadata: dict[str, Any],
) -> RunConfig:
    """Bind production YAML to experiment source and load_cache metadata."""
    path = Path(path)
    try:
        settings = yaml.safe_load(path.read_text("utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}") from exc
    required = {
        "strategy",
        "missing_class",
        "seed",
        "initial_samples_per_class",
        "batch_size",
        "annotation_budget",
        "classifier",
    }
    if not isinstance(settings, dict) or settings.keys() != required:
        raise ValueError("Expected exactly the single-run YAML keys")
    classifier = settings.pop("classifier")
    if not isinstance(classifier, str) or not classifier.strip():
        raise ValueError("Expected a classifier configuration path")
    return RunConfig(
        **settings,
        classifier=load_classifier_config(path.parent / classifier),
        source_commit=source_commit,
        feature_manifest_sha256=_manifest_id(feature_metadata),
    )
