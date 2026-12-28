"""Fixed production schedules and an isolated Python-only fixture design."""

from dataclasses import dataclass, fields
from itertools import product
from pathlib import Path
from typing import NamedTuple

import yaml

from .classifier import ClassifierConfig
from .sampling import _STRATEGY_IDS, _class_id, _integer
from .state import _batch_settings

_STRATEGIES = tuple(_STRATEGY_IDS)
_APPROVED = {
    "pilot": ((3,), (81,), 5),
    "primary": (
        tuple(range(10)),
        (81, 42, 123, 2023, 2026, 17, 314, 512, 1024, 2025),
        500,
    ),
}


class RunKey(NamedTuple):
    """Unbound schedule position, independent of the cache and source."""

    missing_class: int
    seed: int
    strategy: str


@dataclass(frozen=True)
class StudyConfig:
    """Ordered schedule axes and common settings. Synthetic is Python-only."""

    study_type: str
    missing_classes: tuple[int, ...]
    seeds: tuple[int, ...]
    strategies: tuple[str, ...]
    initial_samples_per_class: int
    batch_size: int
    annotation_budget: int
    classifier: ClassifierConfig

    def __post_init__(self) -> None:
        if type(self.classifier) is not ClassifierConfig:
            raise ValueError("Expected the approved classifier")
        for axis, kind in (
            (self.missing_classes, int),
            (self.seeds, int),
            (self.strategies, str),
        ):
            if (
                type(axis) is not tuple
                or not axis
                or any(type(value) is not kind for value in axis)
                or len(set(axis)) != len(axis)
            ):
                raise ValueError("Expected unique, typed schedule entries")
        for missing in self.missing_classes:
            _class_id(missing)
        for seed in self.seeds:
            _integer(seed, "seed")
        if not set(self.strategies) <= set(_STRATEGIES):
            raise ValueError("Unknown strategy")
        _integer(self.initial_samples_per_class, "initial_samples_per_class", 1)
        _batch_settings(self.batch_size, self.annotation_budget)
        if self.study_type == "synthetic":
            return
        if self.study_type not in _APPROVED:
            raise ValueError("Unknown study type")
        classes, seeds, _ = _APPROVED[self.study_type]
        if (
            self.missing_classes != classes
            or self.seeds != seeds
            or self.strategies != _STRATEGIES
            or self.initial_samples_per_class != 20
            or self.batch_size != 5
            or self.annotation_budget != 100
        ):
            raise ValueError(f"Unsupported {self.study_type} design")

    def schedule(self) -> tuple[RunKey, ...]:
        """Return the checked Cartesian product in execution order."""
        axes = self.missing_classes, self.seeds, self.strategies
        keys = tuple(RunKey(*values) for values in product(*axes))
        expected = len(self.missing_classes) * len(self.seeds) * len(self.strategies)
        if self.study_type in _APPROVED:
            expected = _APPROVED[self.study_type][2]
        if len(set(keys)) != len(keys) or len(keys) != expected:
            raise ValueError("Incorrect schedule coverage")
        return keys


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError("Duplicate YAML mapping key")
        return mapping


def _settings(path: Path, model: type) -> dict:
    try:
        values = yaml.load(path.read_text("utf-8"), Loader=_UniqueLoader)
    except (yaml.YAMLError, KeyError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError(f"Invalid YAML in {path}") from exc
    if not isinstance(values, dict) or values.keys() != {f.name for f in fields(model)}:
        raise ValueError(f"Expected exactly the {model.__name__} keys in {path}")
    return values


def load_study_config(path: str | Path) -> StudyConfig:
    """Validate production YAML and its sibling classifier with strict keys."""
    path = Path(path)
    values = _settings(path, StudyConfig)
    if values["study_type"] not in ("pilot", "primary"):
        raise ValueError("Expected pilot or primary")
    if values["classifier"] != "classifier.yaml":
        raise ValueError("Expected classifier.yaml beside the study configuration")
    classifier = _settings(path.parent / "classifier.yaml", ClassifierConfig)
    values["classifier"] = ClassifierConfig(**classifier)
    for name in ("missing_classes", "seeds", "strategies"):
        if not isinstance(values[name], list):
            raise ValueError(f"Expected a list for {name}")
        values[name] = tuple(values[name])
    return StudyConfig(**values)
