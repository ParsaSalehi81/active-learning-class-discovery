"""Closed-set classification of frozen, unit-length CIFAR-10 embeddings."""

import warnings
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from .features import FEATURE_DIM, NORM_ATOL

PROBABILITY_ATOL = 1e-8


@dataclass(frozen=True)
class ClassifierConfig:
    """Fixed protocol settings. Field defaults define the approved values."""

    model: str = "logistic_regression"
    solver: str = "lbfgs"
    penalty: str = "l2"
    C: float = 1.0
    max_iter: int = 500
    tol: float = 0.0001
    fit_intercept: bool = True
    class_weight: None = None
    warm_start: bool = False

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            expected = field.default
            # Exact type and value checks exclude booleans as numbers,
            # non-finite floats and all changes to the protocol.
            if type(value) is not type(expected) or value != expected:
                raise ValueError(
                    f"Unsupported {field.name}. Expected {expected!r}"
                )


def load_classifier_config(
    path: str | Path = "configs/classifier.yaml",
) -> ClassifierConfig:
    """Load a complete safe YAML mapping relative to the working directory."""
    try:
        settings = yaml.safe_load(Path(path).read_text("utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}") from exc
    if not isinstance(settings, dict):
        raise ValueError("Expected a YAML mapping")
    required = {field.name for field in fields(ClassifierConfig)}
    if settings.keys() != required:
        raise ValueError(
            f"Missing keys {required - settings.keys()}, "
            f"unexpected keys {settings.keys() - required}"
        )
    return ClassifierConfig(**settings)


def build_classifier(config: ClassifierConfig) -> LogisticRegression:
    """Build an unfitted estimator. lbfgs uses multinomial loss for K >= 3."""
    if not isinstance(config, ClassifierConfig):
        raise TypeError("Expected ClassifierConfig")
    parameters = asdict(config)
    del parameters["model"]
    return LogisticRegression(**parameters)


def _validate_features(features: NDArray) -> None:
    if (
        not isinstance(features, np.ndarray)
        or features.ndim != 2
        or features.shape[1] != FEATURE_DIM
        or not len(features)
        or features.dtype.kind not in "iuf"
    ):
        raise ValueError(f"Expected nonempty real features (N, {FEATURE_DIM})")
    # Keep temporary storage bounded on read-only memory-mapped pools.
    for start in range(0, len(features), 1024):
        block = features[start : start + 1024]
        if not np.isfinite(block).all():
            raise ValueError("Non-finite features")
        if block.dtype == np.float16:
            block = block.astype(np.float32)
        norms = np.linalg.norm(block, axis=1)
        if not np.allclose(norms, 1, atol=NORM_ATOL, rtol=0):
            raise ValueError("Expected unit L2 feature norms")


def fit_classifier(
    features: NDArray, labels: NDArray, config: ClassifierConfig
) -> LogisticRegression:
    """Fit from scratch on labeled rows (N, 512) and revealed IDs (N,) only."""
    _validate_features(features)
    if (
        not isinstance(labels, np.ndarray)
        or labels.shape != (len(features),)
        or labels.dtype.kind not in "iu"
        or np.any((labels < 0) | (labels > 9))
    ):
        raise ValueError("Expected one integer label in [0, 9] per row")
    if np.unique(labels).size < 2:
        raise ValueError("Fitting requires at least two observed classes")

    classifier = build_classifier(config)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            classifier.fit(features, labels)
        except ConvergenceWarning as exc:
            raise RuntimeError(
                f"lbfgs failed to converge (max_iter={config.max_iter}, "
                f"tol={config.tol}): {exc}"
            ) from exc
    return classifier


def predict_labels(
    classifier: LogisticRegression, features: NDArray
) -> NDArray[np.integer]:
    """Return original observed CIFAR-10 IDs (N,) for unit embeddings."""
    _validate_features(features)
    return classifier.predict(features)


def predict_probabilities(
    classifier: LogisticRegression, features: NDArray
) -> NDArray[np.floating]:
    """Return (N, K) probabilities with column j for classifier.classes_[j]."""
    _validate_features(features)
    probabilities = classifier.predict_proba(features)
    if probabilities.shape != (len(features), len(classifier.classes_)):
        raise ValueError("Unexpected probability matrix shape")
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1 + PROBABILITY_ATOL)
        or not np.allclose(
            probabilities.sum(axis=1), 1, atol=PROBABILITY_ATOL, rtol=0
        )
    ):
        raise ValueError("Invalid observed-class probabilities")
    return probabilities
