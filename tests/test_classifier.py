"""Offline checks for the fixed classifier and observed-class transitions."""

import warnings
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import yaml
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.linear_model import LogisticRegression

from al_discovery.classifier import (
    ClassifierConfig,
    build_classifier,
    fit_classifier,
    load_classifier_config,
    predict_labels,
    predict_probabilities,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs/classifier.yaml"
PARAMETERS = {
    "solver": "lbfgs",
    "penalty": "l2",
    "C": 1.0,
    "max_iter": 500,
    "tol": 0.0001,
    "fit_intercept": True,
    "class_weight": None,
    "warm_start": False,
}
SETTINGS = {"model": "logistic_regression", **PARAMETERS}
ROWS = np.eye(10, 512, dtype=np.float32)
IDS = np.arange(10)


def test_approved_config_and_estimator() -> None:
    config = load_classifier_config(CONFIG)
    assert asdict(config) == SETTINGS
    assert config == ClassifierConfig()
    model = build_classifier(config)
    assert isinstance(model, LogisticRegression)
    for name, value in PARAMETERS.items():
        assert getattr(model, name) == value
    assert not hasattr(model, "classes_")


@pytest.mark.parametrize(
    "content",
    [
        "!!python/tuple [1, 2]",
        "solver: [",
        "[]",
        yaml.safe_dump(PARAMETERS),
        yaml.safe_dump(dict(SETTINGS, scale=True)),
    ],
)
def test_invalid_yaml(tmp_path: Path, content: str) -> None:
    path = tmp_path / "classifier.yaml"
    path.write_text(content, "utf-8")
    with pytest.raises(ValueError):
        load_classifier_config(path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("model", "svm"),
        ("solver", "saga"),
        ("penalty", "l1"),
        ("C", 2.0),
        ("C", True),
        ("C", np.inf),
        ("max_iter", 501),
        ("max_iter", 500.0),
        ("tol", 0.001),
        ("tol", np.nan),
        ("tol", "0.0001"),
        ("fit_intercept", 1),
        ("fit_intercept", False),
        ("class_weight", "balanced"),
        ("warm_start", True),
        ("warm_start", 0),
    ],
)
def test_fixed_settings(tmp_path: Path, key: str, value: object) -> None:
    path = tmp_path / "classifier.yaml"
    settings = {**SETTINGS, key: value}
    path.write_text(yaml.safe_dump(settings), "utf-8")
    with pytest.raises(ValueError, match=key):
        load_classifier_config(path)
    with pytest.raises(ValueError, match=key):
        ClassifierConfig(**settings)


@pytest.mark.parametrize("missing", range(10))
def test_discovery_transition(missing: int) -> None:
    config = load_classifier_config(CONFIG)
    observed = IDS[IDS != missing]
    labels = np.tile(observed[::-1], 3)
    initial = fit_classifier(ROWS[labels], labels, config)
    np.testing.assert_array_equal(initial.classes_, observed)
    assert initial.coef_.shape == (9, 512)
    assert initial.intercept_.shape == (9,)
    assert initial.n_iter_.shape == (1,)

    probabilities = predict_probabilities(initial, ROWS)
    assert probabilities.shape == (10, 9)
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-8, rtol=0)
    np.testing.assert_allclose(probabilities, initial.predict_proba(ROWS))
    predictions = predict_labels(initial, ROWS)
    np.testing.assert_array_equal(predictions, initial.predict(ROWS))
    assert missing not in predictions
    recall = np.mean(predictions[IDS == missing] == missing)
    assert recall == 0

    # Exclude the withheld prototype, whose scores can tie by symmetry.
    scores = probabilities[observed]
    assert np.all((scores == scores.max(axis=1, keepdims=True)).sum(1) == 1)
    np.testing.assert_array_equal(
        predictions[observed], observed[scores.argmax(axis=1)]
    )

    expanded = np.append(labels, missing)
    updated = fit_classifier(ROWS[expanded], expanded, config)
    np.testing.assert_array_equal(updated.classes_, IDS)
    assert updated.coef_.shape == (10, 512)
    assert updated.intercept_.shape == (10,)
    assert predict_probabilities(updated, ROWS).shape == (10, 10)
    np.testing.assert_array_equal(initial.classes_, observed)


def test_fresh_reproducible_fits_and_read_only_maps(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    features = rng.normal(size=(30, 512)).astype(np.float32)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    labels = np.tile(IDS, 3)
    np.save(tmp_path / "features.npy", features)
    np.save(tmp_path / "labels.npy", labels)
    config = ClassifierConfig()
    first = fit_classifier(features, labels, config)
    expected = predict_probabilities(first, features)
    mapped = np.load(tmp_path / "features.npy", mmap_mode="r")
    targets = np.load(tmp_path / "labels.npy", mmap_mode="r")
    np.testing.assert_array_equal(mapped, features)
    np.testing.assert_array_equal(targets, labels)
    second = fit_classifier(mapped, targets, config)
    assert first is not second
    assert not np.shares_memory(first.coef_, second.coef_)
    np.testing.assert_allclose(predict_probabilities(second, mapped), expected)
    np.testing.assert_array_equal(
        predict_labels(second, mapped), predict_labels(first, features)
    )


@pytest.mark.parametrize(
    "features",
    [
        ROWS[0], ROWS[:, None], ROWS[:, :-1], ROWS[:0],
        ROWS.astype(bool), ROWS.astype(complex), ROWS.astype(str),
        np.full_like(ROWS, np.nan), np.full_like(ROWS, np.inf),
        ROWS * 0, ROWS * 2, ROWS * (1 + 1.5e-5),
    ],
)
def test_invalid_features(features: np.ndarray) -> None:
    config = ClassifierConfig()
    with pytest.raises(ValueError, match="feature"):
        fit_classifier(features, IDS, config)
    model = fit_classifier(ROWS, IDS, config)
    for predict in (predict_labels, predict_probabilities):
        with pytest.raises(ValueError, match="feature"):
            predict(model, features)


@pytest.mark.parametrize(
    "labels",
    [
        IDS[:, None], IDS[:-1], IDS - 1, IDS + 1, IDS.astype(bool),
        IDS.astype(float), IDS + 0.5, np.zeros_like(IDS),
    ],
)
def test_invalid_labels(labels: np.ndarray) -> None:
    with pytest.raises(ValueError, match="label|classes"):
        fit_classifier(ROWS, labels, ClassifierConfig())


def test_two_singletons_and_norm_tolerance() -> None:
    labels = np.array([3, 8])
    features = ROWS[labels] * (1 + 5e-6)
    model = fit_classifier(features, labels, ClassifierConfig())
    np.testing.assert_array_equal(model.classes_, labels)
    assert predict_probabilities(model, ROWS).shape == (10, 2)


def test_unfitted_prediction() -> None:
    for predict in (predict_labels, predict_probabilities):
        with pytest.raises(NotFittedError):
            predict(build_classifier(ClassifierConfig()), ROWS)


@pytest.mark.parametrize(
    "output",
    [
        [[1.0]], [[0.5, 0.5]] * 2, [[np.nan, 0]], [[np.inf, 0]],
        [[-1e-10, 1.0]], [[1.1, 0]], [[0.3, 0.6]],
    ],
)
def test_invalid_probabilities(output: list[list[float]]) -> None:
    model = Mock(classes_=np.array([2, 5]))
    model.predict_proba.return_value = np.array(output)
    with pytest.raises(ValueError, match="probabilit"):
        predict_probabilities(model, ROWS[:1])


def test_local_convergence_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def warn_fit(*args: object) -> None:
        warnings.warn("unrelated", UserWarning)
        warnings.warn("iteration limit", ConvergenceWarning)

    monkeypatch.setattr(LogisticRegression, "fit", warn_fit)
    original_filters = warnings.filters.copy()
    with pytest.warns(UserWarning, match="unrelated"):
        diagnostic = "lbfgs.*500.*iteration limit"
        with pytest.raises(RuntimeError, match=diagnostic) as exc:
            fit_classifier(ROWS, IDS, ClassifierConfig())
    assert isinstance(exc.value.__cause__, ConvergenceWarning)
    assert warnings.filters == original_filters
