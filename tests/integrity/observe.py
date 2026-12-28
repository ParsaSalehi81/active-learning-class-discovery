"""Call-through probes for the real engine on synthetic inputs."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

from al_discovery import experiment
from al_discovery.acquisition import KCenterSelector
from al_discovery.cache import FeatureCache
from al_discovery.classifier import load_classifier_config
from al_discovery.features import Embeddings
from al_discovery.oracle import AnnotationOracle
from al_discovery.records import RunRecord
from al_discovery.run_config import RunConfig
from al_discovery.sampling import InitialPartition
from al_discovery.state import ActiveLearningState

STRATEGIES = ("random", "least_confidence", "margin", "entropy", "k_center")
PARAMETERS = {
    "solver": "lbfgs", "penalty": "l2", "C": 1.0, "max_iter": 500,
    "tol": 1e-4, "fit_intercept": True, "class_weight": None,
    "warm_start": False,
}
Ids = tuple[int, ...]


def frozen(array: NDArray) -> NDArray:
    """Copy into immutable storage, including when given a mutable view."""
    return np.frombuffer(array.tobytes(), array.dtype).reshape(array.shape)


def synthetic_cache() -> FeatureCache:
    """Generate distinct unit rows with class signal and individual noise."""
    rng = np.random.Generator(np.random.PCG64(71081))
    prototypes = rng.standard_normal((10, 512))

    def rows(size: int) -> Embeddings:
        ids = np.arange(size, dtype=np.int64)
        labels = rng.permutation(ids % 10)
        values = rng.standard_normal((size, 512)) + 0.3 * prototypes[labels]
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        return Embeddings(
            frozen(values.astype(np.float32)), frozen(labels), frozen(ids)
        )

    return FeatureCache({"train": rows(400), "test": rows(100)}, {})


def initial_ids(labels: NDArray) -> Ids:
    """Replay the approved class-ordered draws using original train IDs."""
    rng = np.random.Generator(np.random.PCG64(81))
    selected = []
    for label in (0, 1, 2, 4, 5, 6, 7, 8, 9):
        candidates = [i for i, value in enumerate(labels) if value == label]
        selected.extend(rng.choice(candidates, 20, replace=False).tolist())
    return tuple(sorted(selected))


def rng_state(rng: np.random.Generator) -> str:
    """Include the PCG64 buffer as well as the core generator state."""
    return json.dumps(rng.bit_generator.state, sort_keys=True)


@dataclass(frozen=True)
class Snapshot:
    """Learner state at fit time and original-ID evaluation predictions."""

    labeled: Ids
    revealed: Ids
    eligible: Ids
    classes: Ids
    predictions: Ids


@dataclass(frozen=True)
class Decision:
    """Selection in original ID order, with optional aligned pool evidence."""

    pool: Ids
    batch: Ids
    before: str
    after: str
    probabilities: NDArray | None
    distances: NDArray | None


@dataclass(frozen=True)
class Trace:
    """Evidence from one execution, independent of production timings."""

    record: RunRecord
    snapshots: tuple[Snapshot, ...]
    decisions: tuple[Decision, ...]
    committed: tuple[NDArray, ...]


def check_fit(
    train: Embeddings, labeled: Ids, revealed: Ids, x: NDArray, y: NDArray
) -> None:
    """Compare ordered rows exactly before estimator fitting."""
    assert x.dtype == np.float32 and y.dtype.kind in "iu"
    assert np.array_equal(frozen(x), train.features[list(labeled)]), "fit rows"
    assert np.array_equal(frozen(y), revealed), "fit labels"


def check_columns(
    model: LogisticRegression, rows: NDArray, probabilities: NDArray
) -> None:
    """Check all columns against multinomial logits in fitted class order."""
    logits = rows @ model.coef_.T + model.intercept_
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    expected = weights / weights.sum(axis=1, keepdims=True)
    assert probabilities.shape == (len(rows), len(model.classes_))
    assert probabilities.dtype == np.float64
    np.testing.assert_allclose(probabilities, expected, atol=1e-12, rtol=0)


def check_mapping(
    classes: Ids, probabilities: NDArray, predictions: Ids
) -> None:
    """Map column positions through the possibly noncontiguous original IDs."""
    expected = tuple(classes[i] for i in probabilities.argmax(axis=1))
    assert predictions == expected, "class mapping"


def check_batch(batch: Ids, eligible: Ids) -> None:
    """Require one complete query drawn only from the current pool."""
    assert len(batch) == len(set(batch)) == 5
    assert set(batch) <= set(eligible), "ineligible query"


def _check_record(
    record: RunRecord, snapshots: list[Snapshot], decisions: list[Decision],
    answers: list[Ids],
) -> None:
    first = snapshots[0]
    assert record.initial_indices == first.labeled
    assert record.initial_labels == first.revealed
    history = tuple(i for d in decisions for i in d.batch)
    labels = tuple(y for batch in answers for y in batch)
    assert record.acquired_indices == history
    assert record.acquired_labels == labels
    assert len(snapshots) == len(record.checkpoints) == 21
    for step, (point, view) in enumerate(zip(record.checkpoints, snapshots)):
        assert (point.round_number, point.annotations) == (step, 5 * step)
        batch = decisions[step - 1].batch if step else ()
        assert point.batch_indices == batch
        assert point.batch_labels == (answers[step - 1] if step else ())
        assert point.labeled_size == len(view.labeled) == 180 + step * 5
        assert point.pool_size == len(view.eligible) == 220 - step * 5
        assert point.observed_classes == view.classes
        assert point.observed_count == len(view.classes)
        assert point.acquired_missing_count == view.revealed[180:].count(3)
        if 3 not in view.classes:
            assert point.missing_recall == 0 and 3 not in view.predictions


def observe(
    strategy: str, cache: FeatureCache, *, owners: set[object] | None = None
) -> Trace:
    """Verify every call online against the split and completed oracle replies.

    Keep strong references only for identity checks. Copy scientific evidence
    at the boundary, before passing inputs onward or returning outputs.
    """
    path = Path(__file__).resolve().parents[2] / "configs/classifier.yaml"
    config = RunConfig(
        strategy, 3, 81, load_classifier_config(path),
        train_size=400, test_size=100, synthetic=True,
    )
    approved = {"model": "logistic_regression", **PARAMETERS}
    assert asdict(config.classifier) == approved
    train, test = cache.partitions["train"], cache.partitions["test"]
    labeled = initial_ids(train.labels)
    revealed = tuple(train.labels[list(labeled)].tolist())
    eligible = tuple(sorted(set(range(400)) - set(labeled)))
    events: list[str] = []
    decisions: list[Decision] = []
    answers: list[Ids] = []
    snapshots: list[Snapshot] = []
    committed: list[NDArray] = []
    fitted_rows: tuple[Ids, Ids, Ids]
    models: set[LogisticRegression] = set()
    identities = owners if owners is not None else set()
    state: ActiveLearningState
    latest: LogisticRegression
    stream: np.random.Generator
    pending: NDArray | None = None

    def remember(instance: object) -> None:
        assert instance not in identities, "reused mutable run object"
        identities.add(instance)

    def start(
        partition: InitialPartition, **settings: int
    ) -> ActiveLearningState:
        nonlocal state
        state = ActiveLearningState(partition, **settings)
        remember(state)
        assert (state.batch_size, state.annotation_budget) == (5, 100)
        return state

    fit = LogisticRegression.fit

    def fitting(
        model: LogisticRegression, x: NDArray, y: NDArray
    ) -> LogisticRegression:
        nonlocal latest, fitted_rows
        events.append("fit")
        assert model not in models and not hasattr(model, "coef_")
        models.add(model)
        latest = model
        settings = model.get_params()
        assert {k: settings[k] for k in PARAMETERS} == PARAMETERS
        check_fit(train, labeled, revealed, x, y)
        fitted_rows = (
            tuple(state.labeled_indices.tolist()),
            tuple(state.revealed_labels.tolist()),
            tuple(state.unlabeled_indices.tolist()),
        )
        assert fitted_rows == (labeled, revealed, eligible)
        assert tuple(state.acquired_indices) == labeled[180:]
        assert tuple(state.acquired_labels) == revealed[180:]
        assert state.completed_rounds == len(answers)
        assert state.consumed_annotations == 5 * len(answers)
        result = fit(model, x, y)
        assert tuple(model.classes_) == tuple(sorted(set(revealed)))
        return result

    predict = experiment.predict_labels

    def evaluate(model: LogisticRegression, rows: NDArray) -> NDArray:
        events.append("evaluate")
        assert model is latest and rows is test.features
        classes = tuple(model.classes_.tolist())
        result = predict(model, rows)
        predictions = tuple(result.tolist())
        probabilities = model.predict_proba(rows)
        check_columns(model, rows, probabilities)
        check_mapping(classes, probabilities, predictions)
        snapshots.append(Snapshot(*fitted_rows, classes, predictions))
        return result

    predict_pool = experiment.predict_probabilities
    pool_output: NDArray | None = None

    def score_pool(model: LogisticRegression, rows: NDArray) -> NDArray:
        nonlocal pool_output
        assert model is latest and pool_output is None
        assert np.array_equal(frozen(rows), train.features[list(eligible)])
        result = predict_pool(model, rows)
        pool_output = frozen(result)
        check_columns(model, rows, pool_output)
        return result

    uncertainty = experiment.select_uncertainty

    def rank(
        pool: NDArray, probabilities: NDArray, size: int, name: str,
        rng: np.random.Generator,
    ) -> NDArray:
        nonlocal pending, pool_output
        assert pending is None and name == strategy and rng is stream
        assert tuple(pool) == eligible and size == 5
        pending = frozen(probabilities)
        assert np.array_equal(pending, pool_output)
        pool_output = None
        return uncertainty(pool, probabilities, size, name, rng)

    select = experiment._select_batch

    def choose(
        name: str, pool: NDArray, size: int, rng: np.random.Generator,
        features: NDArray, model: LogisticRegression,
        selector: KCenterSelector | None,
    ) -> tuple[NDArray, float, float]:
        nonlocal pending, stream
        offered = tuple(pool.tolist())
        assert name == strategy and size == 5 and offered == eligible
        assert model is latest and features is train.features
        if not decisions:
            stream = rng
            remember(stream)
        assert rng is stream
        assert (selector is not None) == (name == "k_center")
        before = rng_state(rng)
        geometry = frozen(selector.min_squared_distances) if selector else None
        result = select(name, pool, size, rng, features, model, selector)
        batch = tuple(result[0].tolist())
        check_batch(batch, eligible)
        assert (pending is not None) == (name in STRATEGIES[1:4])
        decisions.append(Decision(
            offered, batch, before, rng_state(rng), pending, geometry
        ))
        pending = None
        events.append("selected")
        return result

    query = AnnotationOracle.query

    def annotate(oracle: AnnotationOracle, indices: NDArray) -> NDArray:
        nonlocal labeled, revealed, eligible
        events.append("query")
        batch = tuple(indices.tolist())
        assert batch == decisions[len(answers)].batch
        result = query(oracle, indices)
        labels = tuple(result.tolist())
        assert labels == tuple(train.labels[list(batch)])
        answers.append(labels)
        labeled += batch
        revealed += labels
        eligible = tuple(i for i in eligible if i not in batch)
        events.append("answered")
        return result

    commit = KCenterSelector.commit

    def publish(
        selector: KCenterSelector, centers: NDArray, pool: NDArray
    ) -> None:
        assert tuple(centers) == labeled and tuple(pool) == eligible
        commit(selector, centers, pool)
        committed.append(frozen(selector.min_squared_distances))
        events.append("commit")

    global_state = np.random.get_state()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(experiment, "ActiveLearningState", start)
        patch.setattr(LogisticRegression, "fit", fitting)
        patch.setattr(experiment, "predict_labels", evaluate)
        patch.setattr(experiment, "predict_probabilities", score_pool)
        patch.setattr(experiment, "select_uncertainty", rank)
        patch.setattr(experiment, "_select_batch", choose)
        patch.setattr(AnnotationOracle, "query", annotate)
        patch.setattr(KCenterSelector, "commit", publish)
        record = experiment.run_experiment(config, cache)
    np.testing.assert_equal(np.random.get_state(), global_state)
    assert pool_output is None and pending is None
    assert record.config == config
    cycle = ["selected", "query", "answered"]
    if strategy == "k_center":
        cycle.append("commit")
    assert events == ["fit", "evaluate"] + (cycle + ["fit", "evaluate"]) * 20
    assert len(models) == 21 and len(decisions) == len(answers) == 20
    assert rng_state(stream) == decisions[-1].after
    _check_record(record, snapshots, decisions, answers)
    return Trace(record, tuple(snapshots), tuple(decisions), tuple(committed))


def after_split(strategy: str, cache: FeatureCache, changed: NDArray) -> Trace:
    """Substitute labels on a private cache after seeded split verification."""
    original = cache.partitions["train"]
    labels = original.labels.copy()
    labels.flags.writeable = False
    train = Embeddings(original.features, labels, original.indices)
    local = FeatureCache(dict(cache.partitions, train=train), {})
    start = experiment._start

    def intervene(
        config: RunConfig, source: NDArray, supplied: InitialPartition | None
    ) -> InitialPartition:
        assert source is labels
        split = start(config, source, supplied)
        ids = split.labeled_indices
        assert np.array_equal(changed[ids], split.revealed_labels)
        # Affect both the cache reference and the real oracle's later copy.
        labels.flags.writeable = True
        labels[:] = changed
        labels.flags.writeable = False
        return split

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(experiment, "_start", intervene)
        trace = observe(strategy, local)
    np.testing.assert_array_equal(labels, changed)
    return trace
