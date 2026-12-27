"""Sequential CPU execution of exactly one fixed-budget experiment."""

import ctypes
import platform
import time
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from importlib.metadata import version

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_info, threadpool_limits

from .acquisition import KCenterSelector, select_random, select_uncertainty
from .cache import FeatureCache, _validate_partition
from .classifier import fit_classifier, predict_labels, predict_probabilities
from .discovery import discovery_outcome
from .features import Embeddings, validate_embeddings
from .metrics import macro_f1, missing_class_recall, normalized_aulc, overall_accuracy
from .oracle import AnnotationOracle
from .records import (
    SCHEMA_VERSION,
    Checkpoint,
    RunRecord,
    run_identity,
    validate_record,
)
from .run_config import RunConfig
from .sampling import InitialPartition, acquisition_rng, initial_partition
from .state import ActiveLearningState


@contextmanager
def _single_threaded_blas() -> Iterator[str]:
    with threadpool_limits(limits=1, user_api="blas"):
        pools = [p for p in threadpool_info() if p["user_api"] == "blas"]
        if any(p["num_threads"] != 1 for p in pools):
            raise RuntimeError("BLAS thread limit was not applied")
        libraries = [f"{p['internal_api']} {p['version']}" for p in pools]
        # Accelerate is invisible to threadpoolctl. Its macOS 15+ setting
        # applies only to the calling thread, including LAPACK operations.
        accelerate = None
        if platform.system() == "Darwin":
            library = ctypes.CDLL(
                "/System/Library/Frameworks/Accelerate.framework/Accelerate"
            )
            if hasattr(library, "BLASSetThreading"):
                previous = library.BLASGetThreading()
                if library.BLASSetThreading(1) != 0:
                    raise RuntimeError("Could not limit Accelerate BLAS")
                accelerate = library
                libraries.append("Accelerate")
        try:
            if not libraries:
                raise RuntimeError("Cannot verify a single-threaded BLAS backend")
            yield ", ".join(sorted(libraries)) + " (1 thread)"
        finally:
            if accelerate is not None and accelerate.BLASSetThreading(previous) != 0:
                raise RuntimeError("Could not restore Accelerate BLAS")


def _validate_inputs(config: RunConfig, cache: FeatureCache) -> None:
    if type(config) is not RunConfig or not isinstance(cache, FeatureCache):
        raise TypeError("Expected RunConfig and FeatureCache")
    config.check_manifest(cache.metadata)
    if cache.partitions.keys() != {"train", "test"}:
        raise ValueError("Expected training and test partitions")
    for split, size in (("train", config.train_size), ("test", config.test_size)):
        rows = cache.partitions[split]
        if not isinstance(rows, Embeddings) or any(
            not isinstance(array, np.ndarray) or np.ma.isMaskedArray(array)
            for array in (rows.features, rows.labels, rows.indices)
        ):
            raise ValueError("Expected unmasked embedding arrays")
        if config.synthetic:
            validate_embeddings(rows, size)
        else:
            _validate_partition(split, rows)


def _start(
    config: RunConfig,
    labels: NDArray,
    supplied: InitialPartition | None,
) -> InitialPartition:
    expected = initial_partition(
        labels,
        config.missing_class,
        config.seed,
        initial_samples_per_class=config.initial_samples_per_class,
    )
    if supplied is None:
        return expected
    if not isinstance(supplied, InitialPartition) or any(
        not np.array_equal(getattr(supplied, name), getattr(expected, name))
        for name in ("labeled_indices", "revealed_labels", "unlabeled_indices")
    ):
        raise ValueError("Supplied partition differs from the seeded split")
    return supplied


def _select_batch(
    strategy: str,
    pool: NDArray,
    size: int,
    rng: np.random.Generator,
    features: NDArray,
    classifier: LogisticRegression,
    selector: KCenterSelector | None,
) -> tuple[NDArray, float, float]:
    """Select from training geometry or observed-class probabilities only."""
    start = time.perf_counter()
    prediction_seconds = 0.0
    if strategy == "random":
        batch = select_random(pool, size, rng)
    elif selector is not None:
        batch = selector.propose(pool, size)
    else:
        probabilities = predict_probabilities(classifier, features[pool])
        end = time.perf_counter()
        prediction_seconds = end - start
        start = end
        batch = select_uncertainty(pool, probabilities, size, strategy, rng)
    return batch, prediction_seconds, time.perf_counter() - start


def _evaluate(
    classifier: LogisticRegression,
    test: Embeddings,
    missing_class: int,
) -> tuple[float, float, float]:
    predictions = predict_labels(classifier, test.features)
    return (
        overall_accuracy(test.labels, predictions),
        missing_class_recall(test.labels, predictions, missing_class),
        macro_f1(test.labels, predictions),
    )


def run_experiment(
    config: RunConfig,
    cache: FeatureCache,
    *,
    partition: InitialPartition | None = None,
) -> RunRecord:
    """Execute one run on a verified load_cache result or explicit synthetic fixture.

    Validate cache inputs outside the timer. Exceptions abort the run, including
    failed fits, annotations and k-center commits. No partial result is returned.
    """
    with _single_threaded_blas() as blas:
        _validate_inputs(config, cache)
        environment = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": version("scipy"),
            "sklearn": version("scikit-learn"),
            "threadpoolctl": version("threadpoolctl"),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "blas": blas,
        }
        train, test = cache.partitions["train"], cache.partitions["test"]
        start = time.perf_counter()
        split = _start(config, train.labels, partition)
        state = ActiveLearningState(
            split,
            batch_size=config.batch_size,
            annotation_budget=config.annotation_budget,
        )
        oracle = AnnotationOracle(train.labels)
        rng = acquisition_rng(
            config.seed, config.missing_class, config.strategy, config.purpose
        )
        selector = None
        if config.strategy == "k_center":
            selector = KCenterSelector(
                train.features, state.labeled_indices, state.unlabeled_indices, rng
            )
        initialization = time.perf_counter() - start
        points = []
        prediction = selection = annotation = 0.0
        while True:
            before_fit = time.perf_counter()
            classifier = fit_classifier(
                train.features[state.labeled_indices],
                state.revealed_labels,
                config.classifier,
            )
            before_eval = time.perf_counter()
            accuracy, recall, f1 = _evaluate(classifier, test, config.missing_class)
            evaluation = time.perf_counter() - before_eval
            points.append(
                Checkpoint(
                    round_number=state.completed_rounds,
                    annotations=state.consumed_annotations,
                    labeled_size=len(state.labeled_indices),
                    pool_size=len(state.unlabeled_indices),
                    observed_count=len(classifier.classes_),
                    observed_classes=tuple(classifier.classes_.tolist()),
                    batch_indices=tuple(
                        state.acquired_indices[-state.batch_size :].tolist()
                    ),
                    batch_labels=tuple(
                        state.acquired_labels[-state.batch_size :].tolist()
                    ),
                    acquired_missing_count=int(
                        np.count_nonzero(state.acquired_labels == config.missing_class)
                    ),
                    accuracy=accuracy,
                    missing_recall=recall,
                    macro_f1=f1,
                    iterations=int(classifier.n_iter_[0]),
                    fit_seconds=before_eval - before_fit,
                    pool_prediction_seconds=prediction,
                    acquisition_seconds=selection,
                    annotation_seconds=annotation,
                    evaluation_seconds=evaluation,
                )
            )
            if state.consumed_annotations == config.annotation_budget:
                break
            batch, prediction, selection = _select_batch(
                config.strategy,
                state.unlabeled_indices,
                state.batch_size,
                rng,
                train.features,
                classifier,
                selector,
            )
            before_annotation = time.perf_counter()
            state.acquire(batch, oracle)
            after_annotation = time.perf_counter()
            if selector is not None:
                try:
                    selector.commit(state.labeled_indices, state.unlabeled_indices)
                except ValueError as exc:
                    raise RuntimeError("K-center synchronization failed") from exc
                selection += time.perf_counter() - after_annotation
            annotation = after_annotation - before_annotation

        initial = tuple(split.labeled_indices.tolist())
        revealed = tuple(split.revealed_labels.tolist())
        record = RunRecord(
            schema_version=SCHEMA_VERSION,
            identity=run_identity(config, initial, revealed),
            config=config,
            environment=environment,
            feature_metadata=deepcopy(cache.metadata),
            initial_indices=initial,
            initial_labels=revealed,
            acquired_indices=tuple(state.acquired_indices.tolist()),
            acquired_labels=tuple(state.acquired_labels.tolist()),
            checkpoints=tuple(points),
            discovery=discovery_outcome(
                state.acquired_labels,
                config.missing_class,
                batch_size=config.batch_size,
                annotation_budget=config.annotation_budget,
            ),
            naulc=normalized_aulc(
                [p.annotations for p in points],
                [p.accuracy for p in points],
                config.annotation_budget,
            ),
            initialization_seconds=initialization,
            wall_seconds=time.perf_counter() - start,
        )
        validate_record(record)
        return record
