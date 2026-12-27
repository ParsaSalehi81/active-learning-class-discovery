"""Offline end-to-end runs, information boundaries and technical failures."""

import ctypes
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import yaml
from threadpoolctl import threadpool_info

from al_discovery import experiment
from al_discovery.cache import FeatureCache, load_cache, save_cache
from al_discovery.classifier import load_classifier_config
from al_discovery.experiment import run_experiment
from al_discovery.features import Embeddings
from al_discovery.records import RunRecord, validate_record
from al_discovery.run_config import RunConfig, load_run_config
from al_discovery.sampling import initial_partition

ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ("random", "least_confidence", "margin", "entropy", "k_center")
SHA = "abcdef01" * 5  # Fixture only.


def rows(n: int, seed: int) -> Embeddings:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 512), dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    ids = np.arange(n, dtype=np.int64)
    labels = ids % 10
    for array in (x, ids, labels):
        array.flags.writeable = False
    return Embeddings(x, labels, ids)


@pytest.fixture
def cache() -> FeatureCache:
    return FeatureCache({"train": rows(30, 11), "test": rows(20, 17)}, {})


@pytest.fixture
def config() -> RunConfig:
    return RunConfig(
        "random",
        3,
        81,
        load_classifier_config(ROOT / "configs/classifier.yaml"),
        initial_samples_per_class=1,
        train_size=30,
        test_size=20,
        annotation_budget=20,
        synthetic=True,
    )


def test_full_size_synthetic_cache_and_production_settings(tmp_path: Path) -> None:
    # Broadcast one unit vector for a cheap full-size cache with real file digests.
    partitions = {}
    for split, size in (("train", 50_000), ("test", 10_000)):
        ids = np.arange(size, dtype=np.int64)
        x = np.broadcast_to(np.eye(1, 512, dtype=np.float32), (size, 512))
        partitions[split] = Embeddings(x, ids % 10, ids)
    save_cache(
        tmp_path,
        partitions,
        batch_size=128,
        num_workers=0,
        device=torch.device("cpu"),
        source_commit=SHA,
    )
    cache = load_cache(tmp_path)
    config = load_run_config(
        ROOT / "configs/single_run.yaml",
        source_commit="a" * 40,
        feature_metadata=cache.metadata,
    )
    assert (config.strategy, config.missing_class, config.seed) == ("random", 3, 81)
    assert not config.synthetic
    with patch.object(
        experiment, "fit_classifier", wraps=experiment.fit_classifier
    ) as fit:
        result = run_experiment(config, cache)
    assert fit.call_count == len(result.checkpoints) == 21
    assert len(result.initial_indices) == 180
    assert len(set(result.acquired_indices)) == 100
    for step, point in enumerate(result.checkpoints):
        assert (point.labeled_size, point.pool_size) == (
            180 + 5 * step,
            49820 - 5 * step,
        )
    assert result.checkpoints[-1].round_number == 20
    assert result.feature_metadata["provenance"]["source_commit"] == SHA
    assert result.config.source_commit == "a" * 40
    assert RunRecord.from_json(result.to_json()) == result
    data = json.loads(result.to_json())
    data["feature_metadata"]["provenance"]["num_workers"] = 2
    with pytest.raises(ValueError, match="manifest"):
        RunRecord.from_json(json.dumps(data))
    for changes in (
        {"source_commit": None},
        {"feature_manifest_sha256": None},
        {"train_size": 49999},
        {"test_size": 20},
        {"batch_size": 1},
        {"initial_samples_per_class": 19},
        {"annotation_budget": 10},
    ):
        with pytest.raises(ValueError):
            replace(config, **changes)
    with pytest.raises(ValueError):
        run_experiment(config, FeatureCache(partitions, {}))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("strategy", "other"),
        ("strategy", ["random"]),
        ("missing_class", 10),
        ("missing_class", -1),
        ("missing_class", True),
        ("seed", -1),
        ("seed", 3.0),
        ("seed", False),
        ("initial_samples_per_class", 0),
        ("batch_size", False),
        ("annotation_budget", 0),
        ("annotation_budget", 7),
        ("annotation_budget", 25),
        ("test_size", True),
        ("synthetic", 1),
        ("classifier", {}),
    ],
)
def test_bad_settings(config: RunConfig, key: str, value: object) -> None:
    with pytest.raises(ValueError):
        replace(config, **{key: value})


@pytest.mark.parametrize(
    "contents", ["[", "null", "[]", "strategy: random", "synthetic: true"]
)
def test_bad_yaml(tmp_path: Path, contents: str) -> None:
    path = tmp_path / "run.yaml"
    path.write_text(contents, "utf-8")
    with pytest.raises(ValueError):
        load_run_config(path, source_commit=SHA, feature_metadata={})


def test_yaml_rejects_overrides_and_uses_classifier_loader(tmp_path: Path) -> None:
    settings = yaml.safe_load((ROOT / "configs/single_run.yaml").read_text())
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(dict(settings, synthetic=True)))
    with pytest.raises(ValueError, match="keys"):
        load_run_config(path, source_commit=SHA, feature_metadata={})
    path.write_text(yaml.safe_dump(settings))
    classifier = yaml.safe_load((ROOT / "configs/classifier.yaml").read_text())
    (tmp_path / "classifier.yaml").write_text(yaml.safe_dump(dict(classifier, C=2.0)))
    with pytest.raises(ValueError, match="Unsupported C"):
        load_run_config(path, source_commit=SHA, feature_metadata={})


def without_times(result: RunRecord) -> dict:
    data = asdict(result)
    for entry in [data, *data["checkpoints"]]:
        for key in list(entry):
            if key.endswith("_seconds"):
                del entry[key]
    return data


def test_paired_starts_and_reverse_execution(
    cache: FeatureCache, config: RunConfig
) -> None:
    before = [
        a.copy() for part in cache.partitions.values() for a in vars(part).values()
    ]
    train = cache.partitions["train"]
    split = initial_partition(train.labels, 3, 81, initial_samples_per_class=1)
    results = {}
    for name in STRATEGIES:
        result = run_experiment(replace(config, strategy=name), cache, partition=split)
        validate_record(result)
        assert RunRecord.from_json(result.to_json()) == result
        results[name] = result
        np.testing.assert_array_equal(result.initial_indices, split.labeled_indices)
        np.testing.assert_array_equal(result.initial_labels, split.revealed_labels)
        assert result.discovery.discovered and result.discovery.completed
        assert len(result.checkpoints) == 5
        assert len(set(result.acquired_indices)) == 20
        assert not set(result.initial_indices).intersection(result.acquired_indices)
        np.testing.assert_array_equal(
            train.labels[list(result.acquired_indices)], result.acquired_labels
        )
        for step, point in enumerate(result.checkpoints):
            assert point.annotations == step * 5
            assert len(point.batch_labels) == (5 if step else 0)
            assert point.labeled_size + point.pool_size == 30
            assert point.observed_count == (
                10 if step >= result.discovery.discovery_round else 9
            )
            if name in ("random", "k_center"):
                assert point.pool_prediction_seconds == 0.0
        first = result.checkpoints[0]
        reference = results["random"].checkpoints[0]
        assert first.accuracy == pytest.approx(reference.accuracy)
        assert first.macro_f1 == pytest.approx(reference.macro_f1)
        assert first.missing_recall == reference.missing_recall == 0
    assert len({r.identity.split_id for r in results.values()}) == 1
    assert len({r.identity.run_id for r in results.values()}) == 5
    assert any(r.discovery.discovery_round < 4 for r in results.values())
    for name in reversed(STRATEGIES):
        repeated = run_experiment(replace(config, strategy=name), cache)
        assert without_times(repeated) == without_times(results[name])
    for old, current in zip(
        before, [a for p in cache.partitions.values() for a in vars(p).values()]
    ):
        np.testing.assert_array_equal(old, current)
        assert not current.flags.writeable


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_selection_interfaces_and_lifetimes(
    cache: FeatureCache,
    config: RunConfig,
    strategy: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train, test = cache.partitions.values()
    calls = {}
    for name in (
        "acquisition_rng",
        "fit_classifier",
        "predict_labels",
        "predict_probabilities",
        "select_uncertainty",
        "select_random",
    ):
        spy = Mock(side_effect=getattr(experiment, name))
        monkeypatch.setattr(experiment, name, spy)
        calls[name] = spy

    geometries = []
    real_selector = experiment.KCenterSelector

    def track_selector(*args: object) -> Mock:
        geometry = Mock(wraps=real_selector(*args))
        geometries.append((args, geometry))
        return geometry

    monkeypatch.setattr(experiment, "KCenterSelector", track_selector)
    result = run_experiment(replace(config, strategy=strategy), cache)
    calls["acquisition_rng"].assert_called_once_with(
        81, 3, strategy, result.config.purpose
    )
    assert calls["predict_labels"].call_count == calls["fit_classifier"].call_count == 5
    uncertain = strategy not in ("random", "k_center")
    assert calls["predict_probabilities"].call_count == (4 if uncertain else 0)
    assert calls["select_uncertainty"].call_count == (4 if uncertain else 0)
    assert calls["select_random"].call_count == (4 if strategy == "random" else 0)
    labeled = list(result.initial_indices)
    pool = np.setdiff1d(train.indices, labeled)
    assert len(geometries) == int(strategy == "k_center")
    if geometries:
        (x, centers, eligible, rng), geometry = geometries[0]
        assert x is train.features and isinstance(rng, np.random.Generator)
        np.testing.assert_array_equal(centers, labeled)
        np.testing.assert_array_equal(eligible, pool)
        assert geometry.propose.call_count == geometry.commit.call_count == 4
    models, generators = [], []
    for step, point in enumerate(result.checkpoints):
        model, evaluation = calls["predict_labels"].call_args_list[step].args
        assert evaluation is test.features
        models.append(model)
        x, y, settings = calls["fit_classifier"].call_args_list[step].args
        assert settings == config.classifier
        np.testing.assert_array_equal(x, train.features[labeled])
        np.testing.assert_array_equal(y, train.labels[labeled])
        if step == 4:
            break
        if uncertain:
            fitted, rows = calls["predict_probabilities"].call_args_list[step].args
            assert fitted is model
            np.testing.assert_array_equal(rows, train.features[pool])
            eligible, probs, size, name, rng = (
                calls["select_uncertainty"].call_args_list[step].args
            )
            assert name == strategy
            assert probs.shape == (len(pool), point.observed_count)
            assert probs.dtype == np.float64
            np.testing.assert_allclose(probs, model.predict_proba(rows), atol=1e-14)
        elif strategy == "random":
            eligible, size, rng = calls["select_random"].call_args_list[step].args
        else:
            eligible, size = geometry.propose.call_args_list[step].args
        assert size == 5
        generators.append(rng)
        np.testing.assert_array_equal(eligible, pool)
        labeled.extend(result.checkpoints[step + 1].batch_indices)
        pool = np.setdiff1d(train.indices, labeled)
        if geometries:
            actual, remaining = geometry.commit.call_args_list[step].args
            np.testing.assert_array_equal(actual, labeled)
            np.testing.assert_array_equal(remaining, pool)
    assert len(set(models)) == 5
    assert len(set(generators)) == 1


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_held_out_isolation(
    cache: FeatureCache, config: RunConfig, strategy: str
) -> None:
    config = replace(config, strategy=strategy, annotation_budget=10)
    original = run_experiment(config, cache)
    test = cache.partitions["test"]
    for changed in (
        replace(test, labels=(test.labels + 3) % 10),
        replace(test, features=-test.features),
    ):
        altered = FeatureCache(dict(cache.partitions, test=changed), {})
        result = run_experiment(config, altered)
        assert result.acquired_indices == original.acquired_indices


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_hidden_labels_after_initialization(
    cache: FeatureCache,
    config: RunConfig,
    strategy: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = replace(config, strategy=strategy, annotation_budget=10)
    train = cache.partitions["train"]
    split = initial_partition(train.labels, 3, 81, initial_samples_per_class=1)
    original = run_experiment(config, cache, partition=split)
    # Intervene only at oracle construction, after verification of the same
    # seeded partition. Change every label still hidden after the first batch.
    changed = train.labels.copy()
    hidden = np.setdiff1d(split.unlabeled_indices, original.acquired_indices[:5])
    altered = FeatureCache(
        dict(cache.partitions, train=replace(train, labels=changed)), {}
    )
    real_oracle = experiment.AnnotationOracle
    queries = Mock()

    def intervene(labels: np.ndarray) -> Mock:
        assert labels is changed
        changed[hidden] = (changed[hidden] + 1) % 10
        queries.query.side_effect = real_oracle(labels).query
        return queries

    monkeypatch.setattr(experiment, "AnnotationOracle", intervene)
    result = run_experiment(config, altered, partition=split)
    assert result.acquired_indices == original.acquired_indices
    assert result.acquired_labels[5:] != original.acquired_labels[5:]
    assert queries.query.call_count == 2
    for call, point in zip(queries.query.call_args_list, result.checkpoints[1:]):
        np.testing.assert_array_equal(call.args[0], point.batch_indices)


def test_completed_miss(config: RunConfig, cache: FeatureCache) -> None:
    config = replace(config, batch_size=1, annotation_budget=1)
    result = run_experiment(config, cache)
    assert result.discovery.right_censored
    assert result.discovery.completed and not result.discovery.discovered
    assert (
        result.discovery.discovery_position is result.discovery.discovery_cost is None
    )
    assert result.discovery.capped_discovery_cost == 1
    assert RunRecord.from_json(result.to_json()) == result


@pytest.mark.parametrize(
    "change", [{"seed": 42}, {"missing_class": 0}, {"initial_samples_per_class": 2}]
)
def test_mismatched_partition(
    cache: FeatureCache, config: RunConfig, change: dict
) -> None:
    settings = {"seed": 81, "missing_class": 3, "initial_samples_per_class": 1}
    split = initial_partition(
        cache.partitions["train"].labels, **{**settings, **change}
    )
    with pytest.raises(ValueError, match="seeded split"):
        run_experiment(config, cache, partition=split)


def test_bad_cache_input(cache: FeatureCache, config: RunConfig) -> None:
    train = cache.partitions["train"]
    for invalid in (
        replace(train, indices=train.indices[::-1]),
        replace(train, features=train.features.astype(np.float64)),
        replace(train, features=train.features * 0),
    ):
        with pytest.raises(ValueError):
            run_experiment(
                config, FeatureCache(dict(cache.partitions, train=invalid), {})
            )


def test_fit_failure_and_thread_restoration(
    cache: FeatureCache, config: RunConfig
) -> None:
    def threads() -> list[int]:
        counts = [
            p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"
        ]
        if platform.system() == "Darwin":
            lib = ctypes.CDLL(
                "/System/Library/Frameworks/Accelerate.framework/Accelerate"
            )
            if hasattr(lib, "BLASGetThreading"):
                counts.append(lib.BLASGetThreading())
        return counts

    before = threads()

    def fail_fit(*args: object) -> None:
        assert set(threads()) == {1}
        raise RuntimeError("fit failed")

    with (
        patch.object(experiment, "fit_classifier", fail_fit),
        pytest.raises(RuntimeError, match="fit failed"),
    ):
        run_experiment(config, cache)
    assert threads() == before


def test_bad_probabilities(cache: FeatureCache, config: RunConfig) -> None:
    with (
        patch.object(
            experiment, "predict_probabilities", return_value=np.full((21, 9), np.nan)
        ),
        pytest.raises(ValueError, match="probabilities"),
    ):
        run_experiment(replace(config, strategy="margin"), cache)


def test_oracle_failure_skips_commit(cache: FeatureCache, config: RunConfig) -> None:
    with (
        patch.object(
            experiment.AnnotationOracle, "query", side_effect=RuntimeError("oracle")
        ),
        patch.object(experiment.KCenterSelector, "commit") as commit,
        pytest.raises(RuntimeError, match="oracle"),
    ):
        run_experiment(replace(config, strategy="k_center"), cache)
    commit.assert_not_called()


def test_k_center_sync_failure(cache: FeatureCache, config: RunConfig) -> None:
    with (
        patch.object(
            experiment.KCenterSelector, "commit", side_effect=ValueError("mismatch")
        ),
        patch.object(
            experiment, "fit_classifier", wraps=experiment.fit_classifier
        ) as fit,
        pytest.raises(RuntimeError, match="synchronization"),
    ):
        run_experiment(replace(config, strategy="k_center"), cache)
    assert fit.call_count == 1


@pytest.mark.parametrize(
    ("strategy", "prediction", "selection"),
    [
        ("random", 0, 1),
        ("entropy", 1, 1),
        ("k_center", 0, 2),
    ],
)
def test_component_boundaries(
    cache: FeatureCache,
    config: RunConfig,
    strategy: str,
    prediction: int,
    selection: int,
) -> None:
    # Each timed interval takes one tick, including the separate geometry commit.
    clock = Mock()
    clock.perf_counter.side_effect = range(100)
    with patch.object(experiment, "time", clock):
        result = run_experiment(
            replace(config, strategy=strategy, annotation_budget=5), cache
        )
    start, end = result.checkpoints
    assert result.initialization_seconds == 1
    assert (
        start.annotation_seconds
        == start.acquisition_seconds
        == start.pool_prediction_seconds
        == 0
    )
    assert start.fit_seconds == end.fit_seconds == 1
    assert start.evaluation_seconds == end.evaluation_seconds == 1
    assert end.pool_prediction_seconds == prediction
    assert end.acquisition_seconds == selection
    assert end.annotation_seconds == 1
    assert result.wall_seconds == clock.perf_counter.call_count - 1
