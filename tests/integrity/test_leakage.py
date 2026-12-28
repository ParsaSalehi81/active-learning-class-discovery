"""Matched interventions through real selection, refits and evaluation."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from al_discovery import experiment
from al_discovery.cache import FeatureCache

from .observe import STRATEGIES, Trace, after_split, frozen, observe


def _same_decisions(original: Trace, other: Trace, count: int) -> None:
    assert original.record.config == other.record.config
    assert original.record.identity == other.record.identity
    assert len(original.decisions) == len(other.decisions) == 20
    for i in range(count):
        a, b = original.decisions[i], other.decisions[i]
        assert a.pool == b.pool and a.before == b.before
        assert a.batch == b.batch, f"changed selection at round {i + 1}"
        assert a.after == b.after
        for name in ("probabilities", "distances"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("completed", [0, 5, 10, 19])
def test_hidden_suffix(
    population: FeatureCache, forward: dict[str, Trace],
    strategy: str, completed: int
) -> None:
    reference = forward[strategy]
    view = reference.snapshots[completed]
    original = population.partitions["train"].labels
    changed = original.copy()
    hidden = list(view.eligible)
    changed[hidden] = (changed[hidden] + 1) % 10
    assert np.count_nonzero(original != changed) == 220 - 5 * completed
    assert tuple(changed[list(view.labeled)]) == view.revealed

    altered = after_split(strategy, population, changed)
    _same_decisions(reference, altered, completed + 1)
    prefix = slice(completed + 1)
    assert reference.snapshots[prefix] == altered.snapshots[prefix]
    # Every next reply changes. Stop matching at this annotation.
    start = 5 * completed
    expected = reference.record.acquired_labels[start:start + 5]
    actual = altered.record.acquired_labels[start:start + 5]
    assert actual == tuple((label + 1) % 10 for label in expected)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("field", ["labels", "features"])
def test_held_out_intervention(
    population: FeatureCache, forward: dict[str, Trace],
    strategy: str, field: str
) -> None:
    reference = forward[strategy]
    test = population.partitions["test"]
    if field == "labels":
        modified = replace(test, labels=frozen((test.labels + 1) % 10))
        assert np.all(modified.labels != test.labels)
    else:
        modified = replace(test, features=frozen(-test.features))
        assert not np.array_equal(modified.features, test.features)
    assert np.bincount(modified.labels).tolist() == [10] * 10
    cache = FeatureCache(dict(population.partitions, test=modified), {})
    altered = observe(strategy, cache)
    _same_decisions(reference, altered, 20)
    assert reference.record.discovery == altered.record.discovery
    for a, b in zip(reference.snapshots, altered.snapshots, strict=True):
        assert replace(a, predictions=b.predictions) == b
    different = any(
        a.predictions != b.predictions
        for a, b in zip(reference.snapshots, altered.snapshots, strict=True)
    )
    assert different == (field == "features")
    points = zip(
        reference.record.checkpoints, altered.record.checkpoints, strict=True
    )
    assert any(a.accuracy != b.accuracy for a, b in points)


def test_hidden_channel_detected(
    population: FeatureCache, forward: dict[str, Trace],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = population.partitions["train"].labels
    changed = original.copy()
    pool = list(forward["random"].snapshots[0].eligible)
    changed[pool] = (changed[pool] + 1) % 10
    select = experiment.select_random

    def leak(ids: NDArray, size: int, rng: np.random.Generator) -> NDArray:
        batch = select(ids, size, rng)
        # Test-only unauthorized access changes order, preserving size and RNG.
        return batch[::-1] if changed[ids[0]] != original[ids[0]] else batch

    monkeypatch.setattr(experiment, "select_random", leak)
    altered = after_split("random", population, changed)
    with pytest.raises(AssertionError, match="changed selection at round 1"):
        _same_decisions(forward["random"], altered, 1)
