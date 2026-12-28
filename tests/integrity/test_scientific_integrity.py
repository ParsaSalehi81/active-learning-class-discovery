"""Full-budget fairness, event order, reproducibility and probe sensitivity."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from al_discovery.cache import FeatureCache
from al_discovery.records import RunRecord

from .observe import (
    STRATEGIES,
    Trace,
    check_batch,
    check_fit,
    check_mapping,
    observe,
)


def _science(record: RunRecord) -> dict:
    data = asdict(record)
    for row in (data, *data["checkpoints"]):
        for key in list(row):
            if key.endswith("_seconds"):
                del row[key]
    return data


def test_paired_runs(
    population: FeatureCache, forward: dict[str, Trace]
) -> None:
    train, test = population.partitions["train"], population.partitions["test"]
    assert train is not test
    for name in ("indices", "features", "labels"):
        left, right = getattr(train, name), getattr(test, name)
        assert not np.shares_memory(left, right)
        assert not left.flags.writeable and not right.flags.writeable
    rows_seen = {row.tobytes() for p in (train, test) for row in p.features}
    assert len(rows_seen) == 500
    for rows, count in ((train, 40), (test, 10)):
        assert np.bincount(rows.labels).tolist() == [count] * 10
        assert rows.features.shape == (count * 10, 512)
        assert rows.features.dtype == np.float32
        np.testing.assert_allclose(
            np.linalg.norm(rows.features, axis=1), 1, atol=1e-5, rtol=0
        )

    reference = forward["random"]
    first = reference.snapshots[0]
    assert set(first.classes) == set(range(10)) - {3}
    assert any(label > 3 for label in first.predictions)
    for name in STRATEGIES:
        trace = forward[name]
        assert trace.snapshots[0] == first
        record = trace.record
        assert record.identity.split_id == reference.record.identity.split_id
        assert record.config == replace(reference.record.config, strategy=name)
        assert record.environment == reference.record.environment
        assert _science(record)["checkpoints"][0] == (
            _science(reference.record)["checkpoints"][0]
        )
        budgets = [p.annotations for p in record.checkpoints]
        assert budgets == list(range(0, 101, 5))
        assert record.discovery.completed
        assert {len(s.classes) for s in trace.snapshots} == {9, 10}
        assert len(trace.snapshots[-1].labeled) == 280
        assert len(trace.snapshots[-1].eligible) == 120


def test_reverse_replay(
    population: FeatureCache, forward: dict[str, Trace]
) -> None:
    owners: set[object] = set()
    for name in reversed(STRATEGIES):
        repeat = observe(name, population, owners=owners)
        original = forward[name]
        assert _science(repeat.record) == _science(original.record)
        assert repeat.snapshots == original.snapshots
        for a, b in zip(repeat.decisions, original.decisions, strict=True):
            assert (a.before, a.after) == (b.before, b.after)


def test_probe_negative_controls(
    population: FeatureCache, forward: dict[str, Trace]
) -> None:
    first = forward["random"].snapshots[0]
    with pytest.raises(AssertionError, match="ineligible"):
        check_batch((first.labeled[0], *first.eligible[:4]), first.eligible)
    train = population.partitions["train"]
    x = train.features[list(first.labeled)]
    y = np.array(first.revealed)
    with pytest.raises(AssertionError, match="fit labels"):
        check_fit(train, first.labeled, first.revealed, x, np.roll(y, 1))
    held_out = population.partitions["test"].features[0]
    for extra in (train.features[first.eligible[0]], held_out):
        x[-1] = extra
        with pytest.raises(AssertionError, match="fit rows"):
            check_fit(train, first.labeled, first.revealed, x, y)
    # Column 3 is original class 4 at this checkpoint.
    with pytest.raises(AssertionError, match="class mapping"):
        check_mapping(first.classes, np.eye(9)[[3]], (3,))
