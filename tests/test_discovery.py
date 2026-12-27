"""First-hit position, retrospective batch cost and right-censoring."""

import numpy as np
import pytest

from al_discovery.discovery import DiscoveryOutcome, discovery_outcome


@pytest.mark.parametrize(
    ("position", "round_number", "cost"),
    [
        (1, 1, 5), (5, 1, 5), (6, 2, 10), (8, 2, 10),
        (10, 2, 10), (11, 3, 15), (96, 20, 100), (100, 20, 100),
    ],
)
def test_completed_hit(position: int, round_number: int, cost: int) -> None:
    labels = np.zeros(100, dtype=int)
    labels[position - 1] = 3
    assert discovery_outcome(labels, 3) == DiscoveryOutcome(
        discovered=True,
        discovery_position=position,
        discovery_round=round_number,
        discovery_cost=cost,
        capped_discovery_cost=cost,
        annotation_budget=100,
        completed=True,
        right_censored=False,
    )


def test_last_hit_and_censoring_have_same_cap() -> None:
    labels = np.zeros(100, dtype=int)
    censored = discovery_outcome(labels, 3)
    assert censored == DiscoveryOutcome(
        discovered=False,
        discovery_position=None,
        discovery_round=None,
        discovery_cost=None,
        capped_discovery_cost=100,
        annotation_budget=100,
        completed=True,
        right_censored=True,
    )
    labels[-1] = 3
    hit = discovery_outcome(labels, 3)
    assert hit.capped_discovery_cost == censored.capped_discovery_cost
    assert hit.discovered and not hit.right_censored


@pytest.mark.parametrize("count", [0, 5, 95])
def test_unfinished_no_hit(count: int) -> None:
    outcome = discovery_outcome(np.zeros(count, dtype=int), 3)
    assert not outcome.completed
    assert not outcome.discovered
    assert not outcome.right_censored
    assert outcome.discovery_position is None
    assert outcome.discovery_round is None
    assert outcome.discovery_cost is None
    assert outcome.capped_discovery_cost is None


def test_first_of_multiple_hits_persists_after_discovery() -> None:
    labels = np.zeros(12, dtype=np.uint8)
    labels[[3, 4, 7, 11]] = 9
    for count in (6, 9, 12):
        outcome = discovery_outcome(
            labels[:count], 9, batch_size=3, annotation_budget=12
        )
        assert outcome.discovered and not outcome.right_censored
        assert outcome.completed is (count == 12)
        assert outcome.discovery_position == 4
        assert outcome.discovery_round == 2
        assert outcome.discovery_cost == outcome.capped_discovery_cost == 6
        assert outcome.annotation_budget == 12


@pytest.mark.parametrize("missing", [-1, 10, True, 3.0, np.bool_(False)])
def test_invalid_missing_class(missing: int) -> None:
    with pytest.raises(ValueError, match="missing_class"):
        discovery_outcome(np.arange(5), missing)


@pytest.mark.parametrize(
    "labels",
    [
        np.arange(5)[:, None], np.arange(5.0), np.zeros(5, dtype=bool),
        np.arange(5) - 1, np.arange(5) + 6, np.arange(6), np.arange(4),
        np.arange(99) % 10, np.arange(105) % 10,
    ],
)
def test_invalid_history(labels: np.ndarray) -> None:
    with pytest.raises(ValueError):
        discovery_outcome(labels, 3)


@pytest.mark.parametrize(
    ("batch", "budget"),
    [
        (0, 100), (-1, 100), (True, 100), (5.0, 100),
        (5, 0), (5, -100), (1, True), (5, 100.0), (5, 91),
    ],
)
def test_invalid_settings(batch: int, budget: int) -> None:
    with pytest.raises(ValueError):
        discovery_outcome(
            np.arange(5), 3, batch_size=batch, annotation_budget=budget
        )
