"""Evaluator-only first-hit accounting over complete acquisition batches."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .sampling import _class_id, _validate_labels
from .state import _batch_settings


@dataclass(frozen=True)
class DiscoveryOutcome:
    """One-based hit and completed-batch cost, excluding initial labels.

    A hit is observable before the run finishes. Without a hit, the capped
    cost remains unknown until the full budget establishes right-censoring.
    """

    discovered: bool
    discovery_position: int | None
    discovery_round: int | None
    discovery_cost: int | None
    capped_discovery_cost: int | None
    annotation_budget: int
    completed: bool
    right_censored: bool


def discovery_outcome(
    acquired_labels: NDArray,
    missing_class: int,
    *,
    batch_size: int = 5,
    annotation_budget: int = 100,
) -> DiscoveryOutcome:
    """Summarize ordered acquired labels (A,) at any completed checkpoint."""
    missing_class = _class_id(missing_class)
    batch_size, annotation_budget = _batch_settings(
        batch_size, annotation_budget
    )
    _validate_labels(acquired_labels)
    count = len(acquired_labels)
    if count > annotation_budget or count % batch_size:
        raise ValueError("Expected complete batches within budget")

    completed = count == annotation_budget
    hits = np.flatnonzero(acquired_labels == missing_class)
    if hits.size:
        position = int(hits[0]) + 1
        round_number = (position - 1) // batch_size + 1
        cost = round_number * batch_size
        return DiscoveryOutcome(
            discovered=True,
            discovery_position=position,
            discovery_round=round_number,
            discovery_cost=cost,
            capped_discovery_cost=cost,
            annotation_budget=annotation_budget,
            completed=completed,
            right_censored=False,
        )

    return DiscoveryOutcome(
        discovered=False,
        discovery_position=None,
        discovery_round=None,
        discovery_cost=None,
        capped_discovery_cost=annotation_budget if completed else None,
        annotation_budget=annotation_budget,
        completed=completed,
        right_censored=completed,
    )
