"""Two independent first-discovery simulations on synthetic populations."""

from dataclasses import dataclass

import numpy as np
from scipy import stats

from . import acquisition, discovery
from .random_validation import ValidationConfig

PRODUCTION_KEY = 1
REFERENCE_KEY = 2


class InvariantFailure(RuntimeError):
    """A simulation violated eligibility, accounting or distribution support."""


@dataclass(frozen=True)
class FirstHits:
    """Counts at one-based positions 1..B, with T > B in a separate bin."""

    counts: tuple[int, ...]
    censored: int

    def validate(self, config: ValidationConfig, simulations: int) -> None:
        """Check total coverage and the last possible target position."""
        last = config.population_size - config.missing_count + 1
        if (
            len(self.counts) != config.annotation_budget
            or any(type(c) is not int or c < 0 for c in (*self.counts, self.censored))
            or sum(self.counts) + self.censored != simulations
            or any(self.counts[last:])
            or (last <= config.annotation_budget and self.censored)
        ):
            raise InvariantFailure("Invalid first-hit counts, support or censoring")


def _rng(seed: int, *key: int) -> np.random.Generator:
    sequence = np.random.SeedSequence(seed, spawn_key=key)
    return np.random.Generator(np.random.PCG64(sequence))


def _production_hit(config: ValidationConfig, replication: int) -> int | None:
    rng = _rng(config.master_seed, PRODUCTION_KEY, replication)
    pool = np.arange(config.population_size, dtype=np.int64)
    labels = []
    q, budget = config.batch_size, config.annotation_budget
    for end in config.checkpoints[1:]:
        pool.setflags(write=False)
        batch = acquisition.select_random(pool, q, rng)
        if (
            not isinstance(batch, np.ndarray)
            or np.ma.isMaskedArray(batch)
            or batch.shape != (q,)
            or batch.dtype.kind not in "iu"
            or len(np.unique(batch)) != q
            or not np.isin(batch, pool).all()
        ):
            raise InvariantFailure(f"Invalid selection at {replication=}, {end=}")

        # Private binary oracle. Only now map the first M original IDs to 1.
        labels.extend((batch < config.missing_count).astype(int).tolist())
        pool = pool[~np.isin(pool, batch)]
        if len(pool) != config.population_size - end:
            raise InvariantFailure(f"Invalid remaining pool at {replication=}, {end=}")

        found = 1 in labels
        position = labels.index(1) + 1 if found else None
        # The first revealing batch ends here because we stop at that batch.
        expected = discovery.DiscoveryOutcome(
            discovered=found,
            discovery_position=position,
            discovery_round=end // q if found else None,
            discovery_cost=end if found else None,
            capped_discovery_cost=end if found or end == budget else None,
            annotation_budget=budget,
            completed=end == budget,
            right_censored=not found and end == budget,
        )
        actual = discovery.discovery_outcome(
            np.asarray(labels), 1, batch_size=q, annotation_budget=budget
        )
        if actual != expected:
            raise InvariantFailure(
                f"Accounting mismatch at {replication=}, {end=}: {actual} vs {expected}"
            )
        if found:
            return position
    return None


def simulate_production(config: ValidationConfig) -> FirstHits:
    """Call the reviewed selector on a fresh pool and stream per replication."""
    counts = [0] * config.annotation_budget
    censored = 0
    for replication in range(config.production_simulations):
        position = _production_hit(config, replication)
        if position is None:
            censored += 1
        else:
            counts[position - 1] += 1
    return FirstHits(tuple(counts), censored)


def simulate_reference(config: ValidationConfig) -> FirstHits:
    """Draw non-target counts before target one, then censor one-based T."""
    non_targets = config.population_size - config.missing_count
    before = stats.nhypergeom.rvs(
        M=config.population_size,
        n=non_targets,
        r=1,
        size=config.reference_simulations,
        random_state=_rng(config.master_seed, REFERENCE_KEY),
    )
    if (
        before.shape != (config.reference_simulations,)
        or before.dtype.kind not in "iu"
        or np.any(before < 0)
        or np.any(before > non_targets)
    ):
        raise InvariantFailure("Invalid negative hypergeometric sample")
    positions = before + 1
    discovered = positions <= config.annotation_budget
    counts = np.bincount(positions[discovered], minlength=config.annotation_budget + 1)
    return FirstHits(tuple(counts[1:].tolist()), int(np.count_nonzero(~discovered)))
