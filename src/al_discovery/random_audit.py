"""Reconstruct completed-batch outcomes and exact tests from first-hit counts."""

import math
from dataclasses import dataclass

from scipy import stats

from .random_simulation import FirstHits, InvariantFailure
from .random_validation import ValidationConfig, exact_reference


@dataclass(frozen=True)
class Checkpoint:
    """One method and budget. Budget zero has no stochastic test."""

    method: str
    budget: int
    simulations: int
    round_number: int
    new_discoveries: int
    discoveries: int
    survivors: int
    empirical_discovery: float
    theoretical_discovery: float
    empirical_survival: float
    theoretical_survival: float
    signed_difference: float
    absolute_difference: float
    probability_mcse: float
    raw_p: float | None
    adjusted_p: float | None
    status: str


@dataclass(frozen=True)
class MethodResult:
    """Compact evidence including all misses, with costs in annotations."""

    hits: FirstHits
    curve: tuple[Checkpoint, ...]
    simulations: int
    mean_capped_cost: float
    capped_cost_sd: float | None
    capped_cost_mcse: float | None
    expected_capped_cost: float
    mean_cost_difference: float
    unsuccessful_count: int
    unsuccessful_rate: float
    expected_unsuccessful_count: float
    max_absolute_difference: float
    status: str


def audit_method(
    config: ValidationConfig, method: str, hits: FirstHits
) -> MethodResult:
    """Apply one shared Bonferroni family across both methods' nonzero budgets."""
    n = {
        "production": config.production_simulations,
        "reference": config.reference_simulations,
    }[method]
    hits.validate(config, n)
    ref = exact_reference(config)
    curve = []
    cost_sum = squared_sum = 0
    k = 0
    for round_number, b in enumerate(config.checkpoints):
        # All hits in round b/q have observed and capped cost b. Censored
        # observations have no round or observed cost and enter only at B.
        in_round = sum(hits.counts[b - config.batch_size : b]) if b else 0
        k += in_round
        charged = in_round + (hits.censored if b == config.annotation_budget else 0)
        cost_sum += charged * b
        squared_sum += charged * b**2

        survivors = sum(hits.counts[b:]) + hits.censored
        p = float(ref.discovery(b))
        survival = float(ref.survival[b])
        difference = k / n - p
        raw = adjusted = None
        status = "deterministic"
        if b:
            raw = float(stats.binomtest(k, n, p, alternative="two-sided").pvalue)
            if not 0 <= raw <= 1:
                raise InvariantFailure(f"Invalid p-value for {method} at {b}")
            adjusted = min(1.0, raw * config.test_count)
            status = "review" if raw <= config.individual_alpha else "consistent"
        curve.append(
            Checkpoint(
                method=method,
                budget=b,
                simulations=n,
                round_number=round_number,
                new_discoveries=in_round,
                discoveries=k,
                survivors=survivors,
                empirical_discovery=k / n,
                theoretical_discovery=p,
                empirical_survival=survivors / n,
                theoretical_survival=survival,
                signed_difference=difference,
                absolute_difference=abs(difference),
                probability_mcse=math.sqrt(p * survival / n),
                raw_p=raw,
                adjusted_p=adjusted,
                status=status,
            )
        )

    # Exact integer numerator of the sample variance avoids cancellation.
    mean = cost_sum / n
    sd = (
        math.sqrt((n * squared_sum - cost_sum**2) / (n * (n - 1)))
        if n > 1 else None
    )
    review = any(row.status == "review" for row in curve)
    return MethodResult(
        hits=hits,
        curve=tuple(curve),
        simulations=n,
        mean_capped_cost=mean,
        capped_cost_sd=sd,
        capped_cost_mcse=sd / math.sqrt(n) if sd is not None else None,
        expected_capped_cost=float(ref.capped_cost),
        mean_cost_difference=mean - float(ref.capped_cost),
        unsuccessful_count=hits.censored,
        unsuccessful_rate=hits.censored / n,
        expected_unsuccessful_count=float(n * ref.survival[-1]),
        max_absolute_difference=max(row.absolute_difference for row in curve),
        status="review" if review else "consistent",
    )
