"""Fixed random-baseline design and exact, independent mathematical audit."""

import math
from dataclasses import dataclass, fields
from fractions import Fraction
from pathlib import Path
from typing import ClassVar

from . import metrics
from .study_config import _settings

_APPROVED = {
    "population_size": 49_820,
    "missing_count": 5_000,
    "batch_size": 5,
    "annotation_budget": 100,
    "production_simulations": 10_000,
    "reference_simulations": 1_000_000,
    "master_seed": 81_007,
    "familywise_alpha": 0.01,
}
PROBABILITY_TOLERANCE = 1e-12
COST_TOLERANCE = 1e-10


@dataclass(frozen=True)
class ValidationConfig:
    """Approved inputs. The fixture flag is never a YAML field."""

    population_size: int
    missing_count: int
    batch_size: int
    annotation_budget: int
    production_simulations: int
    reference_simulations: int
    master_seed: int
    familywise_alpha: float
    synthetic: ClassVar[bool] = False

    def __post_init__(self) -> None:
        for field in fields(self):
            name = field.name
            value = getattr(self, name)
            if type(value) is not type(_APPROVED[name]):
                raise ValueError(f"Incorrect type for {name}")
            if not self.synthetic and value != _APPROVED[name]:
                raise ValueError(f"Unapproved value for {name}")
        if not 1 <= self.missing_count <= self.population_size:
            raise ValueError("Expected at least one target within the population")
        if not 1 <= self.batch_size <= self.annotation_budget <= self.population_size:
            raise ValueError("Invalid batch size, budget or population")
        if self.annotation_budget % self.batch_size:
            raise ValueError("Budget must contain whole batches")
        if min(self.production_simulations, self.reference_simulations) < 1:
            raise ValueError("Expected positive simulation counts")
        if self.master_seed < 0 or not 0 < self.familywise_alpha < 1:
            raise ValueError("Invalid master seed or family-wise alpha")

    @property
    def checkpoints(self) -> range:
        """All completed budgets including the initial point."""
        return range(0, self.annotation_budget + 1, self.batch_size)

    @property
    def test_count(self) -> int:
        """Both methods share a single family excluding budget zero."""
        return 2 * (len(self.checkpoints) - 1)

    @property
    def individual_alpha(self) -> float:
        """Inclusive raw p-value threshold for investigation."""
        return self.familywise_alpha / self.test_count


@dataclass(frozen=True)
class SyntheticConfig(ValidationConfig):
    """Python-only design for small offline fixtures."""

    synthetic = True


def load_validation_config(path: str | Path) -> ValidationConfig:
    """Require the exact approved YAML keys, values and types."""
    return ValidationConfig(**_settings(Path(path), ValidationConfig))


def exact_survival(population_size: int, missing_count: int, draws: int) -> Fraction:
    """Return P(T > draws), including the degenerate no-target case."""
    n, m = population_size, missing_count
    if (
        any(type(value) is not int for value in (n, m, draws))
        or n < 1
        or not 0 <= m <= n
        or not 0 <= draws <= n
    ):
        raise ValueError("Invalid population, target count or draw count")
    if draws > n - m:
        return Fraction(0)
    return Fraction(math.comb(n - m, draws), math.comb(n, draws))


@dataclass(frozen=True)
class ExactReference:
    """Exact survival at integer budgets 0..B and expectations in labels."""

    survival: tuple[Fraction, ...]
    first_position: Fraction
    capped_cost: Fraction

    def discovery(self, budget: int) -> Fraction:
        """Take the complement before rounding to binary64."""
        if type(budget) is not int or not 0 <= budget < len(self.survival):
            raise ValueError("Outside the reference budget")
        return 1 - self.survival[budget]


def exact_reference(config: ValidationConfig) -> ExactReference:
    """Compute from unordered subsets and pre-batch survival only."""
    n, m = config.population_size, config.missing_count
    survival = tuple(
        exact_survival(n, m, b) for b in range(config.annotation_budget + 1)
    )
    q = config.batch_size
    return ExactReference(
        survival, Fraction(n + 1, m + 1), q * sum(survival[:-1:q])
    )


class MathematicalFailure(RuntimeError):
    """Production mathematics violates a deterministic acceptance criterion."""


def audit_math(config: ValidationConfig) -> dict:
    """Compare production probabilities at every draw and the capped mean."""
    ref = exact_reference(config)
    n, m = config.population_size, config.missing_count
    previous = maximum = 0.0
    for b in range(config.annotation_budget + 1):
        p = metrics.random_discovery_probability(n, m, b)
        if not previous <= p <= 1 or (b == 0 and p != 0) or (b > n - m and p != 1):
            raise MathematicalFailure(f"Invalid CDF boundary or ordering at {b}: {p}")
        maximum = max(maximum, abs(p - float(ref.discovery(b))))
        previous = p
    cost = metrics.expected_random_cost(
        n, m, config.annotation_budget, config.batch_size
    )
    error = abs(cost - float(ref.capped_cost))
    if maximum > PROBABILITY_TOLERANCE or not error <= COST_TOLERANCE:
        raise MathematicalFailure(f"Absolute errors: max CDF={maximum}, cost={error}")
    return {
        "probabilities_checked": len(ref.survival),
        "max_absolute_probability_error": maximum,
        "absolute_capped_cost_error": error,
        "expected_first_position": float(ref.first_position),
        "expected_capped_cost": float(ref.capped_cost),
        "survival_at_budget": float(ref.survival[-1]),
    }
