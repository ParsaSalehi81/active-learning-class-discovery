"""Independent oracles for the mathematics, streams and two simulation paths."""

import math
from dataclasses import asdict, replace
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import yaml
from scipy import stats

from al_discovery import acquisition, discovery, metrics
from al_discovery.random_audit import audit_method
from al_discovery.random_simulation import (
    FirstHits,
    InvariantFailure,
    simulate_production,
    simulate_reference,
)
from al_discovery.random_validation import (
    MathematicalFailure,
    SyntheticConfig,
    audit_math,
    exact_reference,
    exact_survival,
    load_validation_config,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs/random_validation.yaml"
FORMAL = load_validation_config(CONFIG)
SMALL = SyntheticConfig(10, 2, 2, 6, 45, 45, 81007, 0.01)


def test_locked_design() -> None:
    assert asdict(FORMAL) == dict(
        population_size=49820, missing_count=5000, batch_size=5,
        annotation_budget=100, production_simulations=10000,
        reference_simulations=1000000, master_seed=81007, familywise_alpha=0.01,
    )
    assert not FORMAL.synthetic
    assert list(FORMAL.checkpoints) == list(range(0, 101, 5))
    assert FORMAL.test_count == 40
    assert FORMAL.individual_alpha == 0.00025


@pytest.mark.parametrize("name", asdict(FORMAL))
def test_no_yaml_overrides_or_coercions(tmp_path: Path, name: str) -> None:
    path = tmp_path / "settings.yaml"
    settings = asdict(FORMAL)
    value = settings.pop(name)
    wrong_type = float(value) if type(value) is int else 1
    for bad in [None, True, str(value), value + 1, [value], wrong_type]:
        path.write_text(yaml.safe_dump(settings | {name: bad}))
        with pytest.raises(ValueError):
            load_validation_config(path)
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError):
        load_validation_config(path)


@pytest.mark.parametrize("extra", [
    "master_seed: 81007", "synthetic: true", "unexpected: null", "---\n{}",
    "bad: [", "1: 2", "<<: {batch_size: 5}",
])
def test_strict_yaml(tmp_path: Path, extra: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(CONFIG.read_text() + extra)
    with pytest.raises(ValueError):
        load_validation_config(path)


@pytest.mark.parametrize("change", [
    {"missing_count": -1}, {"missing_count": 0}, {"missing_count": 11},
    {"population_size": 0}, {"population_size": 4}, {"batch_size": 0},
    {"annotation_budget": 5}, {"annotation_budget": 0}, {"batch_size": True},
    {"production_simulations": -1}, {"reference_simulations": 0},
    {"reference_simulations": -1}, {"master_seed": -1},
    {"familywise_alpha": 1.0}, {"familywise_alpha": 0.0},
    {"familywise_alpha": math.nan}, {"familywise_alpha": math.inf},
])
def test_fixture_validity(change: dict) -> None:
    with pytest.raises(ValueError):
        replace(SMALL, **change)


def test_exact_production_values_and_full_audit() -> None:
    ref = exact_reference(FORMAL)
    assert float(ref.first_position) == 9.962207558488302
    assert float(ref.capped_cost) == 12.172404870974397
    expected = {
        0: 0.0, 5: 0.41070749211885266, 10: 0.6527537833199172,
        15: 0.7953933220468989, 20: 0.8794470732066528, 25: 0.9289749772923923,
        30: 0.9581572069288229, 50: 0.9949625084171563, 100: 0.9999747656357434,
    }
    for b, value in expected.items():
        assert float(ref.discovery(b)) == pytest.approx(value, abs=1e-16, rel=0)
    miss = ref.survival[-1]
    assert float(miss) == pytest.approx(0.00002523436425659, abs=1e-19, rel=0)
    assert float(10000 * miss) == pytest.approx(0.2523436426, abs=5e-11, rel=0)
    assert float(1000000 * miss) == pytest.approx(25.2343642566, abs=5e-11, rel=0)
    with patch.object(
        metrics, "random_discovery_probability",
        wraps=metrics.random_discovery_probability,
    ) as probability:
        result = audit_math(FORMAL)
    assert [c.args for c in probability.call_args_list] == [
        (49820, 5000, b) for b in range(101)
    ]
    assert result["max_absolute_probability_error"] <= 1e-12
    assert result["absolute_capped_cost_error"] <= 1e-10


def test_all_45_placements_and_distribution_parameterization() -> None:
    first = [a for a, _ in combinations(range(1, 11), 2)]
    assert len(first) == 45
    with (
        patch.object(
            metrics, "random_discovery_probability", side_effect=AssertionError
        ),
        patch.object(metrics, "expected_random_cost", side_effect=AssertionError),
    ):
        ref = exact_reference(SMALL)
    for b in range(7):
        assert Fraction(sum(t > b for t in first), 45) == ref.survival[b]
    assert ref.survival[::2] == tuple(Fraction(i, 45) for i in [45, 28, 15, 6])
    assert [ref.discovery(b) for b in (2, 4, 6)] == [
        Fraction(i, 45) for i in [17, 30, 39]
    ]
    assert Fraction(sum(first), 45) == ref.first_position == Fraction(11, 3)
    costs = [min(6, t + t % 2) for t in first]
    assert Fraction(sum(costs), 45) == ref.capped_cost == Fraction(176, 45)
    for t in range(1, 10):
        assert stats.nhypergeom.pmf(t - 1, M=10, n=8, r=1) == pytest.approx(
            first.count(t) / 45, abs=1e-14, rel=0
        )
    with patch.object(stats.nhypergeom, "rvs", return_value=np.array(first) - 1):
        hits = simulate_reference(SMALL)
    assert hits == FirstHits((9, 8, 7, 6, 5, 4), 6)
    result = audit_method(SMALL, "reference", hits)
    assert result.status == "consistent"
    assert result.mean_capped_cost == 176 / 45
    assert result.capped_cost_sd == pytest.approx(np.std(costs, ddof=1))
    expected_se = np.std(costs, ddof=1) / math.sqrt(45)
    assert result.capped_cost_mcse == pytest.approx(expected_se)
    assert result.max_absolute_difference == 0


@pytest.mark.parametrize("size", [1, 2, 7, 12])
def test_population_boundaries(size: int) -> None:
    assert exact_survival(size, 0, size) == 1
    for m in range(1, size + 1):
        config = replace(
            SMALL, population_size=size, missing_count=m,
            annotation_budget=size, batch_size=1,
        )
        ref = exact_reference(config)
        assert ref.first_position == ref.capped_cost
        assert ref.survival[0] == 1 and ref.survival[size - m + 1] == 0
        assert all(a >= b for a, b in zip(ref.survival, ref.survival[1:]))
        audit_math(config)


@pytest.mark.parametrize("args", [(1, 2, 0), (0, 0, 0), (3, 0, -1), (2, True, 1),
                                  (3, 2, 4), (3, -1, 1), (3.0, 1, 1)])
def test_invalid_survival(args: tuple) -> None:
    with pytest.raises(ValueError):
        exact_survival(*args)


@pytest.mark.parametrize("value", [math.nan, -1, 0.0, 0.99])
def test_mathematical_failure(value: float) -> None:
    with patch.object(metrics, "random_discovery_probability", return_value=value):
        with pytest.raises(MathematicalFailure):
            audit_math(SMALL)
    with patch.object(metrics, "expected_random_cost", return_value=value):
        with pytest.raises(MathematicalFailure):
            audit_math(SMALL)


def test_audit_rejects_nonmonotone_cdf_within_error_tolerance() -> None:
    config = replace(
        SMALL, population_size=1000, missing_count=990, annotation_budget=10
    )
    ref = exact_reference(config)
    values = [float(ref.discovery(i)) for i in range(11)]
    assert values[8] == 1 and ref.survival[8] > 0
    values[9] = math.nextafter(values[8], 0)
    with patch.object(metrics, "random_discovery_probability", side_effect=values):
        with pytest.raises(MathematicalFailure, match="ordering"):
            audit_math(config)


def test_real_selector_rng_isolation_order_and_replay() -> None:
    state = np.random.get_state()
    original = acquisition.select_random
    streams = []
    remaining = set()

    def inspect(pool: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
        if len(pool) == 10:
            key = (1, len(streams))
            sequence = np.random.SeedSequence(81007, spawn_key=key)
            assert rng.bit_generator.state == np.random.PCG64(sequence).state
            streams.append(rng)
            remaining.clear()
            remaining.update(range(10))
        assert rng is streams[-1] and size == 2
        assert pool.tolist() == sorted(remaining)
        batch = original(pool, size, rng)
        assert len(set(batch)) == 2 and set(batch) <= remaining
        remaining.difference_update(batch)
        return batch

    with patch.object(acquisition, "select_random", side_effect=inspect):
        a = simulate_production(SMALL)
    assert len(streams) == len(set(streams)) == 45
    with (
        patch.object(acquisition, "select_random", side_effect=AssertionError),
        patch.object(
            metrics, "random_discovery_probability", side_effect=AssertionError
        ),
        patch.object(metrics, "expected_random_cost", side_effect=AssertionError),
        patch.object(stats.nhypergeom, "rvs", wraps=stats.nhypergeom.rvs) as draw,
    ):
        b = simulate_reference(SMALL)
        assert b == simulate_reference(SMALL)
    assert draw.call_count == 2
    inputs = draw.call_args.kwargs
    rng = inputs.pop("random_state")
    assert inputs == dict(M=10, n=8, r=1, size=45)
    sequence = np.random.SeedSequence(81007, spawn_key=(2,))
    expected = np.random.Generator(np.random.PCG64(sequence))
    stats.nhypergeom.rvs(**inputs, random_state=expected)
    assert rng.bit_generator.state == expected.bit_generator.state
    assert a == simulate_production(SMALL)
    np.testing.assert_equal(state, np.random.get_state())


def test_order_early_stop_final_hit_and_full_miss() -> None:
    config = replace(SMALL, production_simulations=3, reference_simulations=3)
    batches = [[9, 0], [3, 2], [6, 4], [8, 1], [3, 2], [5, 4], [7, 6]]
    observed = []

    def check(*args: object, **kwargs: object) -> discovery.DiscoveryOutcome:
        outcome = original(*args, **kwargs)
        observed.append(outcome)
        return outcome

    original = discovery.discovery_outcome
    with (
        patch.object(acquisition, "select_random", side_effect=map(np.array, batches)),
        patch.object(discovery, "discovery_outcome", side_effect=check),
    ):
        hits = simulate_production(config)
    assert observed[0] == discovery.DiscoveryOutcome(True, 2, 1, 2, 2, 6, False, False)
    assert observed[3] == discovery.DiscoveryOutcome(True, 6, 3, 6, 6, 6, True, False)
    assert observed[-1] == discovery.DiscoveryOutcome(
        False, None, None, None, 6, 6, True, True
    )
    assert hits == FirstHits((0, 1, 0, 0, 0, 1), 1)
    with patch.object(stats.nhypergeom, "rvs", return_value=np.array([1, 5, 6])):
        assert simulate_reference(config) == hits
    result = audit_method(config, "production", hits)
    assert result.mean_capped_cost == 14 / 3
    assert result.unsuccessful_count == 1 and result.unsuccessful_rate == 1 / 3
    assert [row.discoveries for row in result.curve] == [0, 1, 1, 2]
    assert result.curve[-1].empirical_discovery == 2 / 3
    assert result.curve[-1].empirical_survival == 1 / 3


@pytest.mark.parametrize("bad", [[2, 2], [2, 3], [10, 1], [-1, 2], [0], [1.0, 0.0]])
def test_repeated_or_malformed_selection(bad: list) -> None:
    with patch.object(
        acquisition, "select_random", side_effect=[np.array([3, 2]), np.array(bad)]
    ), pytest.raises(InvariantFailure):
        simulate_production(SMALL)


def test_bad_accounting_and_reference_support() -> None:
    with patch.object(discovery, "discovery_outcome", return_value=None):
        with pytest.raises(InvariantFailure):
            simulate_production(SMALL)
    with patch.object(stats.nhypergeom, "rvs", return_value=np.full(45, 9)):
        with pytest.raises(InvariantFailure):
            simulate_reference(SMALL)
    with pytest.raises(InvariantFailure):
        audit_method(SMALL, "production", FirstHits((0,) * 6, 44))


def test_all_40_exact_tests_and_inclusive_threshold_without_simulating() -> None:
    ref = exact_reference(FORMAL)
    values = [0.00025, 0.000251, 0.8] + [0.5] * 37
    methods = [("production", 10000), ("reference", 1000000)]
    outcomes = [Mock(pvalue=p) for p in values]
    with patch.object(stats, "binomtest", side_effect=outcomes) as test:
        for index, (method, n) in enumerate(methods):
            hits = FirstHits((1,) * 100, n - 100)
            result = audit_method(FORMAL, method, hits)
            zero = result.curve[0]
            assert zero.raw_p is zero.adjusted_p is None
            assert zero.status == "deterministic" and zero.survivors == n
            for i, row in enumerate(result.curve[1:]):
                b = (i + 1) * 5
                call = test.call_args_list[index * 20 + i]
                p = float(ref.discovery(b))
                assert call.args == (b, n, p) and type(call.args[0]) is int
                assert call.kwargs == {"alternative": "two-sided"}
                assert row.probability_mcse == pytest.approx(math.sqrt(p * (1 - p) / n))
                assert row.signed_difference == b / n - p
                assert row.adjusted_p == min(1, row.raw_p * 40)
            assert result.status == ("review" if index == 0 else "consistent")
            assert result.curve[2].status == "consistent"
            assert result.curve[3].adjusted_p == 1.0
    assert test.call_count == 40
