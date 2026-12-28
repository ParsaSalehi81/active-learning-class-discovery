"""One common forward trajectory per strategy for the independent checks."""

import pytest

from al_discovery.cache import FeatureCache

from .observe import STRATEGIES, Trace, observe, synthetic_cache


@pytest.fixture(scope="session")
def population() -> FeatureCache:
    return synthetic_cache()


@pytest.fixture(scope="session")
def forward(population: FeatureCache) -> dict[str, Trace]:
    # Keep state and stream objects alive for identity checks.
    owners: set[object] = set()
    return {s: observe(s, population, owners=owners) for s in STRATEGIES}
