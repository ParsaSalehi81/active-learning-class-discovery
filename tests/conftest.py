"""Small synthetic study inputs shared by the persistence tests."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from al_discovery.cache import FeatureCache
from al_discovery.features import Embeddings
from al_discovery.study_config import StudyConfig, load_study_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def study_config() -> StudyConfig:
    return replace(
        load_study_config(CONFIGS / "pilot.yaml"),
        study_type="synthetic",
        initial_samples_per_class=1,
        annotation_budget=5,
    )


@pytest.fixture
def study_cache() -> FeatureCache:
    def rows(size: int) -> Embeddings:
        ids = np.arange(size, dtype=np.int64)
        labels = ids % 10
        features = np.random.default_rng(size).standard_normal(
            (size, 512), dtype=np.float32
        )
        features /= np.linalg.norm(features, axis=1, keepdims=True)
        for array in (features, labels, ids):
            array.flags.writeable = False
        return Embeddings(features, labels, ids)

    return FeatureCache({"train": rows(300), "test": rows(20)}, {})
