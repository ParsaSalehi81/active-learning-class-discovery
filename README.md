# Active Learning for Missing-Class Discovery

**Under development · Phase 6 · Single-run experiments and evaluation**

How many images must we label before a classifier sees its first example of a missing class? This study will compare five acquisition strategies on CIFAR-10 using pretrained ResNet-18 representations. It will also measure how classification accuracy changes as the annotation budget grows.

## Research objectives

- Compare discovery effort and test accuracy at equal annotation budgets.
- Examine how the identity of the missing class affects discovery.
- Test whether selecting diverse examples can find the missing class sooner than selecting uncertain examples.

## Experimental overview

Each run starts with 20 labeled images from each of nine classes. All 5,000 training images of the tenth class remain in the unlabeled pool. A multinomial logistic regression classifier uses normalized features from a frozen ImageNet-pretrained ResNet-18.

The strategies are uniform random sampling without replacement, least confidence, margin sampling, predictive entropy and greedy k-center. Each receives the same initial split within a class and seed pair, then acquires 20 batches of five labels. Acquisition continues after discovery. We will report both the first matching position and the cost of the full batch.

The [primary study](docs/experimental_protocol.md#execution-and-analysis) fixes 500 runs across ten missing classes, ten paired seeds and five strategies. The separate computational pilot uses cat (ID 3), seed 81 and all five strategies with the full budget. Pilot timing informs compute planning only.

The primary outcomes are completed-batch discovery cost capped at 100 labels, always reported with the unsuccessful discovery rate, and normalized area under the test accuracy curve. The area uses trapezoids over all 21 budgets including zero. A miss and a final-batch hit both cost 100, but only the hit counts toward discovery probability.

## Background and status

This is an expanded redevelopment of a 2023 university course project. The original implementation files were lost. The [project brief](docs/project_brief.md) separates confirmed course requirements from the new design. The [data module](src/al_discovery/data.py), [feature extractor](src/al_discovery/features.py) and [cache](src/al_discovery/cache.py) have offline tests. The Phase 4 Colab run generated and verified caches for 50,000 training and 10,000 test images. The Phase 5 [classifier](src/al_discovery/classifier.py) diagnostic examined the cat/81 initialization separately from comparative strategy runs. Phase 6 adds offline checks for initialization, all five acquisition strategies, annotation, pool updates and discovery. The single-run engine and JSON validation also have synthetic tests. Pilot and primary execution, multi-run recovery, CSV summaries and paired bootstrap analysis remain pending.

## Local development

From the repository root on macOS with Python 3.13, install the editable package and run the offline tests. The tests use synthetic samples and require no dataset or model downloads.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest
```

## Frozen feature extraction

Run commands from the repository root with the package installed. Relative paths in [features.yaml](configs/features.yaml) and CLI overrides use the working directory. Check settings without loading images, weights or a cache.

```sh
.venv/bin/python scripts/extract_features.py --help
.venv/bin/python scripts/extract_features.py --config configs/features.yaml --check-config
```

For the **reviewed Colab run**, install the project with `python -m pip install -e .` in the extracted source tree. Set `SOURCE_COMMIT` to the full 40-character Git SHA of the downloaded archive. Set `CACHE_ROOT` to a dedicated directory on persistent storage.

```sh
python scripts/extract_features.py --config configs/features.yaml \
  --data-root data --cache-root "${CACHE_ROOT}" --source-commit "${SOURCE_COMMIT}" \
  --device auto --batch-size 128 --num-workers 2 --download
python scripts/extract_features.py --cache-root "${CACHE_ROOT}" --validate-only
```

- `--download` permits CIFAR-10 downloads. Building the extractor may separately fetch the approved weights through Torchvision. A checkpoint failure stops the build.
- `auto` selects CUDA when available and CPU otherwise. Explicit `cuda` requires CUDA. Use `--num-workers 0` for single-process loading. Only CUDA uses pinned loader memory.
- Without `--source-commit`, a build records the source checkout's HEAD when available, otherwise JSON `null`. Reuse preserves the original metadata.
- A normal run validates and reuses an existing cache before accessing CIFAR-10 or constructing the model. `--validate-only` requires a cache and never builds one. Incomplete, incompatible or damaged caches produce an error. Add `--force` to the build command to regenerate deliberately.

### Cache contents and integrity

The default directory is `embeddings/resnet18/`. Each of `train` and `test` has `<split>_features.npy` (float32, N × 512), `<split>_labels.npy` and `<split>_indices.npy` (int64, N). N is 50,000 for training and 10,000 for test. The extractor checks labels against original targets and keeps indices in exact partition order. Hidden training labels must stay out of acquisition. Reserve the test partition for evaluation.

`al_discovery.cache.load_cache(path)` validates both partitions and returns read-only memory maps and the JSON record. `metadata.json` contains the scientific specification, provenance, array shapes, dtypes and SHA-256 file digests. Compatibility requires the same schema, dataset, partitions, model, checkpoint, preprocessing, precision, feature layer, dimensions and normalization. Paths, worker and batch counts, hardware, software versions and commit identity do not determine compatibility. Validation checks class counts, indices, finite values and unit norms (absolute tolerance 1e-5, relative tolerance zero). File hashes detect accidental changes. They cannot establish source authenticity if someone also rewrites the manifest.

Use one writer per cache. A rebuild needs space for the old and new copies. The writer validates a sibling staging directory before replacement and rolls back a failed rename. If the process is killed between renames, look for the old cache in `.<cache-name>-*/previous` beside the destination and validate it before recovery. Keep unrelated files outside the cache directory.

## Baseline classifier

Load the [approved settings](configs/classifier.yaml) from the repository root. Supply only labeled training rows and their revealed original IDs to each fit. Prediction takes embeddings alone.

```python
from al_discovery.classifier import (
    fit_classifier, load_classifier_config, predict_labels, predict_probabilities,
)

config = load_classifier_config()
classifier = fit_classifier(labeled_features, revealed_labels, config)
probabilities = predict_probabilities(classifier, query_features)
class_ids = classifier.classes_
predictions = predict_labels(classifier, query_features)
```

For N query rows, column j of the N × K matrix represents `class_ids[j]`. The initial nine IDs may have a gap. After a batch reveals even one example of the missing class, call `fit_classifier` on all expanded labeled rows to obtain ten columns. Representation alone does not guarantee correct predictions.

The native scikit-learn estimator uses L-BFGS and fixed L2 regularization (`C=1.0`). Each fit starts from scratch. A convergence warning raises `RuntimeError`. See the [protocol](docs/experimental_protocol.md#representation-and-classifier) for validation tolerances and fitting details.

## Active learning state

This synthetic functional check uses cyclic labels and predetermined batches. The first 100 rows happen to be eligible in this fixture. Their order has no experimental significance.

```python
import numpy as np

from al_discovery.discovery import discovery_outcome
from al_discovery.oracle import AnnotationOracle
from al_discovery.sampling import initial_partition
from al_discovery.state import ActiveLearningState

labels = np.arange(50_000) % 10
start = initial_partition(labels, missing_class=3, seed=81)
oracle = AnnotationOracle(labels)
state = ActiveLearningState(start)
paired = ActiveLearningState(start)
print("Initial", len(state.labeled_indices), len(state.unlabeled_indices))

state.acquire(np.array([9, 0, 1, 6, 2]), oracle)
print("Batch", state.acquired_indices, state.acquired_labels)
print("After one", len(state.labeled_indices), len(state.unlabeled_indices))
state.acquire(np.array([5, 4, 3, 7, 8]), oracle)
for batch in np.arange(10, 100).reshape(18, 5):
    state.acquire(batch, oracle)
    state.validate_invariants()

print(discovery_outcome(state.acquired_labels, missing_class=3))
print("Final", len(state.labeled_indices), len(state.unlabeled_indices))
print("Rounds and annotations", state.completed_rounds, state.consumed_annotations)
print("Paired start", len(paired.labeled_indices), len(paired.unlabeled_indices))
```

The first hit is at position 8, so the cumulative cost through the second batch is 10 annotations. After 20 rounds the state has 280 labeled and 49,720 unlabeled indices. The independent paired state retains 180 and 49,820. A full-budget miss has null hit fields and capped cost 100. An unfinished history without a hit has null capped cost and remains uncensored.

Use one-dimensional integer NumPy arrays for indices. Only initialization and the private training oracle need the complete training-label vector. Keep labels, the oracle and evaluation inputs out of acquisition. The state rejects repeat queries before contacting the stateless oracle. This interface relies on caller discipline and provides no security sandbox.

## Acquisition strategies

The [acquisition module](src/al_discovery/acquisition.py) returns one-dimensional arrays of original training IDs in selection order. Pass the batch unchanged to `state.acquire(batch, oracle)`. Create each generator once with `sampling.acquisition_rng(seed, missing_class, strategy, purpose)` outside selection and reuse it across rounds. See the [stream identifiers](docs/experimental_protocol.md#random-streams).

| Strategy | API or score | Priority |
| --- | --- | --- |
| `random` | `select_random(pool_indices, batch_size, rng)` | Uniform draw order without replacement, using `random_acquisition` |
| `least_confidence` | `least_confidence_scores(probabilities)` | Largest complement of the top probability |
| `margin` | `margin_scores(probabilities)` | Smallest gap between the top two probabilities |
| `entropy` | `entropy_scores(probabilities)` | Largest entropy in nats |
| `k_center` | `KCenterSelector` | Largest squared distance to the nearest center, updated after each pick |

For uncertainty, predict once on the current pool in its supplied order. Pass the resulting floating-point matrix (one row per ID, one column per observed class) to `select_uncertainty(pool_indices, probabilities, batch_size, strategy, rng)`. Use the strategy's own `tie_breaking` generator. A seeded permutation followed by stable sorting preserves distinct priorities and randomizes exact ties, including at the cutoff.

For k-center, keep one selector per run. Supply only the frozen training feature matrix in original row order and keep it unchanged. The selector shares this array, including read-only memory maps.

```python
from al_discovery.acquisition import KCenterSelector
from al_discovery.sampling import acquisition_rng

ties = acquisition_rng(seed, missing_class, "k_center", "tie_breaking")
selector = KCenterSelector(
    train_features, state.labeled_indices, state.unlabeled_indices, ties
)

# One round with the existing state and training oracle
batch = selector.propose(state.unlabeled_indices, state.batch_size)
state.acquire(batch, oracle)
selector.commit(state.labeled_indices, state.unlabeled_indices)
```

If annotation fails, skip `commit`. Calling `propose` again with the same pool and size returns the same batch without more draws. After success, `commit` checks both ordered ID vectors before publishing the new distances. A stale pool or mismatched transition raises an error. See the [acquisition rules](docs/experimental_protocol.md#acquisition-rules) and [discovery definitions](docs/experimental_protocol.md#discovery-outcomes).

Run the synthetic k-center smoke test with `.venv/bin/python -m pytest -q tests/test_k_center.py -k incremental_smoke --durations=1`. It checks one initialization with 180 centers and 100 single-center updates on 1,024 × 32 synthetic features. Timing includes test instrumentation and serves only as a local development check.

## Single-run experiments

[Single-run YAML](configs/single_run.yaml) specifies the random strategy for the pilot identity. Its classifier path resolves relative to that YAML. Load a previously verified cache and supply the full Git SHA for the experiment source. The extraction commit remains separate in the original manifest.

```python
import os

from al_discovery.cache import load_cache
from al_discovery.experiment import run_experiment
from al_discovery.records import RunRecord, validate_record
from al_discovery.run_config import load_run_config

cache = load_cache(os.environ["CACHE_ROOT"])
config = load_run_config(
    "configs/single_run.yaml",
    source_commit=os.environ["SOURCE_COMMIT"],
    feature_metadata=cache.metadata,
)
result = run_experiment(config, cache)
validate_record(result)
restored = RunRecord.from_json(result.to_json())
assert restored == result
```

The immutable configuration binds the effective classifier settings and feature manifest digest to the run. Production YAML fixes 20 examples per represented class, five labels per batch and 100 additional labels. Only direct construction of `RunConfig(..., synthetic=True)` with empty cache metadata and omitted production provenance permits small fixtures. Use [the integration tests](tests/test_experiment.py) for offline examples.

An optional `partition=` must match the seeded split exactly. Each execution creates independent state and one strategy stream. It fits and evaluates once initially and after each batch, even after discovery. A failed fit, prediction, annotation or geometry update raises an exception. Only completed runs return a record.

Schema 1 stores the configuration, environment, split and stream identifiers, ordered labeled rows and batches, discovery outcome, test metrics, iterations and [timings in seconds](docs/experimental_protocol.md#runtime-boundaries). The split ID hashes the training size and ordered initial indices and labels. The run ID hashes the configuration and split ID. Keep pilot and primary outputs separate because identical inputs share an ID. Validation checks internal consistency and cannot authenticate the original files. Use `load_cache` for file verification.

The engine scopes BLAS to one thread with `threadpoolctl` and uses thread-local Accelerate control on macOS 15+ when available. Execution stops if no controllable backend is detected. To check metrics, records and execution without a real cache, run `.venv/bin/python -m pytest -q tests/test_metrics.py tests/test_records.py tests/test_experiment.py`.

## Planned repository layout

| Path | Purpose |
| --- | --- |
| `configs/` | Experiment settings |
| `src/al_discovery/` | Reusable data, modeling, acquisition and evaluation code |
| `scripts/` | Experiment and analysis entry points |
| `notebooks/` | Google Colab workflows |
| `tests/` | Mathematical and behavioral checks |
| `docs/` | Study design and decisions |
| `results/figures/`, `results/tables/` | Curated figures and tables |
| `reports/` | Research write-ups |

## Documentation

- [Project brief and research questions](docs/project_brief.md)
- [Experimental protocol and metrics](docs/experimental_protocol.md)
- [Decision log and open choices](docs/decision_log.md)
- [Foundational references](docs/references.md)
- [Coding agent instructions](AGENTS.md)
