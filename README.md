# Active Learning for Missing-Class Discovery

**Under development · Phase 9G.3 · Publication figures and tables**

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

This is an expanded redevelopment of a 2023 university course project. The original implementation files were lost. The [project brief](docs/project_brief.md) separates confirmed course requirements from the new design. The [data module](src/al_discovery/data.py), [feature extractor](src/al_discovery/features.py) and [cache](src/al_discovery/cache.py) have offline tests. The Phase 4 Colab run generated and verified caches for 50,000 training and 10,000 test images. The Phase 5 [classifier](src/al_discovery/classifier.py) diagnostic examined the cat/81 initialization separately from comparative strategy runs. Phase 6 adds offline checks for initialization, all five acquisition strategies, annotation, pool updates and discovery. Synthetic tests cover the single-run engine, JSON validation and [study runner](#persistent-studies), including interruption, recovery and CSV export. Phase 9B adds [statistical analysis](#statistical-analysis) with synthetic validation. This implementation reports no comparative results.

## Local development

From the repository root on macOS with Python 3.13, install the editable package and run the offline tests. The tests use synthetic samples and require no dataset or model downloads.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest
```

## Production preflight

The [validation summary](docs/validation_summary.md) records the supplied
Phase 7A–7D evidence. The Phase 7E.1 checklist describes the gate for
comparative execution. Inspect the development environment offline without a cache
or storage writes.

```sh
.venv/bin/python scripts/check_environment.py inspect
.venv/bin/python -m pytest -q tests/test_preflight.py
```

Local differences from the [Colab CPU specification](docs/reproducibility.md)
are expected. Keep general installation unchanged. Before either study,
follow the [mandatory production checklist](docs/production_readiness.md)
with frozen source, the original cache and the intended persistent storage.
The runner does not invoke preflight automatically.

## Scientific integrity audit

The [Phase 7B audit](docs/scientific_integrity_audit.md) checks all five strategies with real classifier fits on synthetic data. It reconstructs all 20 batches and 21 evaluations, tests hidden-label and held-out interventions, and repeats runs in reverse order. Run the focused checks offline from the repository root.

```sh
.venv/bin/python -m pytest -q tests/integrity
```

[Decisions D049–D053](docs/decision_log.md) require passing scientific integrity checks before comparative production execution. Keep failures for investigation. Real-data integration validation belongs to Phase 7C. These tests provide no comparative performance estimates.

## Random baseline validation

Phase 7A implements [D043–D048](docs/decision_log.md) with an [exact mathematical reference and two simulations](docs/experimental_protocol.md#random-baseline-validation). The Phase 7B handoff reports formal validation complete. The diagnostic uses synthetic IDs only and stays separate from the pilot and primary study.

The [strict YAML](configs/random_validation.yaml) fixes 49,820 candidates, 5,000 targets, batches of five, 100 annotations, 10,000 production sampler replications, 1,000,000 negative hypergeometric draws, seed 81007 and family-wise alpha 0.01. No CLI overrides or reduced counts are available. Only Python tests use `SyntheticConfig`.

Inspect the design offline. These commands start no simulations and write no evidence.

```sh
.venv/bin/python scripts/validate_random_baseline.py --help
.venv/bin/python scripts/validate_random_baseline.py check-config --config configs/random_validation.yaml
.venv/bin/python scripts/validate_random_baseline.py dry-run --config configs/random_validation.yaml
```

Run the offline software checks with small simulations and temporary directories.

```sh
.venv/bin/python -m pytest -q tests/test_random_validation.py tests/test_random_evidence.py
```

For formal execution use a clean Git checkout for `src/`, `scripts/` and `pyproject.toml` so the source SHA identifies the code. Supply a dedicated output root and an unused ID starting with an ASCII letter or digit, followed by letters, digits, underscores or hyphens (80 characters total at most).

```sh
# Formal execution only
.venv/bin/python scripts/validate_random_baseline.py run \
  --config configs/random_validation.yaml \
  --output-root results/local/random-validation --validation-id baseline-01
```

The writer reserves a new `<output-root>/<validation-id>/` directory and publishes each file through a temporary sibling. Existing IDs cannot be overwritten.

| File | Contents |
| --- | --- |
| `manifest.json` | Schema 1, ID, UTC time, Git commit, effective settings and SHA-256 digest, environment, methods, PCG64 keys, criteria, elapsed seconds and status |
| `results.json` | Mathematical audit, per-method first-hit counts, censored counts, checkpoint tables, capped-cost and miss summaries |
| `discovery_curve.csv` | One row per method and completed budget including zero, with counts, probabilities, errors, Monte Carlo standard errors, raw and adjusted p-values and status |
| `validation_report.md` | Numerical overview and any flagged budgets |
| `figures/` | Discovery, signed deviations and log survival in 300 DPI PNG and vector PDF. Zero survival is explicitly omitted from the log scale. |

In each method's `hits.counts`, element zero counts position one. Sum the first b elements for discoveries by b. Each row's `new_discoveries` counts first hits in that batch. For these hits, `round_number` and `budget` give the discovery round and observed cost. Add `hits.censored` misses at the full cap. Keep misses in every denominator. Undefined quantities use JSON null and blank CSV cells.

Exit 0 means successful inspection or statistical consistency. Exit 2 indicates invalid configuration or usage. Exit 3 flags a statistical discrepancy for review after writing all outputs. Exit 4 indicates a deterministic mathematical failure and 5 an implementation invariant failure. Technical errors exit 1 and interruptions exit 130. Inspect the manifest and preserve partial evidence on failure. Abrupt termination may leave no manifest. A discrepancy alone cannot establish a bug. Do not change settings or rerun to obtain a pass.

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

## Persistent studies

[Study configuration](src/al_discovery/study_config.py) accepts exactly eight YAML fields. Each file specifies one approved ordered schedule. The [pilot](configs/pilot.yaml) uses `study_type: pilot`, `missing_classes: [3]` and `seeds: [81]`. The [primary](configs/primary.yaml) uses `study_type: primary`, classes 0 through 9 and seeds `[81, 42, 123, 2023, 2026, 17, 314, 512, 1024, 2025]`.

Both require `strategies: [random, least_confidence, margin, entropy, k_center]`, `initial_samples_per_class: 20`, `batch_size: 5`, `annotation_budget: 100` and `classifier: classifier.yaml` beside the study file. Duplicate keys, repeated entries, reordered axes and design overrides fail validation. Synthetic studies use a separate Python-only namespace with empty cache metadata. See [the integration tests](tests/test_study.py).

Inspect either schedule offline. These commands create no study directory and need no cache.

```sh
.venv/bin/python scripts/run_study.py --help
.venv/bin/python scripts/run_study.py check-config --config configs/pilot.yaml
.venv/bin/python scripts/run_study.py dry-run --config configs/pilot.yaml
.venv/bin/python scripts/run_study.py dry-run --config configs/primary.yaml
```

### Running and resuming in Colab

**First complete the [production gate](docs/production_readiness.md) for each study and runtime.** The following commands are for future reviewed execution. Install the project from the extracted source tree as above. Set `CACHE_ROOT` to the verified feature cache, `OUTPUT_ROOT` to dedicated persistent storage and `SOURCE_COMMIT` to the independently checked 40-character commit of the **experiment** archive. Snapshot mode records this SHA as caller-supplied. In Git, keep all [reviewed inputs](docs/production_readiness.md#source-freeze) clean. Preflight requires the SHA even though the runner can infer HEAD.

```sh
# Start once. The ID must be unused within this study type.
python scripts/run_study.py start --config configs/pilot.yaml \
  --cache-root "$CACHE_ROOT" --output-root "$OUTPUT_ROOT" \
  --study-id timing-01 --source-commit "$SOURCE_COMMIT"

# Audit the manifest, records and published summaries without fitting.
python scripts/run_study.py validate --config configs/pilot.yaml \
  --cache-root "$CACHE_ROOT" --output-root "$OUTPUT_ROOT" \
  --study-id timing-01 --source-commit "$SOURCE_COMMIT"

# After an interruption or resolved technical failure, execute missing runs.
python scripts/run_study.py resume --config configs/pilot.yaml \
  --cache-root "$CACHE_ROOT" --output-root "$OUTPUT_ROOT" \
  --study-id timing-01 --source-commit "$SOURCE_COMMIT"

# Rebuild both CSVs from a complete, validated study without fitting.
python scripts/run_study.py summarize --config configs/pilot.yaml \
  --cache-root "$CACHE_ROOT" --output-root "$OUTPUT_ROOT" \
  --study-id timing-01 --source-commit "$SOURCE_COMMIT"

# After a separate successful preflight, use the primary namespace.
python scripts/run_study.py start --config configs/primary.yaml \
  --cache-root "$CACHE_ROOT" --output-root "$OUTPUT_ROOT" \
  --study-id primary-01 --source-commit "$SOURCE_COMMIT"
```

The default output root is `results/local`. IDs begin with an ASCII letter or digit and allow letters, digits, hyphens and underscores up to 80 characters. Exit codes are 0 for success, 1 for an error or incomplete audit, 2 for usage errors and 130 for interruption. Each persistent command loads the shared cache once. Progress shows counts, the current ID and elapsed session time. Pilot output omits performance comparisons. Use pilot timing only for resource planning.

### Storage and recovery

```text
<output-root>/<study-type>/<study-id>/
    .writer.lock
    manifest.json
    runs/<run-id>.<digest>.json
    failures/<run-id>-<attempt-id>.json
    progress.json
    summaries/{runs.csv,checkpoints.csv,complete.json}
```

1. [Planning](src/al_discovery/study_plan.py) binds each schedule entry to a validated `RunConfig`, seeded training split and stable ID. [Orchestration](src/al_discovery/study.py) writes the immutable schema 1 manifest before the first fit. It pins the [provenance and compatibility checks](docs/experimental_protocol.md#persistent-study-validation).
2. [Storage](src/al_discovery/storage.py) serializes each completed `RunRecord` into a temporary file beside its destination, flushes, syncs where supported and closes it. It checks bytes and reconstructs the record before and after atomic replacement, syncing the directory where supported. The filename binds the exact bytes to the study manifest. A valid full-budget miss is a completed run.
3. On failure, stop and inspect the diagnostic and original evidence. Diagnostics store the failed phase, UTC timestamp, exception and cause types, function names and line numbers. They omit raw messages and local variables. An abrupt kill or failed storage device can prevent diagnostics. Investigate damaged files and restore only verified originals from backup. Never edit a manifest or discard a censored run. If initialization stopped before publishing a manifest, retain that directory for inspection and use a fresh ID.
4. Resume rechecks all records before fitting. Only missing runs start from the beginning. An interruption after publication may leave progress behind the records. The next scan rebuilds counts and cleans reserved `.study-*.tmp` files. Technical failure counts include past attempts. Successful validation and regeneration refresh advisory progress.
5. [CSV generation](src/al_discovery/summary.py) runs after complete execution or on `summarize`. The runs table includes discovery, censoring, initial and final metrics, area, timings and provenance. The checkpoints table includes round zero and every completed batch with counts, metrics, iterations and component times. Blank discovery position, round and cost mean no observed hit. Python float text preserves round-trip precision. Use the tables only together with a matching `complete.json` containing their SHA-256 digests and manifest ID. Incomplete or damaged studies withdraw existing final tables into `summaries/invalid-*/`. Regenerate after recovery.

### Validation outcomes

Run `validate` before using the exported tables. It checks the stored manifest's own schema, canonical bytes, timestamp and digest before comparing it with the requested plan. A `CompatibilityError` leaves the existing manifest, records, progress and summaries unchanged. Retry with the original inputs. A transient read error also stops the audit without withdrawing valid summaries.

| Audit outcome | Exit | Action |
| --- | ---: | --- |
| Missing experiments | 1 | Review the pending count and use `resume` after resolving failures. |
| Complete records without summaries | 1 | Use `summarize`. |
| Partial summary publication | 1 | Use `summarize` to replace the partial set. |
| Corrupt or inconsistent summaries | 1 | Inspect the derived files and use `summarize`. |
| Verified records and summaries | 0 | Both CSVs agree with the validated study. |

For complete records the audit checks the exact marker fields and file names, manifest identity, regular files and CSV digests. It compares both tables byte for byte with fresh in-memory exports, including headers, unique keys, row order, counts and values. A `SummaryError` leaves suspect files in place for inspection. Regeneration moves damaged or partial sets into `summaries/invalid-*/` before publishing replacements. Neither operation fits classifiers. Stored manifest or run corruption raises `IntegrityError` and withdraws misleading final summaries. Resolve that corruption before regenerating.

**Use one writer per study**, including audits and exports. The POSIX advisory lock releases when the process exits. Leave its file in place. Never operate on the same study from two mounts or runtimes. Mounted Google Drive may delay visibility or synchronization and may lack reliable cross-host locks, atomic rename or durable sync. Test lock contention, interruption, remount and validation on disposable synthetic data there before production. Keep separate verified backups. Digests detect accidental changes but cannot authenticate rewritten data and hashes.

## Statistical analysis

Phase 9G.2 adds [descriptive extensions](docs/experimental_protocol.md#extended-descriptive-analysis)
to the [paired analysis](docs/experimental_protocol.md#statistical-analysis).
Run the offline synthetic checks with
`.venv/bin/python -m pytest -q tests/test_analysis.py tests/test_extended_analysis.py`.

For a later analysis of the extracted Phase 8D backup, point `--input-dir`
at the primary study directory containing `manifest.json`, `runs/` and
`summaries/{complete.json,runs.csv,checkpoints.csv}`. Use an immutable copy
with no active writer. Choose a new output directory outside the evidence.

```sh
.venv/bin/python scripts/analyze_study.py --config configs/analysis.yaml \
  --input-dir "$PRIMARY_STUDY_DIR" --output-dir results/local/phase9g2
```

The [configuration](configs/analysis.yaml) assumes the supplied base commit
`dfcb6ee` is the frozen experiment source. The loader checks the extraction
commit and metadata checksum from the [production profile](configs/production_environment.yaml)
using the cache writer's JSON format and key order preserved in run records.
It verifies the study manifest, sealed records, paired starts and all 10,500
checkpoints, then compares both CSVs byte for byte with in-memory exports.
It never repairs evidence or opens the feature cache. These checks cannot
independently authenticate the backup, regenerate splits from original labels
or verify predictions. A mismatch stops analysis.

| Output | Contents |
| --- | --- |
| `strategy_summary.csv`, `class_summary.csv` | Five overall and 50 class-specific summaries including unsuccessful discoveries |
| `paired_runs.csv` | 500 records with matched random IDs, split IDs, observed and capped outcomes and primary differences |
| `paired_effects.csv` | 88 strategy-minus-random estimates with percentile intervals and relative improvements |
| `leave_one_seed_out.csv` | 880 estimates identifying the omitted seed |
| `learning_curves.csv`, `discovery_curves.csv` | 1,155 rows each across budgets 0–100 by five, overall and by class |
| `exploratory_associations.csv` | 90 correlations across five strategies, two predictors, three outcomes and three methods. Undefined correlations are blank. |
| `leave_one_class_out.csv` | 80 contrasts over 90 matched pairs each, with both unsuccessful rates |
| `acquisition_curves.csv` | 1,155 cumulative missing-class count summaries overall and by class |
| `runtime_decomposition.csv` | 500 runs with measured times, residual bookkeeping and wall seconds |
| `runtime_efficiency.csv` | Five strategy summaries with aggregate shares and comparisons to random |
| `pareto_membership.csv` | 15 descriptive comparisons of mean runtime with one outcome at a time |
| `manifest.json` | Input identities, analysis source hashes, settings, versions, bootstrap provenance, output row counts and checksums |

The value `all` pools the ten fixed classes. Blank observed costs denote
censoring. Percentage points apply only to nAULC contrasts. A blank relative
improvement indicates a zero random mean. Require the final manifest for
a complete export.

## Publication figures and tables

The [publication pipeline](src/al_discovery/visualization/) reads a complete
analysis directory containing exactly the 13 CSVs above and their manifest.
It requires regular files, checks hashes and schemas, verifies complete
coverage of the expected keys and checks numerical consistency across
tables. It leaves the source files untouched. Use a fresh output directory
outside the input.

```sh
.venv/bin/python scripts/generate_figures.py \
  --input-dir results/local/phase9g2 --output-dir results/local/phase9g3
.venv/bin/python -m pytest -q tests/test_visualization.py
```

| Output | Contents |
| --- | --- |
| `figures/` | Eight primary figures, each in 300 DPI PNG and vector PDF with embedded TrueType fonts |
| `tables/` | T01 configuration, T02 discovery, T03 classification, T04 paired effects, T05 omission ranges and T06 runtime and Pareto membership, each in CSV and Markdown |
| `captions.md` | Separate captions with the units, denominators and interpretation of each figure |
| `manifest.json` | Completion record with the analysis identity, input hashes, source hashes, versions, rendering settings and SHA-256 digests of the 29 outputs |

Matplotlib uses an unmanaged Agg canvas and scoped DejaVu Sans settings.
PDF timestamps are omitted. Use the same software and font environment
for byte comparisons. The publication CSVs retain unrounded values in the
indicated units. Markdown rounds display values and shows undefined ratios
as N/A. Figure 6 uses N/A for undefined correlations. See the
[protocol](docs/experimental_protocol.md#publication-outputs) for interpretation.

Phase 9G.3 used synthetic previews. Before publication, independently check
the production values and inspect both renderings for legibility, especially
overlapping strategies, heatmap labels and short timing components.
Supplementary figures and release of curated outputs remain pending.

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
