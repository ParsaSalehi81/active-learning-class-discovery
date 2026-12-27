# Active Learning for Missing-Class Discovery

**Under development · Phase 4 · Frozen features and caching**

How many images must we label before a classifier sees its first example of a missing class? This study will compare five acquisition strategies on CIFAR-10 using pretrained ResNet-18 representations. It will also measure how classification accuracy changes as the annotation budget grows.

## Research objectives

- Compare discovery effort and test accuracy at equal annotation budgets.
- Examine how the identity of the missing class affects discovery.
- Test whether selecting diverse examples can find the missing class sooner than selecting uncertain examples.

## Experimental overview

Each run starts with 20 labeled images from each of nine classes. All 5,000 training images of the tenth class remain in the unlabeled pool. A multinomial logistic regression classifier uses normalized features from a frozen ImageNet-pretrained ResNet-18.

The strategies are uniform random sampling without replacement, least confidence, margin sampling, predictive entropy and greedy k-center. Each receives the same initial split within a class and seed pair, then acquires 20 batches of five labels. Acquisition continues after discovery. We will report both the first matching position and the cost of the full batch.

The target is 150 runs across ten missing classes and three paired seeds. Pilot runtime will determine the feasible tier before anyone inspects comparative performance.

## Background and status

This is an expanded redevelopment of a 2023 university course project. The original implementation files were lost. The [project brief](docs/project_brief.md) separates confirmed course requirements from the new design. The [data module](src/al_discovery/data.py), [feature extractor](src/al_discovery/features.py) and [cache](src/al_discovery/cache.py) have offline tests. Real CIFAR-10 validation, pretrained extraction in Colab and experiments are pending.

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
