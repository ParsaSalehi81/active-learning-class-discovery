# Active Learning for Missing-Class Discovery

**Under development · Phase 4 · Data pipeline**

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

This is an expanded redevelopment of a 2023 university course project. The original implementation files were lost. The [project brief](docs/project_brief.md) separates confirmed course requirements from the new design. The [data module](src/al_discovery/data.py) loads one CIFAR-10 partition at a time, preserves original indices, validates label counts and batches samples in order. Real CIFAR-10 validation in Colab, feature extraction and experiments are pending.

## Local development

From the repository root on macOS with Python 3.13, install the editable package and run the offline tests. The tests use synthetic samples and require no dataset or model downloads.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest
```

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
