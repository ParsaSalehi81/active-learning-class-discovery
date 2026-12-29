# Finding a missing class with active learning

What happens if a classifier starts with examples of nine CIFAR-10 classes and has never seen a labeled cat? I compared five ways to choose the next images to label, taking turns leaving out each of the ten classes.

I rebuilt this project from a 2023 university assignment. The results below come from the new experiments.

## What I found

Random sampling found the missing class in all 100 runs, but the classifier recognized only **0.87%** of that class's test images on average at the end. Entropy sampling found it in 99 runs and reached **21.33%** mean recall. It also collected more examples of the missing class, averaging 23.85 per run versus 9.97 for random sampling.

![Mean test recall and number of examples acquired from the initially missing class across 100 additional labels](results/figures/04_missing_class_learning.png)

Least confidence had the lowest average discovery cost (11.60 labels versus 12.95 for random). All four [paired 95% intervals for discovery cost](results/tables/T04_paired_primary_effects.md) included zero, so I couldn't establish that any method found the class faster.

For overall test accuracy averaged across the labeling budget, least confidence, margin and entropy beat random sampling by **1.71 to 1.94 percentage points**. These comparisons cover this dataset, feature extractor and budget.

## How it works

- Extract 512-dimensional image features once with a frozen, ImageNet-pretrained ResNet-18 in PyTorch.
- Fit logistic regression in scikit-learn on 20 images from each of nine classes. All 5,000 training images of the withheld class stay in the pool.
- Select five images per round using random sampling, least confidence, margin, entropy or greedy k-center. Reveal their labels and refit. Continue for 20 rounds, even after discovery.
- Give all five strategies the same starting examples for each class and seed. Ten classes and ten seeds give 500 runs.

[Results and figures](results/README.md) · [Acquisition code](src/al_discovery/acquisition.py) · [Experiment loop](src/al_discovery/experiment.py) · [Methods](docs/experimental_protocol.md)

## Run the tests

From the repository root with Python 3.13 on macOS or Linux:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

The tests use synthetic data. To run the experiments with CIFAR-10, follow the [setup and experiment guide](docs/running.md). The repository includes aggregate results. Recomputing the analysis requires the individual run records.

## Development

I used ChatGPT for planning and reviewing the analysis, and Codex for implementation, debugging and tests. I chose the experimental setup, ran the experiments and checked the results.
