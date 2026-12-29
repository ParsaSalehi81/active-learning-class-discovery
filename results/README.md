# Active learning for missing-class discovery

**How much does a strategy help with finding a missing class, and how much does it help the classifier learn?** On CIFAR-10, the three uncertainty strategies improved average accuracy across the annotation budget relative to random sampling. For discovery cost, all four paired 95% intervals included zero.

![Paired differences in discovery cost and normalized accuracy area](figures/02_paired_effects.png)

## Reading the results

Each strategy used the same 100 starting splits across ten withheld classes and ten seeds. Each run began with 180 labels and added 100 more in batches of five. The separate timing pilot is excluded.

| Strategy | Mean capped cost (labels) ↓ | Misses / 100 | nAULC (%) ↑ | Final accuracy (%) | Final missing-class recall (%) |
|---|---:|---:|---:|---:|---:|
| Random | 12.95 | 0 | 65.19 | 65.75 | 0.87 |
| Least confidence | 11.60 | 0 | 67.09 | 69.09 | 20.17 |
| Margin | 12.20 | 0 | 66.90 | 68.70 | 8.73 |
| Entropy | 12.60 | 1 | 67.13 | 68.73 | 21.33 |
| Greedy k-center | 15.10 | 1 | 64.81 | 64.07 | 9.98 |

Discovery costs include the full first successful batch. A miss costs 100 and remains flagged as censored. Random sampling found the class in every run, yet its mean final recall for that class was only 0.87%.

Normalized area under the accuracy learning curve (nAULC) averages performance over the budget by trapezoidal integration. Entropy gained 1.94 percentage points over random (95% interval 1.66 to 2.22). Intervals use 10,000 paired seed-block bootstrap draws with the ten classes fixed. They are pointwise comparisons against random. The small gap between entropy and least confidence does not establish a winner.

## Figures

[Read all captions](captions.md)

| Figure | Preview | Vector |
|---|---|---|
| 01 discovery probability | [PNG](figures/01_discovery_probability.png) | [PDF](figures/01_discovery_probability.pdf) |
| 02 paired effects | [PNG](figures/02_paired_effects.png) | [PDF](figures/02_paired_effects.pdf) |
| 03 classification learning | [PNG](figures/03_classification_learning.png) | [PDF](figures/03_classification_learning.pdf) |
| 04 missing class learning | [PNG](figures/04_missing_class_learning.png) | [PDF](figures/04_missing_class_learning.pdf) |
| 05 class specific performance | [PNG](figures/05_class_specific_performance.png) | [PDF](figures/05_class_specific_performance.pdf) |
| 06 exploratory associations | [PNG](figures/06_exploratory_associations.png) | [PDF](figures/06_exploratory_associations.pdf) |
| 07 robustness | [PNG](figures/07_robustness.png) | [PDF](figures/07_robustness.pdf) |
| 08 computational efficiency | [PNG](figures/08_computational_efficiency.png) | [PDF](figures/08_computational_efficiency.pdf) |

## Research tables

- [T01 experimental configuration](tables/T01_experimental_configuration.md) · [CSV](tables/T01_experimental_configuration.csv)
- [T02 discovery efficiency](tables/T02_discovery_efficiency.md) · [CSV](tables/T02_discovery_efficiency.csv)
- [T03 classification performance](tables/T03_classification_performance.md) · [CSV](tables/T03_classification_performance.csv)
- [T04 paired primary effects](tables/T04_paired_primary_effects.md) · [CSV](tables/T04_paired_primary_effects.csv)
- [T05 omission sensitivity](tables/T05_omission_sensitivity.md) · [CSV](tables/T05_omission_sensitivity.csv)
- [T06 computational efficiency](tables/T06_computational_efficiency.md) · [CSV](tables/T06_computational_efficiency.csv)

## Verification and scope

The [aggregate exports](analysis/) retain full numerical precision. The [analysis manifest](analysis/manifest.json) describes the full original export, including two omitted files, paired_runs.csv and runtime_decomposition.csv. The [rendering manifest](manifest.json) records the inputs and output hashes. Raw study records, per-run exports and embeddings are excluded. Regenerating the complete analysis requires the original study records.

Independent checks used the archived acquisition histories and 10,500 checkpoint records to reconstruct discovery costs, learning-curve areas, paired intervals, omission estimates and exploratory associations. Individual predictions were unavailable, so checkpoint classification scores could not be recomputed from predictions. Associations are exploratory. Recorded runtime excludes shared feature extraction and depends on the execution environment.

- Study ID `primary-v1`
- Study code `dfcb6ee83c23360ed0f6b5926379b4c22400ef31`
- Matched analysis and rendering sources at `643d12871ca5bfbcd33fa1e7dff187d227c6dd61`
- Private archive SHA-256 `59a44c21ffc52f1e641ca0d7b1a1ca217eda6bbc3d821ebaf6d22c9f98547aec`

From this directory, run `shasum -a 256 -c SHA256SUMS` to verify the distributed files.
