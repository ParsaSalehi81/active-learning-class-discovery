# T03. Classification performance

Means over 100 runs per strategy with sample SDs in percentage points (pp). Normalized area under the accuracy learning curve (nAULC) spans budgets 0–100. Accuracy, macro F1 and missing-class recall use the final checkpoint.

| Strategy | nAULC (%) | nAULC SD (pp) | Accuracy (%) | Accuracy SD (pp) | Macro F1 (%) | Macro F1 SD (pp) | Recall (%) | Recall SD (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 65.19 | 1.60 | 65.75 | 1.75 | 62.16 | 2.11 | 0.87 | 3.63 |
| Least confidence | 67.09 | 1.35 | 69.09 | 1.72 | 67.39 | 2.59 | 20.17 | 17.34 |
| Margin | 66.90 | 1.44 | 68.70 | 2.03 | 66.19 | 2.85 | 8.73 | 14.16 |
| Entropy | 67.13 | 1.61 | 68.73 | 2.00 | 67.23 | 2.62 | 21.33 | 14.55 |
| Greedy k-center | 64.81 | 1.90 | 64.07 | 2.62 | 61.86 | 3.41 | 9.98 | 15.79 |
