# T04. Paired primary effects

Strategy minus random over 100 matched pairs. Negative capped cost and positive nAULC differences favor the strategy. pp denotes percentage points. Confidence intervals use 10,000 paired seed-block bootstrap replicates and the 2.5th and 97.5th percentiles.

| Strategy | Outcome | Full difference | 95% CI lower | 95% CI upper | Misses (%) | Random misses (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Least confidence | Cost (annotations) | -1.35 | -3.25 | 0.25 | 0.00 | 0.00 |
| Margin | Cost (annotations) | -0.75 | -2.60 | 1.20 | 0.00 | 0.00 |
| Entropy | Cost (annotations) | -0.35 | -3.05 | 1.95 | 1.00 | 0.00 |
| Greedy k-center | Cost (annotations) | 2.15 | -0.65 | 5.80 | 1.00 | 0.00 |
| Least confidence | nAULC (pp) | 1.90 | 1.54 | 2.24 | 0.00 | 0.00 |
| Margin | nAULC (pp) | 1.71 | 1.49 | 1.91 | 0.00 | 0.00 |
| Entropy | nAULC (pp) | 1.94 | 1.66 | 2.22 | 1.00 | 0.00 |
| Greedy k-center | nAULC (pp) | -0.38 | -0.76 | 0.06 | 1.00 | 0.00 |
