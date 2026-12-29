# T05. Omission sensitivity

Strategy minus random over 100 matched pairs. Negative capped cost and positive nAULC differences favor the strategy. pp denotes percentage points. Ranges span ten estimates of 90 pairs each, omitting one seed or one class. They are not confidence intervals. See T02 for unsuccessful discovery rates.

| Strategy | Outcome | Full difference | Seed min | Seed max | Class min | Class max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Least confidence | Cost (annotations) | -1.35 | -1.67 | -0.61 | -2.61 | -0.83 |
| Margin | Cost (annotations) | -0.75 | -1.33 | -0.28 | -1.44 | -0.17 |
| Entropy | Cost (annotations) | -0.35 | -0.89 | 0.72 | -3.67 | 0.44 |
| Greedy k-center | Cost (annotations) | 2.15 | 0.56 | 2.72 | -2.00 | 3.94 |
| Least confidence | nAULC (pp) | 1.90 | 1.81 | 2.00 | 1.81 | 2.02 |
| Margin | nAULC (pp) | 1.71 | 1.64 | 1.77 | 1.65 | 1.82 |
| Entropy | nAULC (pp) | 1.94 | 1.86 | 2.04 | 1.84 | 2.06 |
| Greedy k-center | nAULC (pp) | -0.38 | -0.55 | -0.27 | -0.61 | -0.29 |
