# T06. Recorded runtime and Pareto membership

Wall times in seconds. Ratios and extra seconds compare means with random. Shares divide component totals by total wall time. N/A indicates a zero denominator. Each descriptive frontier minimizes time and either maximizes nAULC or final accuracy, or minimizes capped cost. See T02 for misses.

## Wall time

| Strategy | Runs | Mean (s) | SD (s) | Median (s) | Q1 (s) | Q3 (s) | Total (s) | Ratio to random | Extra s/run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 100 | 2.238 | 0.348 | 2.081 | 1.945 | 2.522 | 223.786 | 1.000 | 0.000 |
| Least confidence | 100 | 7.665 | 0.697 | 7.604 | 7.066 | 8.105 | 766.467 | 3.425 | 5.427 |
| Margin | 100 | 7.767 | 0.766 | 7.743 | 7.178 | 8.195 | 776.661 | 3.471 | 5.529 |
| Entropy | 100 | 7.767 | 0.598 | 7.811 | 7.217 | 8.244 | 776.673 | 3.471 | 5.529 |
| Greedy k-center | 100 | 25.751 | 1.605 | 25.632 | 24.814 | 26.141 | 2575.104 | 11.507 | 23.513 |

## Time shares

| Strategy | Initialization (%) | Fitting (%) | Pool prediction (%) | Acquisition (%) | Annotation (%) | Evaluation (%) | Bookkeeping (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 1.069 | 36.812 | 0.000 | 17.002 | 0.448 | 44.587 | 0.083 |
| Least confidence | 0.329 | 10.490 | 66.701 | 9.124 | 0.149 | 13.170 | 0.037 |
| Margin | 0.314 | 10.833 | 65.887 | 9.704 | 0.147 | 13.078 | 0.037 |
| Entropy | 0.327 | 9.915 | 65.659 | 10.855 | 0.146 | 13.048 | 0.050 |
| Greedy k-center | 46.286 | 3.608 | 0.000 | 46.122 | 0.038 | 3.939 | 0.007 |

## Nondominated strategies

| Strategy | nAULC frontier | Accuracy frontier | Cost frontier |
| --- | --- | --- | --- |
| Random | Yes | Yes | Yes |
| Least confidence | Yes | Yes | Yes |
| Margin | No | No | No |
| Entropy | Yes | No | No |
| Greedy k-center | No | No | No |
