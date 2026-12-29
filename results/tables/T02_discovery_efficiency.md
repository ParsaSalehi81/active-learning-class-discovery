# T02. Discovery efficiency

Capped cost in additional annotations. A final-batch hit and an unsuccessful run both cost 100. Only the latter counts as a miss. SD is the sample standard deviation.

| Strategy | Runs | Mean | SD | Median | Q1 | Q3 | IQR | Misses | Misses (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 100 | 12.95 | 10.90 | 10.00 | 5.00 | 15.00 | 10.00 | 0 | 0.00 |
| Least confidence | 100 | 11.60 | 9.45 | 10.00 | 5.00 | 15.00 | 10.00 | 0 | 0.00 |
| Margin | 100 | 12.20 | 10.50 | 10.00 | 5.00 | 15.00 | 10.00 | 0 | 0.00 |
| Entropy | 100 | 12.60 | 15.13 | 5.00 | 5.00 | 11.25 | 6.25 | 1 | 1.00 |
| Greedy k-center | 100 | 15.10 | 18.55 | 5.00 | 5.00 | 20.00 | 15.00 | 1 | 1.00 |
