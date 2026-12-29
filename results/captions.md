# Figure captions

## Figure 1. Cumulative probability of missing-class discovery

Empirical probability of acquiring at least one example of the initially missing
class, over the full annotation budget (A) and the first five batches (B).
Right-continuous steps change only at completed batches of five. Each strategy
retains all 100 runs in the denominator, including unsuccessful runs. The 180
starting labels are excluded.

## Figure 2. Paired primary effects

Points show mean strategy-minus-random differences across 100 matched class and
seed pairs. Bars show 95% percentile intervals from 10,000 bootstrap replicates
resampling matched seeds across fixed classes. Lower capped completed-batch cost
(A, annotations) and higher normalized area under the accuracy learning curve (B,
percentage points) are favorable. A final-batch hit and an unsuccessful run both
cost 100 annotations. Table T02 reports unsuccessful counts and rates.

## Figure 3. Classification learning curves

Mean held-out accuracy (A) and macro F1 across the ten original classes (B),
expressed as percentages over 100 runs per strategy. Lines connect all 21
evaluations from initialization through 100 additional annotations. Markers
identify strategies at selected checkpoints. These secondary trajectories include
runs without discovery.

## Figure 4. Missing-class learning and acquisition

Mean held-out recall for the initially absent class (A, percent) and cumulative
number of acquired examples of that class (B) at each completed budget. All 100
runs per strategy contribute, including zeros before discovery and continued
acquisition after the first hit. Markers highlight selected checkpoints.

## Figure 5. Class-specific performance

Each row identifies the original withheld CIFAR-10 class. Panel A gives the mean
paired difference in normalized accuracy area (nAULC) versus random in percentage
points (pp), centered at zero on the color scale. Panel B shows mean final
missing-class recall as a percentage. Each cell uses all ten seeds for the class.

## Figure 6. Exploratory associations with final missing-class recall

Predictors are negative capped completed-batch discovery cost (A, higher means
earlier) and the final number of missing-class examples acquired (B). Pearson
correlations pool deviations from class means separately for each strategy.
Centered and ranked estimates use all 100 runs. Ranks use average ties within each
class. Discovered-only estimates exclude censored runs before recentering. N/A
denotes no retained runs or no within-class variation in a variable. These
associations do not establish causation.

## Figure 7. Sensitivity of paired primary effects

Markers show full strategy-minus-random estimates over 100 pairs for capped cost
(A, annotations) and normalized accuracy area (B, percentage points). Upper solid
and lower dashed segments span minima and maxima after omitting one seed or one
class, respectively. Each range covers ten estimates with 90 pairs apiece. A
single tick indicates coincident endpoints. These ranges are not confidence
intervals. Censored costs retain the 100-label cap. Table T02 gives unsuccessful
rates.

## Figure 8. Recorded runtime and normalized accuracy area

Panel A partitions mean wall seconds per run over 100 runs per strategy.
Annotation is simulated. Bookkeeping is the residual after measured components.
Panel B compares mean wall time with mean normalized accuracy area (nAULC,
percent). Rings and frontier labels mark observed nondominated strategies for
lower time and higher nAULC. Labels give seconds and nAULC (%). Nearby markers may overlap. Membership is
descriptive and does not establish statistical superiority.
