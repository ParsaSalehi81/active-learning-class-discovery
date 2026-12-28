# Experimental protocol

This document defines the approved redevelopment. See the [project brief](project_brief.md) for historical scope and the [decision log](decision_log.md) for unresolved implementation choices.

## Data and initialization

Use the [standard CIFAR-10 partitions](references.md) of 50,000 training and 10,000 held-out test images. Validate that each original class ID (0–9) has 5,000 training and 1,000 test examples. Identify each image by partition and original zero-based row index. Labels used for ingestion and validation must stay out of acquisition inputs unless revealed.

For each missing class $m$ and seed, construct a single starting split shared by all five strategies.

| Training subset | Construction | Count |
| --- | --- | ---: |
| Initial labeled set $L_0$ | 20 examples from each of nine represented classes | 180 |
| Remaining represented examples | $9(5{,}000-20)$ | 44,820 |
| Missing examples | All training examples of $m$ | 5,000 |
| Initial unlabeled pool $U_0$ | Remaining represented and missing examples | 49,820 |

Reproduce the Phase 5 split with `np.random.Generator(np.random.PCG64(seed))` directly. Visit original class IDs in ascending order, skipping $m$. For each represented class, use `np.flatnonzero(train_labels == class_id)` in original row order and call `rng.choice(candidates, 20, replace=False)` once. Sort the concatenated indices and form the ascending complement with `np.setdiff1d` over all training indices. Copy this same partition into an independent state for each strategy. The production cache enforces the full class counts. Smaller fixtures and alternate counts are for offline checks.

Only split construction may use class membership to create this starting partition. The learner receives the two index vectors and the labels aligned with the labeled indices. Keep hidden labels, the oracle and the missing-class identity out of acquisition inputs. Keep test inputs and labels isolated from training, acquisition, preprocessing decisions and model or strategy selection.

## Random streams

For each acquisition stream use `np.random.Generator(np.random.PCG64(sequence))`, where `sequence = np.random.SeedSequence(seed, spawn_key=(missing_class, strategy_id, purpose_id))`. The identifiers are fixed independently of execution order.

| Identifier | Stable mapping |
| --- | --- |
| Missing class | Original CIFAR-10 ID 0–9 |
| Strategy | `random` 1, `least_confidence` 2, `margin` 3, `entropy` 4, `k_center` 5 |
| Purpose | `random_acquisition` 1, `tie_breaking` 2 |

Create each required generator once per run and purpose outside the strategy, then reuse it across rounds. Recreating it restarts the sequence. Never share mutable generators between strategies. The initialization generator uses the base seed alone. Record the NumPy version, seed and stream identifiers for reproduction.

## Representation and classifier

Freeze ResNet-18 in evaluation mode with torchvision `ResNet18_Weights.IMAGENET1K_V1`. Apply the weights’ official inference transforms to both partitions without random augmentation. Resize the shorter edge to 256 pixels with bilinear interpolation, center crop to 224 × 224, scale pixels to [0, 1] and normalize RGB channels with ImageNet means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225).

Use float32 for extraction. Start with 128 images per batch and two loader workers in Colab. Keep both settings configurable and record their effective values. Use `shuffle=False`, `drop_last=False` and pinned memory when using CUDA.

Extract the 512-dimensional vector $h(x)$ immediately before the final classification layer and use $z(x)=h(x)/\lVert h(x)\rVert_2$ for fitting and distance calculations.

Cache each partition separately as row-aligned NumPy arrays of L2-normalized embeddings, labels and original indices. Record the partition, weights, transforms, extraction settings and environment in JSON metadata. Keep cached hidden labels isolated from acquisition.

Fit a fresh scikit-learn 1.6.1 `LogisticRegression` on all currently labeled training embeddings and their revealed original IDs at initialization and after each completed batch. Exclude hidden labels, missing-class identity and test data from fitting. Use the [fixed configuration](../configs/classifier.yaml) with `solver=lbfgs`, L2 penalty, `C=1.0`, `fit_intercept=True`, `class_weight=None` and `warm_start=False`. L-BFGS uses multinomial loss for the nine- and ten-class fits. Apply no further scaling, resampling, calibration or tuning. Validate unit norms with absolute tolerance 1e-5 and zero relative tolerance. Scikit-learn internally converts labeled rows to float64 for L-BFGS optimization. The float32 cache remains unchanged.

Use `max_iter=500` and `tol=1e-4`. During development and validation, fail the fit on a scikit-learn `ConvergenceWarning` and preserve its diagnostic. Do not retry with altered settings. Record the effective configuration, environment and fitted iteration counts with the run.

For observed labels $C$ and logits $a_c=w_c^\top z(x)+b_c$, define

$$
p_c(x)=\frac{\exp(a_c)}{\sum_{j\in C}\exp(a_j)},\qquad
\hat y(x)=\arg\max_{c\in C}p_c(x).
$$

For $N$ rows, return exactly $N$ × $|C|$ finite, nonnegative probabilities without padding. Allow absolute error 1e-8 at the upper bound of one and in row sums (zero relative tolerance). Column $j$ corresponds to `classifier.classes_[j]` in ascending original ID order. Use the estimator’s predicted IDs or map argmax through that array.

Initially $|C|=9$. After the first batch containing $m$, refit with all ten observed classes, including the newly acquired examples. The closed-set classifier cannot predict $m$ before discovery, so its recall for that class is zero. One revealed example suffices for representation after refitting, with no guarantee of positive recall.

## Acquisition rules

Let $L,U$ be the current labeled set and pool. Each strategy returns an ordered batch of five distinct pool indices. Write $p_{(1)}\ge p_{(2)}$ for the two largest predicted probabilities.

| Strategy | Selection rule |
| --- | --- |
| Uniform random | Draw without replacement. At draw $j=1,\ldots,5$, each remaining candidate has probability $1/(\lvert U\rvert-j+1)$. |
| Least confidence | Maximize $1-p_{(1)}(x)$. |
| Margin | Minimize $p_{(1)}(x)-p_{(2)}(x)$. |
| Predictive entropy | Maximize $-\sum_{c\in C}p_c(x)\log p_c(x)$ with $0\log 0=0$. |
| Greedy k-center | Repeatedly maximize distance to the nearest current center, as defined below. |

For each uncertainty rule, rank the pool once using the same round's predictions and take the five highest-priority examples in order. Do not retrain within a batch. Row $i$ of the probability matrix corresponds to the original training ID at position $i$ in the supplied pool. Scoring requires finite entries in $[0,1]$ and checks row sums in the input precision with absolute tolerance 1e-8 and zero relative tolerance. Compute scores in at least float64. Entropy uses natural logarithms on positive entries only, without smoothing or normalization.

For greedy k-center, start with $B_0=\varnothing$. For $j=1,\ldots,5$, choose

$$
x_j\in\arg\max_{x\in U\setminus B_{j-1}}
\min_{s\in L\cup B_{j-1}}\lVert z(x)-z(s)\rVert_2,
\qquad B_j=B_{j-1}\cup\{x_j\}.
$$

For greedy k-center retain each candidate's minimum **squared** Euclidean distance to the current centers. Initialize from $L$, then take the elementwise minimum with distances to each newly selected center before choosing the next one. Remove selected rows and carry the remaining distances across batches. Squaring preserves the ranking. No labels are needed for these updates.

Compute squared distances by summing squared float64 coordinate differences in blocks of up to 512 candidate rows, one center at a time. This avoids subtracting nearly equal norms and requires no pairwise distance matrix. Keep the proposed distances separate until the state accepts the batch and both ordered index vectors match the proposal. A failed annotation leaves the committed distances intact and the batch available for retry.

For exactly equal priorities, use the dedicated tie-breaking generator to randomize selection and within-batch order among tied candidates. Preserve the actual order, including ties at the batch cutoff. Distinct priorities stay ordered without a tolerance. For uncertainty, permute the pool positions once per round and apply a stable priority sort. For k-center, draw uniformly among exact maximizers only when more than one exists. Uniform random sampling uses its own acquisition stream and preserves draw order.

## Run schedule

1. Fit from scratch on $L_0$ and evaluate at zero additional annotations.
2. Select and log the complete ordered batch. The state checks the remaining budget and requires five distinct, in-range members of $U$. Query the training oracle once, validate the response, append the ordered indices and corresponding labels to $L$ and remove the batch from $U$. Preserve acquisition order in the history.
3. Refit from scratch on the expanded labeled set and evaluate on the held-out test partition.
4. Repeat steps 2–3 for 20 rounds in total, continuing after discovery. Every run spends 100 additional labels and ends with 280 labeled and 49,720 unlabeled examples.

This gives 21 evaluations at budgets $b=0,5,\ldots,100$. The initial 180 labels are excluded from all acquisition costs.

The oracle retains no query history. The state rejects repeats before annotation and leaves the partition, history and counters unchanged on failure. The interface isolates labels for experimental use. It provides no security sandbox.

## Discovery outcomes

Let $q_i$ be the $i$th query in acquisition order. Define first-hit position $T=\min\{i\ge1:y(q_i)=m\}$ and completed-batch cost $D=5\lceil T/5\rceil$. The position is retrospective because labels arrive together.

Compute outcomes from the acquired labels only, after complete batches. Store `annotation_budget` (100) and mark `completed` only when all 100 labels have been acquired. Track discovery separately from completion. For a first hit at position 8, the discovery round is 2 and the cost is 10 throughout the rest of the run.

| History | discovered | Position, round, cost | Capped cost | right_censored |
| --- | --- | --- | --- | --- |
| Hit observed | true | $T$, $\lceil T/5\rceil$, $D$ | $D$ | false |
| No hit yet, budget remaining | false | All null | null | false |
| No hit at full budget | false | All null | 100 | true |

A hit at position 100 is a success in round 20. Both that hit and a **right-censored** miss have capped cost 100. Only the hit has observed discovery cost 100.

- **Discovery probability** at each completed budget $b$ is the fraction of all completed runs for the strategy with observed $D\le b$. Keep unsuccessful runs in the denominator.
- **Unsuccessful discovery rate** is the fraction without a hit by 100, equal to one minus discovery probability at 100.
- **Budget-capped discovery effort** is $\min(D,100)$ per run. Include 100 for censored runs when averaging and report the unsuccessful rate alongside it. Do not treat the cap as an observed hit.

### Theoretical random baseline

In a uniformly random ordering without replacement of $N=49{,}820$ pool examples with $M=5{,}000$ missing-class examples, the $M+1$ gaps around the hits share $N-M$ non-hits symmetrically. The expected first position is therefore

$$
E[T]=1+\frac{N-M}{M+1}=\frac{N+1}{M+1}
=\frac{49{,}821}{5{,}001}\approx 9.9622.
$$

This is a theoretical expectation for the uncapped position in a full random ordering. It is neither an experimental result nor the expected completed-batch cost.

For a pool of size $N$ containing $M$ missing examples, let $S(b)$ denote the probability of no hit after $b$ draws. Check the observed random discovery curve against the following distribution at completed budgets. For batch size $q$ dividing total budget $B$,

$$
S(b)=\prod_{j=0}^{b-1}\frac{N-M-j}{N-j},\quad
P(T\le b)=1-S(b),\qquad
E[\min(D,B)]=q\sum_{j=0}^{B/q-1}S(jq).
$$

Use $S(0)=1$ and $S(b)=0$ for $b>N-M$. The sum charges a batch when its starting pool has seen no earlier hit. The [metrics module](../src/al_discovery/metrics.py) uses log probabilities and a stable complement. These checks never inform acquisition.

## Classification and primary outcomes

The two primary outcomes are **budget-capped completed-batch discovery cost** (always report the unsuccessful discovery rate alongside it) and **normalized area under the test accuracy learning curve**. Evaluate all 10,000 held-out images in one prediction pass per checkpoint.

- Overall accuracy $A(b)$ is the fraction of correct predictions.
- Missing-class recall is $TP_m/(TP_m+FN_m)$. It is zero before discovery. Reject a reference set without any targets of class $m$.
- Macro F1 averages $2TP_c/(2TP_c+FP_c+FN_c)$ over original IDs 0 through 9 with zero for an undefined term.
- Optional represented-class accuracy excludes $m$ throughout the run. Reject an empty reference subset.

Integrate over all 21 actual budgets $0=b_0<\cdots<b_{20}=B=100$, including the starting evaluation. The curve may decrease.

$$
\mathrm{nAULC}=\frac{1}{B}\sum_{i=1}^{20}
(b_i-b_{i-1})\frac{A(b_i)+A(b_{i-1})}{2}.
$$

## Execution and analysis

One run is one strategy for one missing class and one seed. Execute the following studies separately in Google Colab.

| Study | Missing classes | Seeds | Strategies | Additional labels per run | Runs |
| --- | --- | --- | ---: | ---: | ---: |
| Computational pilot | Cat (ID 3) | 81 | 5 | 100 | 5 |
| Primary | All ten | 81, 42, 123, 2023, 2026, 17, 314, 512, 1024, 2025 | 5 | 100 | 500 |

The Phase 5 cat/81 diagnostic was separate from both. Keep pilot and primary records separate even for identical settings. D033 supersedes the earlier runtime-selected tiers and three- and five-seed targets. Pilot timing informs compute planning only. Never use test performance to tune settings, select strategies or change coverage.

### Statistical analysis

[D034–D036 and D066–D074](decision_log.md) govern the two primary outcomes.
Compare each nonrandom strategy with random within every missing-class and
seed pair. Average the signed differences over ten seeds per class and
over all 100 pairs overall. A negative cost difference saves annotations.
A positive nAULC difference improves accuracy area. Multiply nAULC differences
and interval limits by 100 for percentage points.

For [the fixed analysis settings](../configs/analysis.yaml), generate one
matrix of indices into the primary seed order above.

```python
indices = np.random.Generator(np.random.PCG64(81009)).integers(
    0, 10, size=(10000, 10), dtype=np.int64
)
```

Each row selects ten seeds with replacement. Share every draw across all
strategies, outcomes and fixed classes. For an overall replicate, average
the ten class differences within each seed, then average the selected
seed means with multiplicity. For a class replicate, use its own vector
of ten paired differences. Use linear quantiles at 0.025 and 0.975 for
95% percentile intervals. These paired effects and intervals are the
principal inference. Do not resample classes or individual runs, assign
significance labels or add hypothesis tests.

For relative improvement, divide the mean paired difference by the random
mean for the same subset and multiply by 100. Reverse the sign for cost
so that improvement is positive for both outcomes. Leave the field blank
for a zero denominator. As a sensitivity check, omit each seed in turn
across all classes and strategies and re-estimate the effects over the
remaining 90 pairs overall and nine per class.

Summarize each strategy overall and by class. Report sample size, mean,
sample SD (denominator $n-1$), median, linear quartiles and IQR (Q3 minus Q1)
for capped cost, nAULC, final accuracy, final missing-class recall, final
macro F1 and wall seconds. Include unsuccessful counts and rates. At each
of the 21 budgets report empirical discovery probability and classification
means and sample SDs. Keep censored runs in every denominator and leave
unobserved discovery values blank. Retain the paired identifiers for
descriptive study of discovery and classification. Such associations
cannot establish a causal effect. Uncertainty reflects only ten sampled
seed blocks with fixed classes, simulated annotation and one representation
on one dataset.

### Extended descriptive analysis

Phase 9G.2 implements [D078–D080](decision_log.md) on the same validated
primary records. At each budget, summarize cumulative acquired examples
of the original missing class by strategy overall and by class. Report
sample size, mean and sample SD, including zeros at initialization and
all later hits after discovery.

Within each strategy, relate negative capped completed-batch cost and
final cumulative missing-class count separately to final missing-class
recall, final accuracy and nAULC. For each variable subtract its mean
within each original missing class, pool the deviations across classes
and calculate one Pearson correlation. Use all 100 runs for this estimate.
For the discovered-only sensitivity, remove censored runs before computing
class means. For the rank sensitivity, use all runs and independently
rank each variable within each class with average ties before centering.
Count all retained observations and represented classes. A singleton
class contributes zero deviations. Leave the correlation blank for an
empty subset or zero pooled variation in either centered variable.
These exploratory associations support neither causal conclusions nor
additional hypothesis tests.

For each primary outcome and nonrandom strategy, omit one original class
at a time. Average the matched strategy-minus-random differences over
the nine remaining classes and all ten seeds. Retain capped misses and
report both unsuccessful rates. This complements the seed omissions.

Sum the [recorded components](#runtime-boundaries) across all checkpoints
and include initialization once. Bookkeeping is wall time minus the
measured total. Clamp negative residuals of at most 1e-9 seconds in
magnitude to zero, consistent with record validation. Reject larger
deficits. Compute component shares from strategy totals divided by total
wall seconds. Report the ratio and signed difference of mean wall seconds
against random. Leave ratios with zero denominators blank.

Compare unrounded mean wall time separately with mean nAULC, mean final
accuracy and mean capped cost, reporting the unsuccessful rate alongside
cost. Minimize time and cost and maximize accuracy and nAULC. Dominance
requires being at least as good on both objectives and strictly better
on one. Equal points therefore share membership. These frontiers describe
the recorded trade-offs and establish no statistical superiority.

### Publication outputs

The [publication workflow](../README.md#publication-figures-and-tables)
uses the validated analysis exports. Figure 1 shows completed-batch
discovery steps. Figure 2 and T04 show the primary paired effects and
bootstrap intervals. Figures 3–5 show the secondary trajectories and
class-specific results. Show absolute classification measures as
percentages and paired nAULC differences in percentage points.
Use original class order from airplane (0) through truck (9).

Figure 6 compares the three exploratory association methods for final
missing-class recall. Figure 7 and T05 show full estimates and the extrema
under each omission scheme. These ranges have no confidence level.
Figure 8 shows all recorded runtime components and the time–nAULC
frontier. T06 includes all three descriptive frontiers. Retain the
unsuccessful rates in T02 and T04 alongside capped costs.

Verify numerical agreement with the production inputs and review the
rendered artifacts before releasing curated outputs. Checksums link the
publication to a particular analysis directory but cannot authenticate
the original observations.

## Production entry requirements

Under [D054–D065](decision_log.md), preserve validation evidence, verify
storage recovery, freeze the reviewed source and scientific configurations,
and pass [production preflight](production_readiness.md) in the
[specified Colab CPU environment](reproducibility.md) before each study.
Use a single runtime. A replacement storage workflow requires independent
validation. These operational checks take place outside the timed experiments.

## Runtime boundaries

Initially execute sequentially on CPU. Scope the BLAS limit to one thread within execution and measure elapsed seconds with `time.perf_counter()`. Wall time starts with seeded split construction or verification and ends after the final discovery and area calculations. Cache loading, verification, Drive transfer, environment inspection, final record validation and writing are outside this interval. Record hardware and software versions and account for shared extraction costs separately where known.

- Initialization includes the independent state, oracle, stream and initial k-center distances.
- Fit time includes gathering labeled rows. Evaluation covers test prediction and metrics.
- Pool prediction includes gathering eligible rows. Record zero for random and k-center.
- Acquisition covers scoring and selection, including k-center distance updates and the immediate post-transition commit. Annotation covers the oracle and state transition.
- At zero budget record zero for selection, pool prediction and annotation. Wall time also includes loop and record assembly overhead.

## Validation and reporting

- Check normalization, probabilities, score direction, center updates, batch rounding, censoring, integration and the analytical baseline against independent fixtures. Verify isolation of test data and hidden labels, identical paired starts, deterministic streams and continued acquisition after a hit. Test the nine-to-ten-class transition and original prediction IDs with different withheld classes.
- Schema 1 records the effective configuration, source and feature manifest, environment, seed, PCG64 stream, split and run IDs, initial labeled rows, ordered queries and labels, evaluations, discovery, area and timings. Validate on completion, serialization and reconstruction. Keep pool probabilities transient.
- Require nine balanced initial classes, sorted initial IDs, unique in-range acquisitions disjoint from initialization and exact agreement between batches and histories. Check 21 checkpoints, five labels per round, 100 queries, 180 to 280 labeled and 49,820 to 49,720 eligible rows. Check observed IDs and counts, cumulative hits, pre-discovery recall, iteration counts, bounded finite metrics and nonnegative finite timings.
- Recompute the first hit, completed-batch cost, censoring and normalized area from ordered histories. A technical failure aborts execution. Retain every completed miss. Apply the corresponding size and budget checks to explicit synthetic fixtures.
- Report actual coverage, uncertainty and limitations, including finite seed coverage, simulated labels and reliance on one dataset and representation. Distinguish theoretical expectations from measured outcomes.

## Persistent study validation

The [study runner](../README.md#persistent-studies) schedules missing class, then seed, then strategy in YAML order. The five strategies share each seeded start and receive fresh mutable state and streams. Expected coverage is five runs and 105 evaluation rows for the pilot, then 500 runs and 10,500 evaluation rows for the separate primary study. A storage checkpoint is one entire completed run. An evaluation checkpoint is one fit and its test metrics within that run.

The immutable study manifest records schema version, study type and ID, UTC creation time, experiment SHA and its origin, extraction SHA as recorded by the cache, full feature metadata and its digest, effective study and classifier settings, expected count and ordered run-ID digest. Configuration, ordered schedule and manifest fingerprints use SHA-256 over sorted-key strict JSON. Run filenames include SHA-256 of the ASCII manifest fingerprint followed by the exact UTF-8 record bytes. The pilot and primary can share a run ID while having distinct membership digests.

Require the same manifest, including Python, NumPy, SciPy, scikit-learn, threadpoolctl, platform, machine and single-thread BLAS description, for every persistent operation. The creation timestamp remains fixed. Progress stores the current processor description where available, logical CPU count, update time and session elapsed seconds separately from the engine's wall time. These checks cannot guarantee identical floating-point execution on different hardware.

Reconstruct each stored record through schema 1 validation and verify its filename, unique scheduled identity, configuration, environment, regenerated initial indices and revealed labels. Compare every acquired label with the original training row. Compare paired accuracy, macro F1 and missing-class recall at round zero with absolute tolerance 1e-12 and zero relative tolerance. These checks operate outside acquisition. They do not replay classifier fits or prove that every stored prediction was correct.

Keep technical failures and interruptions separate from completed misses. Preserve the evidence on any integrity error. Rebuild summaries in schedule and round order only after all expected records pass. Use study type, study ID and run ID as the run key and append round number for evaluation rows. Keep missing discovery values blank and report both indicators so a hit at annotation 100 remains distinguishable from a censored miss. Use only complete, validated primary evidence for [statistical analysis](#statistical-analysis).

## Random baseline validation

D043–D048 specify a separate first-discovery diagnostic for D038. The [approved configuration](../configs/random_validation.yaml) fixes $N=49{,}820$, $M=5{,}000$, $q=5$ and $B=100$. No images, features, classifier fits or test data enter this diagnostic.

### Exact audit

Of the $\binom{N}{b}$ equally likely subsets of the first $b$ draws, $\binom{N-M}{b}$ contain no target. The exact reference therefore uses

$$
S(b)=\frac{\binom{N-M}{b}}{\binom{N}{b}},\qquad F(b)=1-S(b).
$$

Compute both as rational numbers before conversion to floating point. Survival is one at zero draws and zero once $b>N-M$. Compare the production CDF at **every integer** from 0 to 100, checking its range, boundaries, monotonicity and maximum absolute error of at most $10^{-12}$. Compare the production expected capped cost with the exact survival sum to absolute error at most $10^{-10}$.

The [random-ordering argument](#theoretical-random-baseline) gives an expected uncapped position of approximately 9.96220756. The expected capped completed-batch cost is approximately 12.17240487. The theoretical probability of a miss at 100 is approximately 0.00002523436426. This implies about 0.25234 and 25.23436 expected misses at the two simulation sizes. These values are analytical expectations. A mean over observed hits would exclude the censored tail.

### Simulation and accounting

Use NumPy `Generator(PCG64(SeedSequence(81007, spawn_key=key)))` with fixed keys. No other validation randomness is needed.

1. For 10,000 independent replications, key `(1, i)` starts replication $i$ (zero-based). Reset the ascending pool to IDs 0 through 49,819. Pass only eligible original IDs, batch size and the continuing generator to `select_random`. Verify five distinct eligible IDs. Only after selection, map IDs below 5,000 to binary target label 1 and the rest to 0. Remove each selected batch, retaining draw order for the history. Check all fields of `discovery_outcome` against independent label and batch accounting at each round.
2. With key `(2,)`, draw 1,000,000 independent values from SciPy `nhypergeom.rvs(M=49820, n=44820, r=1, ...)`. SciPy's `M` is the full population and `n` counts non-targets. Its variate $K$ counts non-targets before the first target. Thus $T=K+1$ and $P(K=k)=\binom{N-k-1}{M-1}/\binom{N}{M}$, since the remaining targets occupy later positions. This agrees with $S(k)-S(k+1)$. The small fixture enumerates all 45 possible target placements among ten positions.

For both methods a hit at $T\le B$ is observed in round $\lceil T/q\rceil$ and charged that entire batch. A miss has no observed position, round or cost, and contributes $B$ to capped cost. The first revealing batch fixes all later discovery indicators, so the sampler can stop after that batch. An early hit leaves `completed=false`. Do not construct experimental run records. Comparative experiments continue through the full budget to measure learning curves.

### Statistical review

At each $b=5,10,\ldots,100$ test the integer discovery count against $\mathrm{Binomial}(n,F(b))$ using SciPy's two-sided exact `binomtest`, where $n$ includes **all** replications of that method. Include zero in deterministic checks and curves with null p-values. Record raw and adjusted $\min(1,40p_{\rm raw})$ values. Review any raw value at or below $0.01/40=0.00025$. Bonferroni controls the family-wise error across both methods even though cumulative checkpoints are dependent.

Report signed empirical minus theoretical differences, absolute differences and probability Monte Carlo standard errors $\sqrt{F(b)S(b)/n}$. Compute empirical survival from survivor counts. For capped cost report the mean, sample standard deviation $s$ (denominator $n-1$), its mean's Monte Carlo standard error $s/\sqrt{n}$, the theoretical mean and their difference, alongside unsuccessful counts and rates. These descriptive measures add no acceptance criteria.

A flagged test calls for investigation. Chance can produce a discrepancy even with a correct implementation. A consistent result cannot rule out small or untested defects, particularly in the sparse tail. Preserve the [complete diagnostic evidence](../README.md#random-baseline-validation) and investigate accounting, parameterization, streams and software versions. Do not select another seed, alter the design or repeat until the checks pass. Distinguish statistical review from mathematical, invariant and technical failures. Neither simulation method supplies independent comparative study runs.

## Scientific integrity audit

D049–D053 require an [independent offline audit](scientific_integrity_audit.md) before comparative production execution. Run all five strategies for 20 rounds on paired synthetic inputs. Observe the actual fits, predictions, selections and annotations. Independently reconstruct membership, rankings, first hits, censoring, all checkpoint metrics and normalized area. Repeat in reverse strategy order in the same numerical environment.

Change hidden labels while preserving initialization and all replies through each tested checkpoint. Require the same ordered selections through the next query. Vary held-out labels and features separately throughout complete runs. Require identical training trajectories and acquisition stream consumption even when evaluation changes.

Require exact discrete agreement. Use zero relative tolerance and absolute tolerances of 1e-12 for float64 scores, probability reconstruction, classification metrics and area, and 5e-14 for float64 squared distances on these synthetic unit vectors. Keep the existing embedding and probability validity checks. Never use a tolerance to create a tie. The audit documents separation checks and numerical rationale.

All scientific integrity checks must pass before comparative production execution. Preserve and investigate failures. See the separate [Phase 7C integration evidence](validation_summary.md).
