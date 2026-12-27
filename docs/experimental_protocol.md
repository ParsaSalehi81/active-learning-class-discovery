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

- **Discovery probability** at each completed budget $b$ is the fraction of all runs for the strategy with observed $D\le b$. Keep unsuccessful runs in the denominator.
- **Unsuccessful discovery rate** is the fraction without a hit by 100, equal to one minus discovery probability at 100.
- **Budget-capped discovery effort** is $\min(D,100)$ per run. Include 100 for censored runs when averaging and report the unsuccessful rate alongside it. Do not treat the cap as an observed hit.

### Theoretical random baseline

In a uniformly random ordering without replacement of $N=49{,}820$ pool examples with $M=5{,}000$ missing-class examples, the $M+1$ gaps around the hits share $N-M$ non-hits symmetrically. The expected first position is therefore

$$
E[T]=1+\frac{N-M}{M+1}=\frac{N+1}{M+1}
=\frac{49{,}821}{5{,}001}\approx 9.9622.
$$

This is a theoretical expectation for the uncapped position in a full random ordering. It is neither an experimental result nor the expected completed-batch cost.

## Classification and runtime

At each checkpoint use all 10,000 test examples. Compute one-vs-rest counts for each of the ten fixed labels.

- **Overall accuracy** $A(b)$ is the fraction of correct test predictions.
- **Missing-class recall** is $TP_m/(TP_m+FN_m)$. It is zero before discovery, including at initialization.
- **Macro F1** is $\frac{1}{10}\sum_{c=1}^{10}2TP_c/(2TP_c+FP_c+FN_c)$ with classes indexed from 1 to 10 for notation. Include the missing class even when its F1 is zero.
- **Area under the accuracy learning curve** summarizes $A(b)$ over the full additional budget from 0 to 100. Use the same 21 checkpoints and a prespecified integration and scaling convention for every run.
- **Computational runtime** measures elapsed time under consistent timing boundaries. Record hardware, software versions and any shared feature extraction costs so pilot estimates and comparisons are interpretable.

## Execution tiers

One run is one strategy for one missing class and one seed. Use paired seeds across strategies. The target covers all ten missing classes for seeds `[81, 42, 123]`. The extended tier uses `[81, 42, 123, 2023, 2026]`.

| Tier | Missing classes | Seeds | Strategies | Runs |
| --- | ---: | ---: | ---: | ---: |
| Pilot | 1 | 1 | 5 | 5 |
| Minimum | 3 | 3 | 5 | 45 |
| Target | 10 | 3 | 5 | 150 |
| Extended | 10 | 5 | 5 | 250 |

Measure pilot runtime in Google Colab with cat (original ID 3) withheld and seed 81. The Phase 5 classifier diagnostic already examined this initialization separately from comparative strategy runs. Select and document the feasible tier using computational constraints **before inspecting comparative strategy performance**. Never use test outcomes to choose the tier, tune the model or select a strategy.

## Validation and reporting

- Require automated mathematical checks for normalization, probability and score calculations, selection direction, center updates, batch rounding, censoring and metric values on known examples.
- Require behavioral checks for split isolation, hidden-label protection, identical paired starts, seed reproducibility, unique acquisitions, pool conservation, fixed budgets and continued acquisition after a hit.
- Test the nine-to-ten-class transition with different withheld label IDs, including the prediction mapping, zero pre-discovery recall and fixed ten-class macro F1.
- Use structured JSON per run for configuration, environment, seeds, stream and split IDs, ordered acquisitions, discovery outcomes, evaluations and timing. Use CSV for summary tables. Serialization and reporting are deferred. Compare strategies within matched class and seed pairs. Report class-specific outcomes alongside aggregate comparisons.
- Retain all unsuccessful discoveries. Report uncertainty, actual coverage and limitations, including limited seeds, simulated labels and reliance on one dataset and representation. Distinguish theoretical expectations from measured outcomes.
