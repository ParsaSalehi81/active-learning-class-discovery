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

Only split construction may use class membership to create this starting partition. Keep hidden labels and missing-class identity out of acquisition inputs. The annotation simulator reveals ground-truth training labels only for the completed batch. Keep test inputs and labels isolated from training, acquisition, preprocessing decisions and model or strategy selection.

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

For each uncertainty rule, rank the pool once using the same round's predictions and take the five highest-priority examples in order. Do not retrain within a batch.

For greedy k-center, start with $B_0=\varnothing$. For $j=1,\ldots,5$, choose

$$
x_j\in\arg\max_{x\in U\setminus B_{j-1}}
\min_{s\in L\cup B_{j-1}}\lVert z(x)-z(s)\rVert_2,
\qquad B_j=B_{j-1}\cup\{x_j\}.
$$

Each new center immediately affects the next Euclidean distance calculation. No labels are needed for this update. Fix tie-breaking before execution and preserve the actual selection order.

## Run schedule

1. Fit from scratch on $L_0$ and evaluate at zero additional annotations.
2. Select and log the ordered batch, then reveal all five labels together. Remove the batch from $U$ and add it to $L$.
3. Refit from scratch on the expanded labeled set and evaluate on the held-out test partition.
4. Repeat steps 2–3 for 20 rounds in total, continuing after discovery. Every run spends 100 additional labels and ends with 280 labeled and 49,720 unlabeled examples.

This gives 21 evaluations at budgets $b=0,5,\ldots,100$. The initial 180 labels are excluded from all acquisition costs.

## Discovery outcomes

Let $q_i$ be the $i$th query in acquisition order. Define first-hit position $T=\min\{i\ge1:y(q_i)=m\}$ and completed-batch cost $D=5\lceil T/5\rceil$. For example, a first hit at position 7 costs 10 annotations. The position is retrospective because labels arrive together.

If no hit occurs by 100, record both outcomes as **right-censored at 100**. Store the observation limit and a separate discovery indicator. A hit in the last batch is a success even though its cost equals the censoring limit.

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

One run is one strategy for one missing class and one seed. Use paired seeds across strategies. The target covers each CIFAR-10 class once as the missing class for each of three seeds.

| Tier | Missing classes | Seeds | Strategies | Runs |
| --- | ---: | ---: | ---: | ---: |
| Pilot | 1 | 1 | 5 | 5 |
| Minimum | 3 | 3 | 5 | 45 |
| Target | 10 | 3 | 5 | 150 |
| Extended | 10 | 5 | 5 | 250 |

Measure pilot runtime in Google Colab. Select and document the feasible tier using computational constraints **before inspecting comparative strategy performance**. Never use test outcomes to choose the tier, tune the model or select a strategy.

## Validation and reporting

- Require automated mathematical checks for normalization, probability and score calculations, selection direction, center updates, batch rounding, censoring and metric values on known examples.
- Require behavioral checks for split isolation, hidden-label protection, identical paired starts, seed reproducibility, unique acquisitions, pool conservation, fixed budgets and continued acquisition after a hit.
- Test the nine-to-ten-class transition with different withheld label IDs, including the prediction mapping, zero pre-discovery recall and fixed ten-class macro F1.
- Record seeds, split IDs, configuration, acquisition order and evaluation history. Compare strategies within matched class and seed pairs. Report class-specific outcomes alongside aggregate comparisons.
- Retain all unsuccessful discoveries. Report uncertainty, actual coverage and limitations, including limited seeds, simulated labels and reliance on one dataset and representation. Distinguish theoretical expectations from measured outcomes.
