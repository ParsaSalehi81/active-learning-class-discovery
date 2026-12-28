# Phase 7B scientific integrity audit

## Scope and review rule

The [approved decisions D049–D053](decision_log.md) require independent
checks of scientific behavior before comparative production execution.
A failure blocks that execution. Keep the failing input, assertion, environment
and diagnostic for review. The gate is procedural. No production code,
classifier settings, random streams or schedules change in this phase.

The threats include training on unrevealed answers, using evaluation feedback
to choose samples, mixing partition identities, giving strategies different
starts, carrying optimizer or random state across runs, and validating a wrong
result with the same calculation that produced it.

Run from the repository root in the existing environment.

```sh
.venv/bin/python -m pytest -q tests/integrity/test_scientific_integrity.py tests/integrity/test_leakage.py tests/integrity/test_independent_selection.py tests/integrity/test_independent_metrics.py
.venv/bin/python -m pytest -q
```

These commands use offline fixtures. The full suite includes earlier
small random-baseline checks. The Phase 7B handoff reports formal
Phase 7A validation complete. This audit neither repeats those simulations
nor infers their statistical results.

## Information flow reviewed in source

| Component | Permitted inputs and use | Boundary checked |
| --- | --- | --- |
| Data, features and cache | Split-local IDs, source targets for alignment, deterministic transforms and per-row normalization | Keep training and test rows separate. Full labels support validation. |
| Sampling and initialization | Training labels, missing ID and seed for the balanced split and stream setup | Only initial IDs, revealed labels and pool IDs enter learner state. |
| Experiment and state | Training rows by ID, ordered selections, revealed answers and budget | After initialization reveal only the selected batch through the training oracle. |
| Classifier | Labeled training features and corresponding revealed IDs | Fresh fixed-configuration fit at each checkpoint. Predict from feature rows only. |
| Acquisition | Eligible IDs with a dedicated generator, observed-class probabilities or training geometry as applicable | Exclude labels, oracle, missing ID and test data from strategy inputs. |
| Evaluation and discovery | Test rows and targets for metrics, acquired labels and missing ID for retrospective discovery | No feedback to training, ranking, budget, stream use or settings. |
| Records, study plan and runner | Recorded histories, trusted training rows, configuration, environment and paired starting metrics | Verify completion and alignment outside selection. Separate technical exceptions from completed misses. |

Source inspection covers the [production modules](../src/al_discovery/).
The runtime probes below begin with in-memory synthetic embeddings.
Record validation reuses production discovery and integration routines,
and study validation checks stored labels and starting metrics. Neither
reconstructs all predictions. The new references address this gap.

## Fixture and observations

[The fixture and probes](../tests/integrity/observe.py) use
`RunConfig(synthetic=True)`, empty cache metadata and the approved
[classifier YAML](../configs/classifier.yaml). A test-only PCG64 generator
seeded with 71081 draws ten shared standard normal 512-dimensional prototypes.
Within each split it shuffles balanced labels, adds 0.3 times the class
prototype to independent standard normal noise, normalizes each row and
stores float32 values. Training is generated first, then test. Both use
immutable arrays with int64 labels and original IDs.

| Quantity | Synthetic check |
| --- | --- |
| Training and held-out examples | 400 and 100, with 40 and 10 per original class 0–9 |
| Identity | (partition, row), with 500 distinct feature rows and separate storage |
| Initially missing ID and experiment seed | 3 and 81 |
| Initialization | 20 per represented class, 180 labeled and 220 eligible |
| Acquisitions | 20 ordered batches of five, including after any hit |
| Evaluation | 21 checkpoints from 0 to 100 additional annotations |
| Final membership | 280 labeled and 120 eligible |

The held-out ID 0 and training ID 0 are distinct. The audit checks exact
ordered training features at the estimator and pool prediction boundaries,
the training matrix at selection and held-out matrix identity at prediction.
It never requires disjoint numeric ID ranges.

The [shared forward runs](../tests/integrity/conftest.py) execute random,
least confidence, margin, entropy and k-center in protocol order. Scoped
pytest wrappers call through to production. They copy arrays into immutable
buffers or tuples at call time, serialize generator states and check inputs
before forwarding them. Live object identities are used only for lifetime
and call checks. No test schedules its own fit or query loop.

An independent PCG64(81) samples 20 IDs without replacement for each
represented class in ascending order. The sorted union and its complement
start the reference. Each five-ID selection must belong to the remaining
pool. Exactly one query must follow, returning the training labels in that
order. Append the batch and verified answers to tuples and filter the pool.
Compare every fit, state vector, counter, batch, cumulative target count and
completed record against these observations. The state class supplies no
expected transitions.

At each estimator entry verify fresh identity, no existing coefficients and
the approved parameters including disabled warm starts. Recompute softmax
from fitted coefficients and intercepts for held-out rows and uncertainty
pools. Match ordered columns to sorted observed original IDs and compare
held-out predictions with `classes_[argmax(p)]`. The held-out probability
pass is diagnostic only. The real evaluation remains active. Before a hit
there are nine classes and zero target recall. The first subsequent fit
includes all ten. No positive recall or monotone accuracy is required.

## Matched interventions and replay

- **Hidden training labels.** For each strategy use the reference pool after
  0, 5, 10 and 19 completed rounds. On a private copy, let the real seeded
  split finish first. Before the oracle copies the labels, add one modulo
  ten to every label in that reference pool. This changes exactly 220, 195,
  170 or 125 answers in both the cache path and the oracle's source. The
  initial rows and the entire reference prefix stay fixed. Applying the
  change this early also exposes premature reads during the prefix. Match
  predictions, states, selection inputs, generator states and ordered
  selections through the next decision. Require all five next answers to
  change. Subsequent divergence is legitimate.
- **Held-out data.** In separate runs rotate all test labels by one modulo
  ten or negate all held-out features. Preserve coverage, dtype, shape and
  unit norms. Require changed evaluation accuracy in both conditions and
  changed predictions only for the feature intervention. Match every
  training snapshot, batch, observed class, discovery field, stream state
  and applicable pool probability or distance vector across the full budget.
- **Fairness and replay.** Share the same read-only population, verify
  distinct learner and generator objects, and compare the entire starting
  state, predictions and metrics. Repeat the five runs in reverse order.
  Compare all scientific record fields, checkpoint membership, predictions
  and generator states exactly on the same host, excluding only elapsed
  seconds. Check NumPy's global random state before and after each run.

## Independent references and precision

1. Recreate each protocol PCG64 stream directly from seed 81 and the
   [documented spawn key](experimental_protocol.md#random-streams).
   Compare the complete state before and after each batch. Replay random
   draws without replacement. This checks stream alignment, while Phase 7A
   addresses the distribution.
2. Sort each float64 probability row in Python. Least confidence maximizes
   `1 - max(p)`. Entropy maximizes `-sum(p * log(p))` in nats over entries
   where p is positive. Margin minimizes the top-two gap. Apply the independent
   permutation followed by stable priority sorting, mapping positions back
   to eligible training IDs.
   Compare all scores and the ordered top five. Separate nine- and ten-column
   fixtures force ties among leaders and across the cutoff.
3. For each greedy pick recompute every eligible row's nearest squared
   Euclidean distance to **all** current centers, including earlier picks
   in that batch. Use float64 coordinate differences in blocks of eight
   candidates (at most 8 × 280 × 512 differences). Check ordered IDs and
   the full committed distance vector after every batch. A separate unit
   fixture combines a unique antipode and exact orthogonal ties. Draw only
   among multiple exact maxima.
4. Count correct predictions overall, on class 3 and on the other nine
   classes. Compute TP, FP and FN separately for IDs 0–9. Average
   `2 TP / (2 TP + FP + FN)` with zero for an undefined class term.
   Represented accuracy stays optional and is checked through its public
   function because schema 1 omits it. Sum each actual budget interval
   times the mean of adjacent reconstructed accuracies and divide by 100.
5. Find the first acquired 3 at one-based position T. Charge round
   `(T + 4) // 5` and five times that round. For boundary runs swap labels
   between the reference random path and unqueried rows after initialization,
   retaining 40 labels per class. Check first hits at 1, 5, 6, 49, 50, 51,
   95, 96, 99 and 100 and a complete miss. Only the miss is censored with
   null position, round and observed cost. Both final hit and miss cap at 100.

Discrete identities, orders, histories, counts and indicators require exact
agreement. All numerical tolerances below are absolute with zero relative
tolerance. The input norm limit remains 1e-5 for rounded float32 vectors.
For float64 probabilities, scores, metrics and area, 1e-12 allows small
differences in log, softmax and summation order over bounded inputs. Squared
distances on unit vectors are at most approximately four. A 5e-14 limit
allows rounding differences between the two 512-coordinate reductions.
These limits apply to these fixtures. Adjacent priorities through sixth
place and unique farthest-vs-runner-up gaps must exceed twice their respective
limits. A failed separation check requires review. Never group near ties or
accept a different ID within tolerance.

### Observed numerical separation

On the reviewed macOS arm64 run (Python 3.13.18, NumPy 2.5.5, SciPy
1.16.3, scikit-learn 1.6.1 and single-thread Accelerate), the smallest
adjacent gaps through the selection cutoff were approximately 1.18e-5 for
least confidence, 3.29e-7 for margin and 2.94e-6 for entropy. The largest
absolute score difference was 4.44e-16. The smallest k-center winning gap
was 2.62e-5 and the largest absolute committed distance difference was
1.55e-15. Reconstructed accuracy, recall and area agreed exactly, with a
maximum macro F1 difference of 2.22e-16. These observations describe the
five synthetic reference traces. They do not set acceptance thresholds.

## Traceability matrix

New test names refer to [integrity tests](../tests/integrity/).
The last rows identify earlier evidence retained in the full suite.

| Scientific requirement | Potential failure | Validation method | Supporting test | Acceptance criterion | Validation scope |
| --- | --- | --- | --- | --- | --- |
| Paired fairness | Different starts or budget | Compare common data, snapshots and schedule | `test_paired_runs` | Same initial rows, pool, labels, predictions, metrics and 21 budgets | New, five strategies |
| Valid histories | Repeats, skipped oracle, early stop | Reconstruct from ordered calls | `observe` in `test_paired_runs` | 20 distinct batches, 100 unique IDs, one reply per batch | New, all observed runs |
| Training isolation | Hidden or test rows, warm start, wrong IDs | Inspect estimator inputs, settings, classes and logits | `observe`, `test_probe_negative_controls` | 21 fresh aligned fits and correct class mapping | New, full runs |
| Hidden label isolation | Anticipate an answer | Change every remaining label | `test_hidden_suffix`, `test_hidden_channel_detected` | Same next decision, different next answers | New, 5 × 4 interventions |
| Test isolation | Evaluation steers selection or settings | Change labels or features separately | `test_held_out_intervention` | Evaluation changes, training and stream use agree | New, 5 × 2 interventions |
| Reproducibility | Shared state or stray random draw | Reverse order and check generator states | `test_reverse_replay`, `test_ordered_batches` | Exact scientific replay and unchanged global RNG | New, same environment |
| Ranking | Wrong direction, column or ID | Scalar scores and stable seeded ranking | `test_ordered_batches`, `test_supplied_priorities`, `test_seeded_cutoff` | Scores within 1e-12 and exact order | New, synthetic pools and fixtures |
| Geometry | Stale distances or excess draws | Exhaustive nearest centers at each pick | `test_full_greedy_geometry`, `test_mixed_center_ties` | Exact order and stream, distances within 5e-14 | New, 100 picks and tie fixture |
| Evaluation | Wrong denominator, class set or interval | Recount actual predictions and integrate | `test_checkpoint_reconstruction`, `test_supplied_classification`, `test_supplied_trapezoids` | Absolute error at most 1e-12 | New, 105 evaluations and fixtures |
| Discovery | Off-by-one, cap confuses success with failure | Force first-hit positions via label swaps | `test_discovery_boundaries`, `test_failure_at_full_budget` | Exact fields, technical error propagates | New, ten hits and miss |
| Source integrity | Swapped labels, wrong split, damaged arrays | Synthetic ingestion and cache validation | `test_data.py`, `test_features.py`, `test_cache.py` | Invalid inputs rejected | Existing, offline |
| Class and state guards | Incorrect transitions, non-atomic failure | Vary missing ID, reject invalid queries and fits | `test_sampling.py`, `test_classifier.py`, `test_state.py`, `test_oracle.py` | Original IDs and unchanged failed state | Existing, unit |
| Precision and retry | Near ties rounded, pending geometry reused wrongly | Close priorities, duplicate rows and retries | `test_acquisition.py`, `test_k_center.py` | Strict priority and reproducible retry | Existing, unit |
| Run and persistence | Invalid history, interruption recorded as miss | Corruption, short interventions, recovery and exports | `test_experiment.py`, `test_records.py`, `test_study.py`, `test_summary.py` | Reject invalid evidence, recover valid runs | Existing, synthetic integration |
| Earlier accounting | Undefined F1, incomplete history, lost misses | Boundary and empirical curve checks | `test_metrics.py`, `test_discovery.py` | Fixed classes and correct censoring | Existing, unit |

## Sensitivity and limits

Negative controls require the audit to reject an already labeled ID, a
rotated label vector, a single eligible or held-out feature substituted
into a fit, direct column-to-ID mapping across the class gap, and a macro F1
perturbation of 1e-6. A test-only closure reverses a random batch based on
unavailable labels while preserving RNG use. The matched comparison must
detect this. A forced area calculation failure after 100 non-target
annotations must raise instead of returning a censored record.

This is evidence for one synthetic population, internal missing ID and
experiment seed in a controlled environment. The intervention starts after
split construction. It cannot detect all earlier copies, unused reads,
dependencies invariant to these changes or unexercised code paths. The
probes share NumPy and the fitted estimator with production and do not
independently solve the optimization problem. Instrumented times have no
pilot interpretation. No universal leakage guarantee, cross-hardware
reproducibility or real-data performance follows. The [Phase 7C summary](validation_summary.md)
covers subsequent real cache and partition integration checks. The real pilot,
comparative study and subsequent analysis remain outside this audit.
