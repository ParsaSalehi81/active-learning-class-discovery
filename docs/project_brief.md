# Project brief

## Background

The original 2023 university course project files were lost. The confirmed requirements were CIFAR-10, pretrained ResNet-18 feature extraction, one initially missing class, a comparison of uncertainty sampling with random selection, and measurement of both annotation effort to discovery and subsequent classification accuracy. No historical results are claimed.

## Redevelopment objectives

The new study will compare uncertainty, diversity and random selection under a common budget. Pairing strategies on the same initial examples will help isolate acquisition effects. Varying the missing class will show how much conclusions depend on the class chosen.

The primary study pairs five strategies within each of ten missing classes and ten fixed seeds. Measure completed-batch discovery cost capped at 100 labels, always accompanied by the unsuccessful discovery rate, and normalized area under the test accuracy curve. The separate cat/81 pilot estimates computing time. Its outcomes do not determine study coverage.

## Research questions

1. **RQ1** Which acquisition strategy discovers an initially missing class with the fewest annotations?
2. **RQ2** How does each acquisition strategy affect classification accuracy under the same annotation budget?
3. **RQ3** How does the identity of the missing class affect discovery efficiency?
4. **RQ4** Can diversity-based sampling outperform uncertainty-based sampling in missing-class discovery?

## Scope and exclusions

The [protocol](experimental_protocol.md) covers simulated pool-based annotation on CIFAR-10 with fixed features and a closed-set classifier. Discovery means acquiring the first example of the withheld class. Other datasets, feature fine-tuning, human annotation studies and explicit unknown-class prediction are outside scope.

## Expected deliverables

- A configurable Python implementation with automated validation and a Google Colab workflow.
- Reproducible run records with acquisition order, discovery outcomes, learning curves and timing.
- Curated figures, tables and a report addressing all four questions, including uncertainty and limitations.

## Definition of success

Complete the separate five-run computational pilot and all 500 prespecified primary runs, verify the scientific safeguards and account for every paired run, including censored discoveries. A reader should be able to reproduce the comparisons and understand the limits of the evidence. No strategy needs to win.

## Current status

Phase 4 completed CIFAR-10 ingestion, frozen ResNet-18 extraction and persistent cache verification in Colab. Phase 5 validated the baseline classifier and examined the cat/81 initialization in a separate diagnostic. Phase 6 implements paired initialization, independent random streams, all five acquisition strategies, simulated annotation, pool management and discovery accounting with synthetic tests. The single-run engine evaluates each fit and validates completed JSON records. Phase 6D adds the [study runner](../README.md#persistent-studies), immutable manifests, per-run recovery and complete-study CSV exports. Phase 6D used synthetic fixtures. The [decision log](decision_log.md) lists open choices.

Phase 7A adds an [independent check of the random baseline](experimental_protocol.md#random-baseline-validation) using exact combinatorics, the production sampler and a distribution reference. It requires only synthetic IDs. Offline checks cover the implementation. The Phase 7B handoff reports formal validation complete. Neither simulation contributes runs to the pilot or primary study, evaluates a classifier or establishes comparative performance.

Phase 7B adds an [independent synthetic integrity audit](scientific_integrity_audit.md) of all five strategies across the full budget. It checks access to labels and held-out data, paired starts, reproducibility, selection order and scientific outcomes. Passing all integrity checks is required before comparative production execution. The [validation summary](validation_summary.md) records subsequent real-embedding integration in Phase 7C and synthetic mounted Drive recovery in Phase 7D.

Phase 7E.1 provides a [Colab CPU specification](reproducibility.md) and [operational preflight](production_readiness.md). Real Colab preflight, pilot timing, primary execution and paired bootstrap analysis remain pending.
