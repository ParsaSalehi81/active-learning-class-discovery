# Project brief

## Background

The original 2023 university course project files were lost. The confirmed requirements were CIFAR-10, pretrained ResNet-18 feature extraction, one initially missing class, a comparison of uncertainty sampling with random selection, and measurement of both annotation effort to discovery and subsequent classification accuracy. No historical results are claimed.

## Redevelopment objectives

The new study will compare uncertainty, diversity and random selection under a common budget. Pairing strategies on the same initial examples will help isolate acquisition effects. Varying the missing class will show how much conclusions depend on the class chosen.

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

Complete the tier selected from pilot timing, verify the scientific safeguards and account for every paired run, including censored discoveries. A reader should be able to reproduce the comparisons and understand the limits of the evidence. No strategy needs to win.

## Current status

Phase 4 completed CIFAR-10 ingestion, frozen ResNet-18 extraction and persistent cache verification in Colab. Phase 5 validated the baseline classifier and examined the cat/81 initialization in a separate diagnostic. Phase 6 implements paired initialization, independent random streams, all five acquisition strategies, simulated annotation, pool management and discovery accounting with synthetic tests. Experiment execution, pilot timing and analysis remain pending. The [decision log](decision_log.md) lists open choices.
