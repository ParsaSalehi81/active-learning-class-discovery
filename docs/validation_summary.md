# Validation history and limits

The researcher and supervisor supplied the observations below for the
redevelopment. They describe earlier validation runs. This local implementation
did not repeat the formal simulation, inspect the real cache or verify external
artifacts. Raw outputs remain externally retained. The repository contains
code, tests, protocol and this summary. None of these observations describes
the lost 2023 results, a comparative pilot or a primary study.

## Phase 7A · Random baseline

At source `8d99fa1f85af2b75845cf6e1ad76dfd70370dab3`, validation
`random-baseline-v1` used master seed 81007. The [analytical survival
sum](experimental_protocol.md#random-baseline-validation) gave expected
capped completed-batch cost **12.172404870974397**.

| Method | Replications | Observed mean capped cost | Unsuccessful discoveries |
| --- | ---: | ---: | ---: |
| Production sampler | 10,000 | 12.228 | 0 |
| Negative hypergeometric reference | 1,000,000 | 12.18788 | 29 |

Forty tests at family-wise significance 0.01 and individual review threshold
0.00025 yielded zero statistical discrepancies requiring investigation.
Misses contribute 100 to the mean. Sparse tail events limit sensitivity.
This diagnostic addresses first discovery under random ordering only.

## Phase 7B · Scientific integrity

The [synthetic audit](scientific_integrity_audit.md) added 68 tests, bringing
the reported total to 861 passing tests. It exercised five strategies across
20 rounds. All 20 hidden-label and 10 held-out-data interventions passed,
as did the independent metric and k-center checks. Evidence applies to the
tested fixtures, intervention points and numerical environment.

## Phase 7C · Real embeddings

The reported experiment code was `5317de293baa8114a43dd554206b4d64594a78ff`
with tree `b77bd2aceec44afa3c931f702c7ce3c9669622fa`. Extraction used
`c21344c767f764660385974d31673963cfad77df`. SHA-256 of the original
`metadata.json` bytes was
`b3b0358c5637e2690b2b2250b2055a8031d17d7e0eaae3e7eff9a9d0ec57f0f7`.
The canonical JSON manifest fingerprint is a separate identity.

Training and test embeddings were float32 matrices of shape (50000, 512)
and (10000, 512) with balanced counts for all ten classes. The maximum
observed embedding norm error was 1.1920928955078125e-07.

| Reproduced baseline diagnostic | Observed value |
| --- | ---: |
| Missing original class ID | 3 |
| Seed | 81 |
| Initially labeled / eligible | 180 / 49,820 |
| Classifier iterations | 13 |
| Accuracy | 0.6783 |
| Represented accuracy | 0.7536666666666667 |
| Missing-class recall | 0.0 |
| Macro F1 | 0.6421011964712264 |

All five acquisition interfaces returned eligible proposals. A deliberately
controlled annotation batch verified the nine-to-ten-class transition.
Colab reported 861 passing automated tests. The controlled batch supplies
no estimate of natural discovery time or comparative performance.

## Phase 7D · Mounted Google Drive

At source `5317de293baa8114a43dd554206b4d64594a78ff`, the reported
disposable fixture had 300 training and 20 test examples. Mounted Drive
validation passed. The uninterrupted reference completed five runs and
105 fits. After deliberate interruption at two completed runs, partial
evidence survived an explicit remount. Recovery executed exactly three
remaining runs and 63 fits. A second resume executed zero experiments.
All five recovered scientific histories matched the uninterrupted reference
excluding timing.

Same-mount writer exclusion, stale progress reconstruction, incompatible
configuration rejection, corrupted CSV detection, summary regeneration
without fitting, corrupted experimental record detection and final Drive
remount validation all passed. Cross-host locking and durability under
arbitrary runtime termination remain unproven.

## Phase 7E · Pending

Phase 7E.1 implements the offline checks. The [focused tests](../tests/test_preflight.py)
exercise controlled environments, synthetic Git evidence, temporary arrays,
storage fault injection and blocked execution. Local inspection and the
missing-cache negative check cannot qualify Colab. The reviewed post-merge
commit, real Colab CPU preflight with the original cache, review of the
retained report and authorization for comparative execution remain pending.
