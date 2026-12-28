# Reproducibility

## Development and comparative execution

Follow the [development setup](../README.md#local-development) in a separate
environment. [pyproject.toml](../pyproject.toml) defines general installation
for Python 3.10 or later, pins scikit-learn and allows broader versions of
other dependencies. [requirements.txt](../requirements.txt) still selects
the editable project with its test extra. A local macOS inspection can
legitimately report a different architecture, Accelerate or other versions.
Keep the developer environment intact.

The researcher and supervisor reported the following **verified Google Colab
CPU reference** for comparative execution. Python **3.13.18** is an
interpreter requirement. The [profile](../configs/production_environment.yaml)
points to [the authoritative direct pins](../requirements/colab-cpu.txt).
The checker reads these exact versions from that file, requires the complete
package set and rejects duplicate pins. The focused specification test checks
the supplied reference and the general classifier pin.

| Distribution | Observed version |
| --- | --- |
| numpy | 2.4.6 |
| scipy | 1.16.3 |
| scikit-learn | 1.6.1 |
| torch | 2.14.1+cpu |
| torchvision | 0.29.1+cpu |
| Pillow | 13.0.0 |
| PyYAML | 6.0.5 |
| matplotlib | 3.10.0 |
| pytest | 9.2.0 |
| threadpoolctl | 3.8.0 |

Check each installed distribution and the imported versions of NumPy, SciPy,
scikit-learn, torch, torchvision, Pillow, PyYAML and threadpoolctl. Preserve
the literal `+cpu` local versions. A missing suffix or a different imported
binary fails production. Provisioning may require a separate trusted PyTorch
CPU wheel index for the two CPU builds. Confirm interpreter and wheel availability
independently. No fresh resolution, installation or index test was performed
for Phase 7E.1. This specification omits transitive hashes, system libraries,
wheel build details and host provisioning. It cannot reconstruct an entire
Colab image.

Preserve scikit-learn 1.6.1 with SciPy 1.16.3. During fitting, scikit-learn
passes deprecated L-BFGS-B `disp` and `iprint` options. SciPy warns of removal
in 1.18.0. Keep the warning visible and review any future migration separately.
A convergence warning remains a fitting failure. Preflight performs no fit.

## Runtime and persistent compatibility

Require Linux x86_64, sequential CPU execution and one BLAS thread. The two
observed backend descriptions are `openblas 0.3.29.dev` and
`openblas 0.3.31.188.0`. The gate compares both with the runner's sorted
description and checks live thread counts inside its scoped control. The
context restores prior limits. Physical GPU availability alone says nothing
about use. Comparative execution works on CPU NumPy arrays with scikit-learn.
The gate checks the CPU builds, torch default device and disabled scikit-learn
array API dispatch. Extraction's separate `auto` setting stays unchanged.

The observed platform was `Linux-6.6.159+-x86_64-with-glibc2.39`. Review
platform drift. Even a changed kernel description can prevent resume.
[Manifest compatibility](experimental_protocol.md#persistent-study-validation)
requires exact equality of Python, NumPy, SciPy, scikit-learn, threadpoolctl,
platform, machine and scoped BLAS description, along with source identity
and origin, feature metadata, settings, schedule and study identity. Passing
preflight does not certify compatibility with an existing study. Processor
details, logical CPU count, available memory and disk vary. No new hardware
minimum applies. Host resources and floating-point reproducibility across
machines remain uncertain.

## Inputs and identities

- Freeze the reviewed **experiment** SHA after merge, independently of
  extraction and past validation commits. Use the [checkout or snapshot
  procedure](production_readiness.md#source-freeze). Preserve verification
  evidence separately. A commit must be supplied from a trusted review.
- The report includes SHA-256 of exact YAML bytes and of sorted-key strict
  JSON settings for each of the four configurations. Feature settings describe
  the validated YAML, including the configured extraction policy and paths.
  The loader uses a CPU override for validation only. Classifier settings
  include all approved defaults. Each study uses the runner's effective
  dataclass mapping including its resolved classifier. Formatting changes
  can change file hashes alone. Review any change before execution.
- Preserve the original feature cache from extraction commit
  `c21344c767f764660385974d31673963cfad77df`. Before loading, verify the
  [recorded byte digest](validation_summary.md#phase-7c--real-embeddings)
  of `metadata.json`. The separate `feature_manifest_sha256` hashes the
  parsed metadata with the existing sorted JSON encoding. Even a whitespace
  change can invalidate the byte identity while preserving this fingerprint.
- [load_cache](../src/al_discovery/cache.py) verifies the schema, representation,
  partition specifications and six checksums. Read-only maps hold float32
  features of shape (50000, 512) and (10000, 512), int64 original indices
  in order and int64 labels with 5,000 and 1,000 per class respectively.
  Finite values and L2 norms use 1,024-row blocks, absolute tolerance 1e-5
  and zero relative tolerance. Preflight neither rebuilds the cache nor
  rechecks the underlying images. Preserve the trusted originals.

## Schedule and records

In YAML order iterate class, seed, then strategy. The pilot uses cat/81.
The primary uses IDs 0–9 and seeds 81, 42, 123, 2023, 2026, 17, 314, 512,
1024 and 2025. All five strategies share each start. The split uses PCG64
seeded directly. Acquisition and tie-breaking use separate PCG64 streams
with [fixed spawn keys](experimental_protocol.md#random-streams). Start with
20 examples per represented class, then acquire 20 batches of five through
100 labels even after discovery. Each run has 21 evaluations. Preserve
all 5 pilot runs (105 evaluations) separately from all 500 primary runs
(10,500 evaluations). Count every unsuccessful discovery.

Only the runner binds actual split IDs, ordered run IDs, seeds and histories
to immutable manifests. Preflight verifies schedules without sampling.
Keep [external validation evidence](validation_summary.md), approved source,
preflight reports, original manifests, records, failures and verified backups
under versioned or immutable retention. Record the runtime and storage context
separately without credentials. Preserve unsuccessful and interrupted attempts.
