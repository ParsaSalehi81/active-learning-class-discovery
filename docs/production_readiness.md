# Production readiness checklist

**Pending real Colab validation.** D053 and D054–D065 require an operational
gate before both pilot and primary execution. The study runner does not call
the gate. A passing technical report alone cannot authorize a comparison.

## Local inspection

From the repository root, run the following in the existing development environment.

```sh
.venv/bin/python scripts/check_environment.py --help
.venv/bin/python scripts/check_environment.py inspect
.venv/bin/python -m pytest -q tests/test_preflight.py
```

Inspection compares the local runtime and source with the reference.
It skips cache reads and storage probes. It writes no report unless given
`--report`. Environment and source differences appear as warnings, and
`ready` is always false. A broken profile or scientific configuration fails
inspection. The focused tests use temporary inputs and run no comparisons.

## Source freeze

1. After review and merge, record the full 40-hex experiment commit
   independently and freeze the four scientific YAMLs, production profile
   and direct pins at that commit. Do not select a commit based on outcomes.
   Record the trusted SHA as `SOURCE_COMMIT` outside the source tree.
2. In Git, require matching HEAD and clean tracked and untracked inputs under
   `src/`, `scripts/`, `configs/`, `requirements/`, `pyproject.toml` and
   `requirements.txt`. Preflight disables optional Git locks and checks
   live file bytes against the corresponding blobs.
3. For an archive without Git, independently verify the repository and
   commit before running downloaded code. Retain the original commit object
   body and the complete recursive GitHub tree listing. Supply an external
   JSON file via `--snapshot-evidence`. It must contain exactly
   `commit_base64` (base64 of the raw commit body, including all headers,
   signatures and final newlines) and `blobs` (all regular file entries
   from the recursive tree, each with repository-relative `path`, string
   `mode` and blob `sha`). Exclude directory entries. Reject truncated
   listings. Modes 100644 and 100755 are supported. No tokens or HTTP
   headers belong in evidence.

A trusted independent Git checkout can prepare the equivalent evidence
offline. Set `SNAPSHOT_EVIDENCE` to an unused external filename. Run in that
checkout using the independently reviewed SHA, before transferring evidence
to the snapshot runtime.

```sh
python - "$SOURCE_COMMIT" "$SNAPSHOT_EVIDENCE" <<'PY'
import base64
import json
import re
import subprocess
import sys

commit, destination = sys.argv[1:]
if not re.fullmatch("[0-9a-f]{40}", commit):
    raise ValueError("Supply the full reviewed lowercase commit")
body = subprocess.check_output(["git", "cat-file", "commit", commit])
listing = subprocess.check_output(["git", "ls-tree", "-rz", commit])
blobs = []
for row in listing.rstrip(b"\0").split(b"\0"):
    header, path = row.split(b"\t", 1)
    mode, kind, sha = header.decode().split()
    if kind != "blob" or mode not in ("100644", "100755"):
        raise ValueError("Unsupported tree entry")
    blobs.append(dict(path=path.decode(), mode=mode, sha=sha))
with open(destination, "x", encoding="utf-8") as file:
    json.dump(dict(commit_base64=base64.b64encode(body).decode(), blobs=blobs), file)
PY
```

Preflight recomputes the Git commit ID, rebuilds the root tree using the
recursive blob list and rehashes the live files in the scope above. Extra,
missing, changed or symlinked inputs fail. Generated `__pycache__`,
`al_discovery.egg-info` directories and Finder metadata are excluded from
the byte scan. Use a fresh trusted extraction without stale bytecode. The
external evidence file alone cannot establish trust in the reviewed SHA
or in the checker itself. Keep it private since it can include author data.

## Before each study and after runtime changes

- Review the [supplied validation evidence](validation_summary.md) and
  preserve all unsuccessful attempts. Require passing integrity checks
  and successful recovery validation for the intended storage workflow.
  Independently validate any alternative before production.
- Confirm an actual Colab CPU session and the [approved stack](reproducibility.md).
  Importing the Colab module provides only a runtime indicator.
  Confirm the runner imports the same frozen project in a fresh process.
  Keep one runtime and writer across execution, audits and exports.
- Use the original verified cache. Supply an existing dedicated output
  directory outside the cache, with separate `pilot/` and `primary/`
  namespaces. Confirm the intended mount, account quota, memory and backup
  destination. Set `REPORT` to a new file in an existing evidence directory
  outside both roots and the reviewed source. Never reuse report names.
- From the frozen repository root, use the following command for a Git
  checkout. For an archive add `--snapshot-evidence "$SNAPSHOT_EVIDENCE"`
  to the same command. No editable install is required by this script if
  the dependencies are already present.

```sh
python scripts/check_environment.py preflight \
  --profile configs/production_environment.yaml \
  --cache-root "$CACHE_ROOT" --output-root "$OUTPUT_ROOT" \
  --expected-commit "$SOURCE_COMMIT" --report "$REPORT"
```

## Decision and retention

Schema 1 strict JSON records `timestamp_utc`, `mode`, `checks`, `warnings`,
`failures`, `blockers` and `ready`. Each check gives its stable ID, description,
mandatory flag, status, expected and observed values and diagnostic. Unknown
values use null. Inspect `source` for method, commit and tree, `profile` for
input digests, `package.*` for version pairs, `blas` for scoped execution,
`configurations` for hashes and counts, `cache` for both identities and
partition details, and `storage` and `resources` for mount observations.

| Check | Interpretation |
| --- | --- |
| Profile, source and exact scientific settings | Mandatory. Include a verified experiment SHA and both distinct schedules. |
| Python, system, architecture, Colab module, packages, CPU controls and both scoped BLAS descriptions | Mandatory. Resolve version or thread mismatches without automatic changes. |
| Cache and storage | Mandatory. Require original inputs, publication, read-back, same-directory replacement, writer exclusion, release and probe cleanup. |
| Platform description and resource observations | Advisory. Review warnings before proceeding. Linux reports MemAvailable, macOS reports free pages. Filesystem free space can differ from Drive quota. No approved numeric minimum exists. |

Exit 0 means successful inspection or passing production checks. Exit 1
signals blocking findings or report failure. Usage errors exit 2. Require
production mode, exit 0, retained evidence, `ready: true`, review of all
warnings and supervisor authorization before following the [runner
instructions](../README.md#running-and-resuming-in-colab). A missing or
unverified mandatory check blocks execution. Stop on failure, retain the
report and any partial evidence, investigate and repeat with a fresh report
only after resolution. Preserve previous reports even when the issue is fixed.

## Storage and recovery

The probe uses a new disposable child of the output root. It tests two
independent opens on that mount. It never audits existing study contents.
A successful probe cannot guarantee cross-host locking, synchronization
latency, future quota, atomicity under every fault or durable writes after
abrupt termination. A failed cleanup may leave a disposable directory.
Investigate it separately from study recovery.

Back up immutable inputs and complete study directories independently.
Verify copies after remount. After interruption, preserve diagnostics and
originals, confirm that no other writer remains and repeat preflight.
Use [validated recovery](../README.md#storage-and-recovery) with the same
source origin, environment, manifest, study type and ID. Never edit records
or a manifest to force resume. Preserve misses. Restore only verified
backups, resume missing runs and audit regenerated summaries. Review kernel,
binary, source, configuration, cache or mount changes before continuing.
Repeat relevant validation when equivalence is uncertain. Obtain approval
before changing methods or the frozen environment. Pilot timing never
changes primary coverage.
