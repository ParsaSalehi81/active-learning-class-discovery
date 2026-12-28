"""Orchestrate offline checks without starting or resuming experiments."""

from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from .preflight_checks import Check
from .preflight_environment import (
    PROFILE,
    _MODULES,
    check_environment,
    check_packages,
    check_profile,
    inspect_environment,
)
from .preflight_io import check_feature_cache, check_resources, check_storage
from .preflight_source import check_configurations, check_source

Mode = Literal["inspect", "preflight"]
_REQUIRED = {
    "profile", "python", "system", "machine", "colab_module", "cpu", "blas",
    "source", "configurations", "cache", "storage",
    *(f"package.{name}" for name in _MODULES),
}


def summarize(mode: Mode, checks: list[Check]) -> dict:
    """Fail closed on omitted, duplicated, failed or unverified requirements."""
    ids = [check.id for check in checks]
    missing = sorted(_REQUIRED.difference(ids))
    warnings = [check.id for check in checks if check.status == "WARN"]
    failures = [check.id for check in checks if check.status == "FAIL"]
    blockers = [
        check.id for check in checks
        if (check.mandatory or check.id in _REQUIRED) and check.status != "PASS"
    ]
    blockers.extend(missing)
    if len(set(ids)) != len(ids):
        blockers.append("duplicate_check")
    return {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "checks": [asdict(check) for check in checks],
        "warnings": warnings,
        "failures": failures,
        "blockers": blockers,
        "ready": mode == "preflight" and not blockers and not failures,
    }


def run_preflight(
    mode: Mode, *, profile: Path = PROFILE, expected_commit: str | None = None,
    snapshot_evidence: Path | None = None, cache_root: Path | None = None,
    output_root: Path | None = None,
) -> dict:
    """Inspect locally or perform mandatory checks on explicitly supplied roots."""
    if mode not in ("inspect", "preflight"):
        raise ValueError("Invalid execution mode")
    profile_check, reference, pins = check_profile(profile)
    checks = [profile_check, check_source(expected_commit, snapshot_evidence)]
    host = inspect_environment()
    if reference is None:
        if pins:
            checks.extend(check_packages(pins, host))
        checks.extend([
            Check("environment", "Runtime observation", "NOT_CHECKED", pins,
                  host, "Fix the production profile first"),
            Check("cache", "Frozen feature cache", "NOT_CHECKED",
                  "Valid profile required", diagnostic="Fix the profile first"),
        ])
    else:
        checks.extend(check_environment(reference, pins, host))
        checks.append(check_feature_cache(
            cache_root if mode == "preflight" else None, reference
        ))
    checks.append(check_configurations())
    if mode == "inspect":
        # A development difference is informational. Configuration errors
        # and a broken profile still fail local inspection.
        checks = [
            replace(check, status="WARN")
            if check.status == "FAIL" and check.id not in {"profile", "configurations"}
            else check for check in checks
        ]
        output_root = None
    checks.append(check_storage(output_root, cache_root))
    checks.append(check_resources(output_root))
    return summarize(mode, checks)
