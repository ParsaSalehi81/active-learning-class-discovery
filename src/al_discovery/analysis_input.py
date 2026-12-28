"""Read-only validation of an extracted, complete primary study."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .preflight_environment import ROOT, load_environment_profile
from .records import RunRecord
from .run_config import _digest
from .storage import IntegrityError, _stored_manifest, read_records
from .study_config import RunKey, StudyConfig, _settings, load_study_config
from .summary import export_summaries


@dataclass(frozen=True)
class AnalysisConfig:
    """Fixed Phase 9B settings, separate from the experiment configuration."""

    source_commit: str = "dfcb6ee83c23360ed0f6b5926379b4c22400ef31"
    bootstrap_seed: int = 81009
    replications: int = 10000
    confidence_level: float = 0.95
    quantile_method: str = "linear"

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not type(field.default) or value != field.default:
                raise ValueError(f"Unapproved analysis setting {field.name}")


def load_analysis_config(path: Path) -> AnalysisConfig:
    """Require the approved settings including all keys and exact types."""
    return AnalysisConfig(**_settings(path, AnalysisConfig))


@dataclass(frozen=True)
class PrimaryStudy:
    """Validated runs keyed by original class ID, base seed and strategy."""

    design: StudyConfig
    runs: dict[RunKey, RunRecord]
    identity: dict


def _check_start(record: RunRecord, reference: RunRecord) -> None:
    first = record.checkpoints[0]
    baseline = reference.checkpoints[0]
    if record.identity.split_id != reference.identity.split_id or any(
        not math.isclose(
            getattr(first, metric), getattr(baseline, metric),
            rel_tol=0, abs_tol=1e-12,
        )
        for metric in ("accuracy", "macro_f1", "missing_recall")
    ):
        raise IntegrityError(f"Unpaired initialization {record.identity.run_id}")


def load_primary(folder: Path, config: AnalysisConfig) -> PrimaryStudy:
    """Audit the runner directory without locks, repairs, cache reads or fits."""
    runs = folder / "runs"
    summaries = folder / "summaries"
    for path in (folder, runs, summaries):
        if path.is_symlink() or not path.is_dir():
            raise IntegrityError(f"Expected a study directory at {path}")

    manifest = _stored_manifest(folder / "manifest.json")
    design = load_study_config(ROOT / "configs/primary.yaml")
    profile = load_environment_profile()
    if (
        manifest["study_type"] != "primary"
        or manifest["configuration_sha256"] != _digest(asdict(design))
        or manifest["source_commit"] != config.source_commit
        or manifest["source_origin"] not in (
            "local Git HEAD", "caller-supplied snapshot"
        )
        or manifest["feature_source_commit"] != profile.feature_source_commit
    ):
        raise IntegrityError("Unexpected primary design or source provenance")

    manifest_id = _digest(manifest)
    records = read_records(runs, manifest_id)
    schedule = design.schedule()
    if len(records) != len(schedule):
        raise IntegrityError("Expected 500 completed primary runs")

    indexed = {}
    for record in records.values():
        settings = record.config
        key = RunKey(settings.missing_class, settings.seed, settings.strategy)
        if key in indexed:
            raise IntegrityError(f"Duplicate primary run {key}")
        if (
            settings.synthetic
            or settings.source_commit != config.source_commit
            or settings.feature_manifest_sha256 != manifest["feature_manifest_sha256"]
            or record.environment != manifest["environment"]
        ):
            raise IntegrityError(f"Inconsistent run provenance {key}")
        indexed[key] = record
    if indexed.keys() != set(schedule):
        raise IntegrityError("Incomplete primary pairing")

    # Run JSON preserves cache key order. The sorted study manifest does not.
    # Reproduce save_cache's original file encoding once, after checking that
    # every validated record has the same canonical feature fingerprint.
    metadata = indexed[schedule[0]].feature_metadata
    payload = (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode()
    if hashlib.sha256(payload).hexdigest() != profile.metadata_file_sha256:
        raise IntegrityError("Unexpected feature metadata checksum")

    for key in schedule:
        baseline = indexed[RunKey(key.missing_class, key.seed, "random")]
        _check_start(indexed[key], baseline)
    ordered_ids = tuple(indexed[key].identity.run_id for key in schedule)
    if _digest(ordered_ids) != manifest["schedule_sha256"]:
        raise IntegrityError("Incorrect primary schedule digest")
    export_summaries(
        summaries, manifest["study_id"], "primary", manifest_id, ordered_ids,
        records, validate_only=True,
    )
    identity = {
        "study_id": manifest["study_id"],
        "manifest_sha256": manifest_id,
        "schedule_sha256": manifest["schedule_sha256"],
        "source_commit": manifest["source_commit"],
        "feature_source_commit": manifest["feature_source_commit"],
        "feature_manifest_sha256": manifest["feature_manifest_sha256"],
        "metadata_file_sha256": profile.metadata_file_sha256,
        "environment": manifest["environment"],
        "sealed_filenames_sha256": _digest(sorted(p.name for p in runs.iterdir())),
        "summary_sha256": json.loads(
            (summaries / "complete.json").read_bytes()
        )["sha256"],
        "runs": len(indexed),
        "checkpoints": sum(len(r.checkpoints) for r in indexed.values()),
    }
    return PrimaryStudy(design, indexed, identity)
