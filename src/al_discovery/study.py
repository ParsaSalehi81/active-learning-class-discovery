"""Sequential, resumable execution over a single verified feature cache."""

import os
import platform
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

from .cache import FeatureCache
from .experiment import run_experiment
from .records import Checkpoint, RunRecord
from .storage import (
    IntegrityError,
    bind_manifest,
    json_bytes,
    prepare_directory,
    publish,
    read_records,
    study_directory,
    utc_now,
    write_record,
)
from .study_config import StudyConfig
from .study_plan import StudyPlan, build_plan
from .summary import export_summaries, invalidate_summaries

MODES = ("start", "resume", "validate", "summarize")


@dataclass
class Progress:
    """Reconstructible counts. Technical failures include prior diagnostics."""

    study_type: str
    study_id: str
    expected: int
    previous: int
    technical_failures: int
    new: int = 0
    current: str | None = None
    elapsed_seconds: float = 0.0

    @property
    def pending(self) -> int:
        """Count scheduled runs without a validated checkpoint."""
        return self.expected - self.previous - self.new

    def report(self, path: Path, start: float) -> None:
        """Refresh advisory progress without exposing pilot performance."""
        self.elapsed_seconds = time.perf_counter() - start
        data = dict(
            asdict(self),
            pending=self.pending,
            updated_utc=utc_now(),
            processor=platform.processor() or None,
            logical_cpus=os.cpu_count(),
        )
        publish(path / "progress.json", json_bytes(data), replace=True)
        print(
            f"{self.study_type}/{self.study_id} expected={self.expected} "
            f"previous={self.previous} new={self.new} pending={self.pending} "
            f"technical_failures={self.technical_failures} "
            f"current={self.current or '-'} elapsed={self.elapsed_seconds:.2f}s",
            flush=True,
        )


def _diagnose(folder: Path, key: str, phase: str, error: BaseException) -> None:
    # Never persist arbitrary exception text, paths, locals or environment variables.
    trace = [
        {"function": frame.f_code.co_name, "line": line}
        for frame, line in traceback.walk_tb(error.__traceback__)
    ]
    data = {
        "run_id": key,
        "utc": utc_now(),
        "phase": phase,
        "exception": type(error).__name__,
        "cause": type(error.__cause__).__name__ if error.__cause__ else None,
        "frames": trace,
    }
    publish(folder / f"{key}-{uuid4().hex}.json", json_bytes(data))


def _scan(
    path: Path, plan: StudyPlan, cache: FeatureCache, manifest_id: str
) -> tuple[dict[str, RunRecord], dict[str, Checkpoint]]:
    records = read_records(path / "runs", manifest_id)
    paired = {}
    for key, record in records.items():
        plan.check(key, record, cache, paired)
    return records, paired


def _execute_pending(
    path: Path,
    plan: StudyPlan,
    cache: FeatureCache,
    manifest_id: str,
    progress: Progress,
    start: float,
    records: dict[str, RunRecord],
    paired: dict[str, Checkpoint],
) -> None:
    for key, expected in plan.runs.items():
        if key in records:
            continue
        progress.current = key
        progress.report(path, start)
        phase = "execution"
        try:
            record = run_experiment(expected.config, cache)
            phase = "validation"
            plan.check(key, record, cache, paired)
            phase = "publication"
            write_record(path / "runs", manifest_id, record)
        except (Exception, KeyboardInterrupt) as exc:
            _diagnose(path / "failures", key, phase, exc)
            progress.technical_failures += 1
            progress.report(path, start)
            raise
        progress.new += 1
        progress.current = None
        progress.report(path, start)


def run_study(
    config: StudyConfig,
    cache: FeatureCache,
    *,
    output_root: str | Path,
    study_id: str,
    mode: str,
    source_commit: str | None = None,
) -> Progress:
    """Start, resume, validate or summarize using one load_cache result.

    Only start creates a directory. Validation reports pending runs without
    executing them. Any integrity failure stops before further execution.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown study mode {mode}")
    start = time.perf_counter()
    plan = build_plan(config, study_id, cache, source_commit)
    create = mode == "start"
    with study_directory(
        Path(output_root), config.study_type, study_id, create=create
    ) as path:
        summaries = path / "summaries"
        try:
            manifest_id = bind_manifest(path, plan.manifest, create=create)
            prepare_directory(path, create=create)
            records, paired = _scan(path, plan, cache, manifest_id)
            progress = Progress(
                config.study_type,
                study_id,
                len(plan.runs),
                len(records),
                sum(1 for _ in (path / "failures").glob("*.json")),
            )
            if progress.pending or mode in ("start", "resume"):
                progress.report(path, start)
            if progress.pending:
                invalidate_summaries(summaries)
                if mode == "validate":
                    return progress
            if mode in ("start", "resume") and progress.pending:
                _execute_pending(
                    path, plan, cache, manifest_id, progress, start, records, paired
                )
                bind_manifest(path, plan.manifest, create=False)
                records, _ = _scan(path, plan, cache, manifest_id)
            export_summaries(
                summaries,
                study_id,
                config.study_type,
                manifest_id,
                tuple(plan.runs),
                records,
                validate_only=mode == "validate",
            )
            if mode in ("validate", "summarize"):
                progress.report(path, start)
            return progress
        except IntegrityError:
            if summaries.is_dir() and not summaries.is_symlink():
                invalidate_summaries(summaries)
            raise
