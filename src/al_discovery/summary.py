"""Deterministic, complete-study CSV exports. No ranking or inference."""

import csv
import hashlib
import io
import json
import stat
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from .records import RunRecord, _unique_keys, validate_record
from .storage import IntegrityError, json_bytes, publish

_FILES = ("complete.json", "runs.csv", "checkpoints.csv")


def invalidate_summaries(folder: Path) -> None:
    """Quarantine derived files, withdrawing the completion marker first."""
    if folder.is_symlink() or not folder.is_dir():
        raise IntegrityError("Unsafe summaries directory")
    quarantine = folder / f"invalid-{uuid4().hex}"
    for name in _FILES:
        file = folder / name
        if file.exists() or file.is_symlink():
            quarantine.mkdir(exist_ok=True)
            file.rename(quarantine / name)


def _rows(
    study_id: str, study_type: str, records: list[RunRecord], *, checkpoints: bool
) -> Iterator[dict]:
    for record in records:
        config = record.config
        common = {
            "study_id": study_id,
            "study_type": study_type,
            "run_id": record.identity.run_id,
            "missing_class": config.missing_class,
            "seed": config.seed,
            "strategy": config.strategy,
            "split_id": record.identity.split_id,
        }
        if checkpoints:
            for point in record.checkpoints:
                values = asdict(point)
                for name in ("batch_indices", "batch_labels", "observed_classes"):
                    del values[name]
                yield {**common, **values}
        else:
            first, final = record.checkpoints[0], record.checkpoints[-1]
            yield {
                **common,
                **asdict(record.discovery),
                "initial_accuracy": first.accuracy,
                "final_accuracy": final.accuracy,
                "initial_macro_f1": first.macro_f1,
                "final_macro_f1": final.macro_f1,
                "final_missing_recall": final.missing_recall,
                "naulc": record.naulc,
                "initialization_seconds": record.initialization_seconds,
                "wall_seconds": record.wall_seconds,
                "source_commit": config.source_commit,
                "feature_source_commit": record.feature_metadata.get(
                    "provenance", {}
                ).get("source_commit"),
                "feature_manifest_sha256": config.feature_manifest_sha256,
            }


def _csv(rows: Iterator[dict]) -> bytes:
    stream = io.StringIO(newline="")
    first = next(rows)
    writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _tables(
    study_id: str,
    study_type: str,
    schedule: tuple[str, ...],
    records: dict[str, RunRecord],
) -> dict[str, bytes]:
    """Render the unique scheduled rows for both publication and audit."""
    if not schedule or len(schedule) != len(records) or set(schedule) != records.keys():
        raise IntegrityError("Incomplete or duplicate study coverage")
    ordered = []
    for key in schedule:
        record = records[key]
        # Validation also requires consecutive, unique checkpoint rounds.
        validate_record(record)
        if record.identity.run_id != key:
            raise IntegrityError("Mismatched run key")
        ordered.append(record)
    return {
        name: _csv(
            _rows(study_id, study_type, ordered, checkpoints=name == "checkpoints.csv")
        )
        for name in _FILES[1:]
    }


class SummaryError(ValueError):
    """Complete records have absent, partial or inconsistent derived files."""


def _marker(manifest_id: str, tables: dict[str, bytes]) -> dict:
    return {
        "manifest_sha256": manifest_id,
        "sha256": {
            name: hashlib.sha256(data).hexdigest() for name, data in tables.items()
        },
    }


def _verify(folder: Path, manifest_id: str, expected: dict[str, bytes]) -> None:
    present = set()
    for name in _FILES:
        try:
            mode = (folder / name).lstat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(mode):
            raise SummaryError(f"Corrupt summaries (unsafe file {name})")
        present.add(name)
    if not present:
        raise SummaryError("No summaries published")
    if len(present) != len(_FILES):
        raise SummaryError("Incomplete summary publication")
    try:
        marker = json.loads(
            (folder / "complete.json").read_text("utf-8"),
            object_pairs_hook=_unique_keys
        )
    except (ValueError, RecursionError) as exc:
        raise SummaryError("Corrupt summaries (invalid completion marker)") from exc
    actual = {name: (folder / name).read_bytes() for name in expected}
    if marker != _marker(manifest_id, actual):
        raise SummaryError("Corrupt summaries (marker or digest mismatch)")
    # Exact equality enforces headers, row counts, keys, ordering and values,
    # even if someone recomputed the marker after editing a CSV.
    if actual != expected:
        raise SummaryError("Inconsistent summaries (CSV differs from records)")


def export_summaries(
    folder: Path,
    study_id: str,
    study_type: str,
    manifest_id: str,
    schedule: tuple[str, ...],
    records: dict[str, RunRecord],
    *,
    validate_only: bool = False,
) -> None:
    """Audit or publish the complete pair, preserving damaged evidence."""
    tables = _tables(study_id, study_type, schedule, records)
    try:
        _verify(folder, manifest_id, tables)
    except SummaryError:
        if validate_only:
            raise
        invalidate_summaries(folder)
    if validate_only:
        return
    marker = folder / "complete.json"
    marker.unlink(missing_ok=True)
    for name, payload in tables.items():
        publish(folder / name, payload, replace=True)
    publish(marker, json_bytes(_marker(manifest_id, tables)))
