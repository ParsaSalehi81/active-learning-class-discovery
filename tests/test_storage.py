"""Filesystem fault injection without a dataset or real experiment."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from al_discovery import storage
from al_discovery.cache import FeatureCache
from al_discovery.experiment import run_experiment
from al_discovery.records import RunRecord
from al_discovery.storage import (
    IntegrityError,
    bind_manifest,
    publish,
    read_records,
    study_directory,
    write_record,
)
from al_discovery.study_config import StudyConfig
from al_discovery.study_plan import build_plan


@pytest.fixture
def result(study_config: StudyConfig, study_cache: FeatureCache) -> RunRecord:
    plan = build_plan(study_config, "demo", study_cache, None)
    return run_experiment(next(iter(plan.runs.values())).config, study_cache)


def test_persistence_and_existing_record(tmp_path: Path, result: RunRecord) -> None:
    write_record(tmp_path, "id", result)
    (file,) = tmp_path.iterdir()
    assert file.read_text() == result.to_json()
    assert read_records(tmp_path, "id") == {result.identity.run_id: result}
    before = file.stat().st_mtime_ns
    with pytest.raises(FileExistsError):
        write_record(tmp_path, "id", result)
    with pytest.raises(FileExistsError):
        publish(file, b"different")
    assert file.stat().st_mtime_ns == before
    assert file.read_text() == result.to_json()
    assert list(tmp_path.iterdir()) == [file]


@pytest.mark.parametrize("operation", ["sync", "replace", "interrupt"])
def test_failed_publication(tmp_path: Path, result: RunRecord, operation: str) -> None:
    error = KeyboardInterrupt if operation == "interrupt" else OSError
    target = "replace" if operation == "replace" else "fsync"
    with patch.object(os, target, side_effect=error), pytest.raises(error):
        write_record(tmp_path, "manifest", result)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("final", [True, False])
def test_read_back_failure(tmp_path: Path, result: RunRecord, final: bool) -> None:
    original = Path.read_bytes

    def corrupt_read(file: Path) -> bytes:
        if (file.suffix == ".json") == final:
            return b"truncated"
        return original(file)

    with patch.object(Path, "read_bytes", corrupt_read), pytest.raises(IntegrityError):
        write_record(tmp_path, "id", result)
    assert not list(tmp_path.glob("*.tmp"))
    if final:
        # A failed final read is ambiguous. Preserve the published evidence.
        assert read_records(tmp_path, "id") == {result.identity.run_id: result}
    else:
        assert not list(tmp_path.iterdir())


def test_reconstruction_before_and_after_publish(
    tmp_path: Path, result: RunRecord
) -> None:
    with patch.object(RunRecord, "from_json", wraps=RunRecord.from_json) as read:
        write_record(tmp_path, "id", result)
    assert read.call_count == 2


def test_partial_manifest_cannot_be_replaced(tmp_path: Path) -> None:
    file = tmp_path / "manifest.json"
    bind_manifest(tmp_path, {"study_id": "id"}, create=True)
    file.write_text('{"created_utc":')
    with pytest.raises(IntegrityError):
        bind_manifest(tmp_path, {"study_id": "id"}, create=False)
    with pytest.raises(FileExistsError):
        bind_manifest(tmp_path, {"study_id": "id"}, create=True)
    assert file.read_text() == '{"created_utc":'


def test_lock_contention_and_release(tmp_path: Path) -> None:
    with study_directory(tmp_path, "pilot", "example", create=True) as path:
        with pytest.raises(RuntimeError, match="locked"):
            with study_directory(tmp_path, "pilot", "example", create=False):
                pytest.fail("Second writer entered")
        with study_directory(tmp_path, "primary", "example", create=True) as primary:
            assert primary != path
    with study_directory(tmp_path, "pilot", "example", create=False) as reopened:
        assert reopened == path


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "/absolute", "x\\y", "x" * 81])
def test_unsafe_id(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        with study_directory(tmp_path, "pilot", name, create=True):
            pytest.fail("Unsafe directory created")
    assert not list(tmp_path.iterdir())


def test_symlinks_and_nonfinite_data(tmp_path: Path) -> None:
    file = tmp_path / "unrelated"
    file.write_bytes(b"untouched")
    alias = tmp_path / "alias"
    alias.symlink_to(file)
    with pytest.raises(IntegrityError):
        publish(alias, b"bad", replace=True)
    assert file.read_bytes() == b"untouched"
    with pytest.raises(ValueError):
        storage.json_bytes({"x": float("nan")})
    assert json.loads(storage.json_bytes({"x": None})) == {"x": None}
    (tmp_path / "pilot").symlink_to(tmp_path)
    with pytest.raises(IntegrityError):
        with study_directory(tmp_path, "pilot", "id", create=True):
            pytest.fail("Followed symlink")
