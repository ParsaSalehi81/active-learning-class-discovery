"""Single-writer study storage. Only complete RunRecord JSON files count."""

import errno
import fcntl
import hashlib
import json
import os
import re
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from .classifier import ClassifierConfig
from .records import RunRecord
from .run_config import _digest
from .study_config import StudyConfig

_TEMP = re.compile(r"\.study-[a-z0-9_]+\.tmp")
_RECORD = re.compile(r"([0-9a-f]{64})\.([0-9a-f]{64})\.json")


class IntegrityError(ValueError):
    """Stored evidence is damaged or ambiguous."""


class CompatibilityError(ValueError):
    """The requested plan differs from an intact stored manifest."""


def utc_now() -> str:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def json_bytes(data: dict) -> bytes:
    """Serialize strict JSON in a reproducible UTF-8 representation."""
    return (json.dumps(data, sort_keys=True, allow_nan=False) + "\n").encode()


def _sync(fd: int) -> None:
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.ENOSYS):
            raise


def _regular(path: Path) -> None:
    try:
        regular = stat.S_ISREG(path.lstat().st_mode)
    except FileNotFoundError:
        regular = False
    if not regular:
        raise IntegrityError(f"Expected a regular file at {path}")


def publish(
    path: Path,
    payload: bytes,
    *,
    replace: bool = False,
    validate: Callable[[bytes], None] | None = None,
) -> None:
    """Under the study lock, verify closed temporary and final files."""

    def check(file: Path) -> None:
        _regular(file)
        actual = file.read_bytes()
        if actual != payload:
            raise IntegrityError(f"Read-back mismatch for {file}")
        if validate is not None:
            validate(actual)

    stream = NamedTemporaryFile(
        dir=path.parent, prefix=".study-", suffix=".tmp", delete=False
    )
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(payload)
            stream.flush()
            _sync(stream.fileno())
        check(temporary)
        if path.is_symlink() or path.exists():
            _regular(path)
            if not replace:
                raise FileExistsError(f"Refusing to overwrite {path}")
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            _sync(directory)
        finally:
            os.close(directory)
        check(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def study_directory(
    root: Path, study_type: str, study_id: str, *, create: bool
) -> Iterator[Path]:
    """Lock a dedicated namespace for the entire scan, execution and export."""
    if study_type not in ("pilot", "primary", "synthetic") or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", study_id
    ):
        raise ValueError("Unsafe study type or ID")
    namespace = root / study_type
    path = namespace / study_id
    if root.is_symlink() or namespace.is_symlink() or path.is_symlink():
        raise IntegrityError("Symlink in study directory")
    if create:
        path.mkdir(parents=True, exist_ok=False)
    elif not path.is_dir():
        raise FileNotFoundError(f"Missing study directory {path}")

    lock = path / ".writer.lock"
    if not create and not lock.exists() and not (path / "manifest.json").is_file():
        raise IntegrityError("Unrecognized study directory")
    if lock.exists() or lock.is_symlink():
        _regular(lock)
    with lock.open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Study already locked at {path}") from exc
        yield path


def prepare_directory(path: Path, *, create: bool) -> None:
    """Check managed folders and remove only reserved, unpublished files."""
    folders = [path]
    for name in ("summaries", "runs", "failures"):
        folder = path / name
        if create or (name == "summaries" and not folder.exists()):
            folder.mkdir()
        if folder.is_symlink() or not folder.is_dir():
            raise IntegrityError(f"Invalid study folder {folder}")
        folders.append(folder)
    for folder in folders:
        for entry in folder.iterdir():
            if _TEMP.fullmatch(entry.name):
                _regular(entry)
                entry.unlink()


_MANIFEST_FIELDS = {
    "schema_version", "study_id", "study_type", "source_commit", "source_origin",
    "feature_source_commit", "feature_manifest_sha256", "feature_metadata",
    "synthetic_array_sha256", "configuration", "configuration_sha256",
    "expected_runs", "schedule_sha256", "environment", "blas_threads",
    "execution", "created_utc", "manifest_sha256",
}


def _check_manifest_structure(data: dict) -> None:
    env = data["environment"]
    if env.keys() != {
        "python", "numpy", "scipy", "sklearn", "threadpoolctl",
        "platform", "machine", "blas",
    } or not all(isinstance(v, str) and v.strip() for v in env.values()):
        raise ValueError("Invalid environment")
    settings = data["configuration"].copy()
    settings["classifier"] = ClassifierConfig(**settings["classifier"])
    for axis in ("missing_classes", "seeds", "strategies"):
        if not isinstance(settings[axis], list):
            raise ValueError("Expected schedule axis")
        settings[axis] = tuple(settings[axis])
    config = StudyConfig(**settings)
    if (
        len(config.schedule()) != data["expected_runs"]
        or type(data["blas_threads"]) is not int
        or data["blas_threads"] != 1
        or data["execution"] != "sequential CPU"
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", data["study_id"])
        or not isinstance(data["source_origin"], str)
    ):
        raise ValueError("Invalid study settings")
    if config.study_type == "synthetic":
        if data["source_commit"] is not None or data["feature_metadata"]:
            raise ValueError("Unexpected production provenance")
        fixture = data["synthetic_array_sha256"]
        if fixture.keys() != {"train", "test"} or any(
            not isinstance(values, list) or len(values) != 3
            or any(not re.fullmatch("[0-9a-f]{64}", v) for v in values)
            for values in fixture.values()
        ):
            raise ValueError("Invalid fixture hashes")
    elif (
        not re.fullmatch("[0-9a-fA-F]{40}", data["source_commit"])
        or not data["feature_metadata"]
        or data["synthetic_array_sha256"] is not None
    ):
        raise ValueError("Invalid production provenance")


def _stored_manifest(file: Path) -> dict:
    """Check internal consistency before considering caller inputs."""
    _regular(file)
    raw = file.read_bytes()
    try:
        data = json.loads(raw)
        # Exact canonical bytes also exclude duplicate keys and alternate encodings.
        if not isinstance(data, dict) or data.keys() != _MANIFEST_FIELDS:
            raise ValueError("Unexpected fields")
        if raw != json_bytes(data):
            raise ValueError("Noncanonical JSON")
        digest = data.pop("manifest_sha256")
        if (
            type(data["schema_version"]) is not int
            or data["schema_version"] != 1
            or datetime.fromisoformat(data["created_utc"]).tzinfo != timezone.utc
            or digest != _digest(data)
            or not isinstance(data["environment"], dict)
            or not isinstance(data["feature_metadata"], dict)
            or not isinstance(data["configuration"], dict)
            or data["configuration_sha256"] != _digest(data["configuration"])
            or data["study_type"] != data["configuration"]["study_type"]
            or type(data["expected_runs"]) is not int
            or data["expected_runs"] < 1
            or not re.fullmatch("[0-9a-f]{64}", data["schedule_sha256"])
        ):
            raise ValueError("Invalid schema or digest")
        _check_manifest_structure(data)
        metadata = data["feature_metadata"]
        if (
            data["feature_manifest_sha256"] != (_digest(metadata) if metadata else None)
            or data["feature_source_commit"]
            != metadata.get("provenance", {}).get("source_commit")
        ):
            raise ValueError("Inconsistent feature provenance")
    except (ValueError, KeyError, TypeError, RecursionError, AttributeError) as exc:
        raise IntegrityError("Damaged study manifest") from exc
    return data


def bind_manifest(path: Path, expected: dict, *, create: bool) -> str:
    """Publish once or compare a verified manifest to the requested plan."""
    file = path / "manifest.json"
    if create:
        manifest = dict(expected, created_utc=utc_now())
        digest = _digest(manifest)
        publish(file, json_bytes(dict(manifest, manifest_sha256=digest)))
        return digest

    stored = _stored_manifest(file)
    requested = dict(expected, created_utc=stored["created_utc"])
    if json_bytes(stored) != json_bytes(requested):
        raise CompatibilityError("Requested inputs incompatible with study manifest")
    return _digest(stored)


def _filename(manifest_id: str, run_id: str, payload: bytes) -> str:
    digest = hashlib.sha256(manifest_id.encode("ascii") + payload).hexdigest()
    return f"{run_id}.{digest}.json"


def read_records(folder: Path, manifest_id: str) -> dict[str, RunRecord]:
    """Reconstruct every record, checking membership seals and uniqueness."""
    records = {}
    for file in sorted(folder.iterdir()):
        _regular(file)
        match = _RECORD.fullmatch(file.name)
        if not match or match[1] in records:
            raise IntegrityError(f"Unexpected or duplicate record {file.name}")
        payload = file.read_bytes()
        try:
            record = RunRecord.from_json(payload.decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise IntegrityError(f"Invalid record {file.name}") from exc
        key = record.identity.run_id
        if file.name != _filename(manifest_id, key, payload):
            raise IntegrityError(f"Record identity or digest mismatch {file.name}")
        records[key] = record
    return records


def write_record(folder: Path, manifest_id: str, record: RunRecord) -> None:
    """Publish one immutable record after validated serialization under lock."""
    payload = record.to_json().encode("utf-8")
    key = record.identity.run_id
    if any(folder.glob(f"{key}.*")):
        raise FileExistsError(f"Run already exists {key}")

    def check(actual: bytes) -> None:
        if RunRecord.from_json(actual.decode("utf-8")) != record:
            raise IntegrityError(f"Record changed during serialization {key}")

    publish(folder / _filename(manifest_id, key, payload), payload, validate=check)
