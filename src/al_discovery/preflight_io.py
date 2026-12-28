"""Read-only feature checks and isolated output filesystem probes."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

from .preflight_checks import Check, diagnostic
from .preflight_environment import ROOT, Profile


def check_feature_cache(root: Path | None, profile: Profile) -> Check:
    """Authenticate metadata bytes before checking all six mapped arrays."""
    expected = {
        "metadata_file_sha256": profile.metadata_file_sha256,
        "source_commit": profile.feature_source_commit,
        "shapes": {"train": [50000, 512], "test": [10000, 512]},
    }
    if root is None:
        return Check("cache", "Frozen feature cache", "NOT_CHECKED", expected,
                     diagnostic="Supply the verified feature cache")
    observed = {"metadata_file_sha256": None, "feature_manifest_sha256": None,
                "source_commit": None, "partitions": None}
    stage = "Check metadata.json availability"
    try:
        path = root / "metadata.json"
        raw = path.read_bytes()
        observed["metadata_file_sha256"] = hashlib.sha256(raw).hexdigest()
        stage = "Restore the original metadata.json bytes"
        if observed["metadata_file_sha256"] != profile.metadata_file_sha256:
            raise ValueError(stage)
        stage = "Check cache schema, array checksums, rows and normalization"
        import numpy as np

        from .cache import load_cache
        from .run_config import _manifest_id

        cache = load_cache(root)
        if path.read_bytes() != raw or cache.metadata != json.loads(raw):
            raise ValueError("Cache metadata changed during verification")
        observed.update(
            feature_manifest_sha256=_manifest_id(cache.metadata),
            source_commit=cache.metadata["provenance"]["source_commit"],
            schema_version=cache.metadata["schema_version"],
            normalization=cache.metadata["specification"]["normalization"],
            partitions={
                split: {
                    "shape": list(rows.features.shape),
                    "dtype": str(rows.features.dtype),
                    "class_counts_0_to_9": np.bincount(rows.labels).tolist(),
                }
                for split, rows in cache.partitions.items()
            },
        )
        stage = "Check extraction commit and production partition sizes"
        if (
            observed["source_commit"] != profile.feature_source_commit
            or {k: v["shape"] for k, v in observed["partitions"].items()}
            != expected["shapes"]
        ):
            raise ValueError(stage)
    except (OSError, ValueError, ImportError, RuntimeError, AttributeError) as exc:
        cause = exc.__cause__ or exc
        if isinstance(cause, OSError) and cause.filename:
            filename = Path(cause.filename).name
            if filename.startswith(("train_", "test_")) and filename.endswith(".npy"):
                stage = "Check access to the six original NumPy files"
        if isinstance(cause, ValueError) and str(cause).startswith("Checksum mismatch"):
            stage = "Checksum mismatch. Restore verified arrays from backup"
        return Check("cache", "Frozen feature cache", "FAIL", expected, observed,
                     f"{stage} ({diagnostic(cause)})")
    return Check("cache", "Frozen feature cache", "PASS", expected, observed)


def _protected(path: Path) -> bool:
    """Guard against a study or cache subdirectory supplied as an output."""
    for parent in (path, *path.parents):
        if any((parent / marker).exists() for marker in (
            "manifest.json", ".writer.lock", "metadata.json",
        )):
            return True
    return False


def _overlap(first: Path, second: Path) -> bool:
    first, second = first.resolve(), second.resolve()
    if first.is_relative_to(second) or second.is_relative_to(first):
        return True
    # resolve() alone can miss case aliases on a case-insensitive mount.
    for root, other in ((first, second), (second, first)):
        if root.exists() and any(
            root.samefile(p) for p in (other, *other.parents) if p.exists()
        ):
            return True
    return False


def write_report(
    report: dict, path: Path, cache: Path | None, output: Path | None,
) -> None:
    """Write strict JSON exclusively, outside both managed roots."""
    payload = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
               + "\n").encode()
    if any(_overlap(path, root) for root in (cache, output) if root is not None):
        raise ValueError("Report overlaps a managed root")
    if any(path.resolve().is_relative_to(ROOT / name) for name in (
        "src", "scripts", "configs", "requirements", ".git",
    )):
        raise ValueError("Report inside reviewed source")
    if _protected(path.parent.resolve()):
        raise ValueError("Report inside study or cache")
    with path.open("xb") as stream:
        stream.write(payload)
    if path.read_bytes() != payload:
        raise OSError("Report read-back failed")


def _probe(root: Path, observed: dict) -> None:
    from .storage import publish, study_directory

    probe = Path(tempfile.mkdtemp(prefix=".preflight-", dir=root))
    try:
        with study_directory(probe, "synthetic", "probe", create=True) as folder:
            target = folder / "payload"
            publish(target, b"initial")
            observed["publication"] = True
            publish(target, b"replacement", replace=True)
            observed["replacement"] = True
            try:
                with study_directory(probe, "synthetic", "probe", create=False):
                    raise ValueError("Second writer entered")
            except RuntimeError as exc:
                if not isinstance(exc.__cause__, BlockingIOError):
                    raise
                observed["writer_exclusion"] = True
        with study_directory(probe, "synthetic", "probe", create=False):
            observed["lock_released"] = True
    finally:
        # Never recursively delete an unknown file, even inside our probe.
        folder = probe / "synthetic" / "probe"
        for name in ("payload", ".writer.lock"):
            (folder / name).unlink(missing_ok=True)
        for directory in (folder, folder.parent, probe):
            if directory.exists():
                directory.rmdir()
        observed["cleanup"] = True


def check_storage(root: Path | None, cache: Path | None) -> Check:
    """Probe only a unique disposable child of an existing output root."""
    expected = "Separate namespaces, publication, read-back, replacement and lock"
    if root is None or cache is None:
        return Check("storage", "Study storage", "NOT_CHECKED", expected,
                     diagnostic="Supply separate cache and output roots")
    observed = {"namespaces": None, "publication": None, "replacement": None,
                "writer_exclusion": None, "lock_released": None, "cleanup": None}
    stage = "Check existing output directory and cache separation"
    try:
        if (
            root.is_symlink() or not root.is_dir() or _overlap(root, cache)
            or _protected(root.resolve())
            or root.resolve().name in ("pilot", "primary")
        ):
            raise ValueError(stage)
        stage = "Check pilot and primary namespace directories"
        for name in ("pilot", "primary"):
            child = root / name
            if child.is_symlink() or (child.exists() and not child.is_dir()):
                raise ValueError(stage)
        observed["namespaces"] = ["pilot", "primary"]
        stage = "Check permissions, same-directory replacement, locking and cleanup"
        _probe(root, observed)
    except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as exc:
        return Check("storage", "Study storage", "FAIL", expected, observed,
                     f"{stage} ({diagnostic(exc)})")
    return Check("storage", "Study storage", "PASS", expected, observed)


def _available_memory() -> int | None:
    if platform.system() == "Linux":
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    if platform.system() == "Darwin":
        # Conservative free pages only, excluding reclaimable pages.
        stats = subprocess.check_output(["vm_stat"], timeout=5, text=True)
        for line in stats.splitlines():
            if line.startswith("Pages free:"):
                return int(line.split()[-1].rstrip(".")) * os.sysconf("SC_PAGE_SIZE")
    return None


def check_resources(root: Path | None) -> Check:
    """Report observable capacity without setting hardware minima."""
    values = {}
    unavailable = []
    for key, read in (
        ("logical_cpus", os.cpu_count),
        ("available_ram_bytes", _available_memory),
        ("disk_free_bytes", lambda: shutil.disk_usage(root or Path.cwd()).free),
    ):
        try:
            values[key] = read()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            values[key] = None
            unavailable.append(f"{key} ({diagnostic(exc)})")
        else:
            if values[key] is None:
                unavailable.append(key)
    values["disk_location"] = "output" if root else "working directory"
    return Check("resources", "Observed capacity", "WARN" if unavailable else "PASS",
                 "Record where observable", values,
                 "Unavailable " + ", ".join(unavailable) if unavailable else "",
                 mandatory=False)
