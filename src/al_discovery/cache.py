"""Checked NumPy caches. Labels are for validation and simulation only."""

import hashlib
import json
import platform
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision

from .data import PARTITION_SIZES, Split
from .features import (
    FEATURE_DIM,
    NORM_ATOL,
    WEIGHTS,
    Embeddings,
    get_transform,
    validate_embeddings,
)

SCHEMA_VERSION = 1
_ARRAYS = ("features", "labels", "indices")
SOURCE_SHA = re.compile(r"[a-fA-F0-9]{40}")
SCIENTIFIC_SETTINGS = {
    "dataset": "CIFAR-10",
    "model": "resnet18",
    "weights": str(WEIGHTS),
    "precision": "float32",
    "normalize_embeddings": True,
}


@dataclass(frozen=True)
class FeatureCache:
    """Validated read-only arrays by partition and the original JSON record."""

    partitions: dict[Split, Embeddings]
    metadata: dict[str, Any]


def _specification() -> dict[str, Any]:
    preset = get_transform()
    return {
        **SCIENTIFIC_SETTINGS,
        "partitions": {
            name: {"samples": size, "per_class": size // 10}
            for name, size in PARTITION_SIZES.items()
        },
        "class_ids": list(range(10)),
        "preprocessing": {
            "resize_short_edge": preset.resize_size[0],
            "interpolation": preset.interpolation.value,
            "antialias": preset.antialias,
            "center_crop": preset.crop_size[0],
            "rgb_scale": [0, 1],
            "mean": preset.mean,
            "std": preset.std,
            "augmentation": False,
        },
        "layer": "pre-fc",
        "feature_dim": FEATURE_DIM,
        "normalization": {
            "norm": "l2",
            "axis": 1,
            "atol": NORM_ATOL,
            "rtol": 0,
        },
    }


def _git_commit() -> str | None:
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return commit if SOURCE_SHA.fullmatch(commit) else None


def _provenance(
    batch_size: int,
    num_workers: int,
    device: torch.device,
    source_commit: str | None,
) -> dict[str, Any]:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": _git_commit()
        if source_commit is None
        else source_commit,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "device": str(device),
        "hardware": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.machine()
        ),
        "pin_memory": device.type == "cuda",
        "shuffle": False,
        "drop_last": False,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
        },
    }


def _validate_metadata(metadata: dict[str, Any]) -> None:
    version = metadata["schema_version"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError("Incompatible cache schema version")
    expected = _specification()
    actual = metadata["specification"]
    for field, value in expected.items():
        # JSON distinguishes booleans from integers even in nested fields.
        if json.dumps(actual[field], sort_keys=True) != json.dumps(
            value, sort_keys=True
        ):
            raise ValueError(f"Incompatible cache specification: {field}")
    if actual.keys() != expected.keys():
        raise ValueError("Unexpected cache specification fields")

    # Provenance must be present, but may differ from the current host.
    info = metadata["provenance"]
    timestamp = datetime.fromisoformat(info["created_utc"])
    commit = info["source_commit"]
    if (
        timestamp.tzinfo != timezone.utc
        or (commit is not None and not SOURCE_SHA.fullmatch(commit))
        or type(info["batch_size"]) is not int
        or info["batch_size"] <= 0
        or type(info["num_workers"]) is not int
        or info["num_workers"] < 0
        or info["device"] not in ("cpu", "cuda")
        or info["pin_memory"] is not (info["device"] == "cuda")
        or info["shuffle"] is not False
        or info["drop_last"] is not False
        or not isinstance(info["hardware"], str)
        or not all(
            isinstance(info["versions"][key], str) and info["versions"][key]
            for key in ("python", "torch", "torchvision", "numpy")
        )
    ):
        raise ValueError("Invalid cache provenance")


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_partition(split: Split, rows: Embeddings) -> None:
    size = PARTITION_SIZES[split]
    validate_embeddings(rows, size)
    if not np.all(np.bincount(rows.labels, minlength=10) == size // 10):
        raise ValueError(f"Incorrect class counts in {split} labels")


def load_cache(root: str | Path) -> FeatureCache:
    """Check completeness, compatibility, file hashes and row invariants."""
    root = Path(root)
    try:
        metadata = json.loads((root / "metadata.json").read_text("utf-8"))
        _validate_metadata(metadata)
        partitions = {}
        for split in PARTITION_SIZES:
            arrays = {}
            for name in _ARRAYS:
                path = root / f"{split}_{name}.npy"
                record = metadata["arrays"][path.name]
                if _checksum(path) != record["sha256"]:
                    raise ValueError(f"Checksum mismatch: {path.name}")
                array = np.load(path, allow_pickle=False, mmap_mode="r")
                if not isinstance(array, np.ndarray):
                    raise ValueError(f"Expected a NumPy array: {path.name}")
                if (
                    list(array.shape) != record["shape"]
                    or str(array.dtype) != record["dtype"]
                ):
                    raise ValueError(f"Array metadata mismatch: {path.name}")
                arrays[name] = array
            rows = Embeddings(**arrays)
            _validate_partition(split, rows)
            partitions[split] = rows
        return FeatureCache(partitions, metadata)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        EOFError,
        OverflowError,
    ) as exc:
        raise ValueError(f"Invalid cache at {root}: {exc}") from exc


def check_destination(root: Path, *, force: bool) -> None:
    """Protect unrelated files even when rebuilding a broken cache."""
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValueError(f"Expected a dedicated cache directory: {root}")
    if not root.exists():
        return
    allowed = {"metadata.json"} | {
        f"{split}_{name}.npy" for split in PARTITION_SIZES for name in _ARRAYS
    }
    for entry in root.iterdir():
        if not force:
            raise FileExistsError(
                f"Cache exists at {root}. Use --force to rebuild"
            )
        if (
            entry.name not in allowed
            or not entry.is_file()
            or entry.is_symlink()
        ):
            raise ValueError(f"Refusing to replace unrelated entry: {entry}")


def save_cache(
    root: str | Path,
    partitions: dict[Split, Embeddings],
    *,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    source_commit: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Stage both splits and validate from disk before swapping directories.

    Use a single writer. A hard stop during replacement can leave the old
    directory under the sibling staging directory as 'previous'.
    """
    root = Path(root)
    check_destination(root, force=force)
    if partitions.keys() != PARTITION_SIZES.keys():
        raise ValueError("Expected both train and test partitions")
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "specification": _specification(),
        "provenance": _provenance(
            batch_size, num_workers, device, source_commit
        ),
        "arrays": {},
    }
    _validate_metadata(metadata)
    root.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=root.parent, prefix=f".{root.name}-"))
    staged = work / "new"
    previous = work / "previous"
    try:
        staged.mkdir()
        for split, rows in partitions.items():
            _validate_partition(split, rows)
            for name in _ARRAYS:
                array = getattr(rows, name)
                path = staged / f"{split}_{name}.npy"
                np.save(path, array, allow_pickle=False)
                metadata["arrays"][path.name] = {
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                    "sha256": _checksum(path),
                }
        (staged / "metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", "utf-8"
        )
        load_cache(staged)
        check_destination(root, force=force)
        try:
            if root.exists():
                root.rename(previous)
            staged.rename(root)
        except BaseException:
            if previous.exists() and not root.exists():
                previous.rename(root)
            raise
        if previous.exists():
            shutil.rmtree(previous)
        return metadata
    finally:
        # Never clean up the only surviving copy if rollback itself failed.
        if not previous.exists():
            shutil.rmtree(work)
