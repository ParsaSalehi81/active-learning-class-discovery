"""Offline cache, configuration and CLI tests with balanced fixtures."""

import hashlib
import json
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import yaml
from torch import Tensor, nn
from torchvision.datasets import CIFAR10

from al_discovery import cache, pipeline
from al_discovery.cache import load_cache, save_cache
from al_discovery.data import PARTITION_SIZES, Split
from al_discovery.features import Embeddings
from al_discovery.pipeline import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/features.yaml"
SHA = "abcdef01" * 5
CPU = torch.device("cpu")


def cli(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    script = str(ROOT / "scripts/extract_features.py")
    monkeypatch.setattr(sys, "argv", [script, "--config", str(CONFIG), *args])
    runpy.run_path(script, run_name="__main__")


@pytest.fixture
def small_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    # Preserve all ten classes and run the actual partition/count checks.
    monkeypatch.setitem(PARTITION_SIZES, "train", 20)
    monkeypatch.setitem(PARTITION_SIZES, "test", 10)


@pytest.fixture
def partitions(small_splits: None) -> dict[Split, Embeddings]:
    result = {}
    for split, size in PARTITION_SIZES.items():
        ids = np.arange(size, dtype=np.int64)
        result[split] = Embeddings(
            np.eye(size, 512, dtype=np.float32), ids % 10, ids
        )
    return result


@pytest.fixture
def saved(tmp_path: Path, partitions: dict[Split, Embeddings]) -> Path:
    root = tmp_path / "cache"
    save_cache(
        root,
        partitions,
        batch_size=3,
        num_workers=0,
        device=CPU,
        source_commit=SHA,
    )
    return root


def test_round_trip(
    tmp_path: Path,
    partitions: dict[Split, Embeddings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cache, "_git_commit", Mock(side_effect=AssertionError))
    metadata = save_cache(
        str(tmp_path),
        partitions,
        batch_size=7,
        num_workers=1,
        device=CPU,
        source_commit=SHA,
    )
    loaded = load_cache(tmp_path)
    assert loaded.metadata == metadata
    assert len(metadata["arrays"]) == 6
    info = metadata["provenance"]
    assert info["source_commit"] == SHA
    assert info["device"] == "cpu"
    assert info["created_utc"].endswith("+00:00")
    assert info["batch_size"] == 7 and info["num_workers"] == 1
    assert set(info["versions"]) == {"python", "torch", "torchvision", "numpy"}
    spec = metadata["specification"]
    assert spec["weights"] == "ResNet18_Weights.IMAGENET1K_V1"
    assert spec["preprocessing"]["center_crop"] == 224
    assert spec["feature_dim"] == 512
    for split, original in partitions.items():
        for name in ("features", "labels", "indices"):
            array = getattr(loaded.partitions[split], name)
            np.testing.assert_array_equal(array, getattr(original, name))
            assert not array.flags.writeable
            path = tmp_path / f"{split}_{name}.npy"
            record = metadata["arrays"][path.name]
            assert record["shape"] == list(array.shape)
            assert record["dtype"] == str(array.dtype)
            assert (
                record["sha256"]
                == hashlib.sha256(path.read_bytes()).hexdigest()
            )


def test_no_git_available(
    tmp_path: Path,
    partitions: dict[Split, Embeddings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cache.subprocess, "check_output", Mock(side_effect=FileNotFoundError)
    )
    save_cache(tmp_path, partitions, batch_size=2, num_workers=0, device=CPU)
    assert load_cache(tmp_path).metadata["provenance"]["source_commit"] is None


@pytest.mark.parametrize("filename", ["test_indices.npy", "metadata.json"])
def test_missing_file(saved: Path, filename: str) -> None:
    (saved / filename).unlink()
    with pytest.raises(ValueError, match=filename):
        load_cache(saved)


@pytest.mark.parametrize(
    "field", ["model", "weights", "preprocessing", "normalization"]
)
def test_incompatible_specification(saved: Path, field: str) -> None:
    path = saved / "metadata.json"
    record = json.loads(path.read_text())
    spec = record["specification"]
    if isinstance(spec[field], dict):
        spec[field][next(iter(spec[field]))] = 999
    else:
        spec[field] = "other"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=f"Incompatible.*{field}"):
        load_cache(saved)


@pytest.mark.parametrize(
    "name, damage, message",
    [
        ("indices", "duplicate", "indices"),
        ("indices", "reverse", "indices"),
        ("labels", "unbalanced", "class counts"),
        ("labels", "range", "labels"),
        ("labels", "dtype", "dtype"),
        ("features", "dtype", "dtype"),
        ("features", "shape", "shape"),
        ("features", "nan", "Non-finite"),
        ("features", "scale", "unit L2"),
    ],
)
def test_invalid_arrays(
    saved: Path, name: str, damage: str, message: str
) -> None:
    path = saved / f"train_{name}.npy"
    array = np.load(path, allow_pickle=False)
    if damage == "reverse":
        array = array[::-1]
    elif damage == "dtype":
        array = array.astype(np.float64)
    elif damage == "shape":
        array = array[:, :-1]
    else:
        values = {
            "duplicate": 1,
            "unbalanced": 2,
            "range": 10,
            "nan": np.nan,
            "scale": 2,
        }
        array.flat[0] = values[damage]
    np.save(path, array, allow_pickle=False)
    # Match the altered file so validation must check the actual row semantics.
    manifest = saved / "metadata.json"
    metadata = json.loads(manifest.read_text())
    metadata["arrays"][path.name].update(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        shape=list(array.shape),
        dtype=str(array.dtype),
    )
    manifest.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match=message):
        load_cache(saved)


def test_refuse_overwrite_and_allow_force(
    saved: Path, partitions: dict[Split, Embeddings]
) -> None:
    with pytest.raises(FileExistsError, match="force"):
        save_cache(saved, partitions, batch_size=5, num_workers=0, device=CPU)
    partitions["train"].features[:] *= -1
    save_cache(
        saved,
        partitions,
        batch_size=5,
        num_workers=0,
        device=CPU,
        force=True,
        source_commit=SHA,
    )
    assert load_cache(saved).partitions["train"].features[0, 0] == -1
    (saved / "notes.txt").write_text("keep")
    with pytest.raises(ValueError, match="unrelated"):
        save_cache(
            saved,
            partitions,
            batch_size=5,
            num_workers=0,
            device=CPU,
            force=True,
        )
    assert (saved / "notes.txt").read_text() == "keep"


def test_failed_staging(
    saved: Path,
    partitions: dict[Split, Embeddings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = load_cache(saved).metadata
    save = np.save

    def interrupt(
        path: Path, array: np.ndarray, *, allow_pickle: bool
    ) -> None:
        if path.name == "test_features.npy":
            raise OSError("disk full")
        save(path, array, allow_pickle=allow_pickle)

    monkeypatch.setattr(np, "save", interrupt)
    fresh = saved.parent / "fresh"
    for root in (saved, fresh):
        with pytest.raises(OSError, match="disk full"):
            save_cache(
                root,
                partitions,
                batch_size=1,
                num_workers=0,
                device=CPU,
                force=True,
                source_commit=SHA,
            )
    assert not fresh.exists()
    assert load_cache(saved).metadata == original


def test_rollback_on_publish_failure(
    saved: Path,
    partitions: dict[Split, Embeddings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = load_cache(saved).metadata
    rename = Path.rename

    def fail_publication(path: Path, target: Path) -> Path:
        if path.name == "new":
            raise OSError("rename failed")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_publication)
    with pytest.raises(OSError, match="rename failed"):
        save_cache(
            saved,
            partitions,
            batch_size=1,
            num_workers=0,
            device=CPU,
            force=True,
            source_commit=SHA,
        )
    assert load_cache(saved).metadata == original


@pytest.mark.parametrize(
    "field, value",
    [
        ("batch_size", True),
        ("batch_size", 0),
        ("num_workers", -1),
        ("num_workers", 1.5),
        ("device", "mps"),
        ("dataset", "other"),
        ("model", "other"),
        ("weights", "DEFAULT"),
        ("precision", "float16"),
        ("normalize_embeddings", False),
        ("normalize_embeddings", 1),
        ("cache_root", ""),
        ("data_root", 4),
        ("unknown", 42),
    ],
)
def test_bad_config(tmp_path: Path, field: str, value: object) -> None:
    settings = yaml.safe_load(CONFIG.read_text())
    settings[field] = value
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError):
        load_config(path)


def test_config_defaults_and_safety(tmp_path: Path) -> None:
    config = load_config(CONFIG)
    assert (config.batch_size, config.num_workers) == (128, 2)
    assert config.data_root == Path("data")
    assert config.cache_root == Path("embeddings/resnet18")
    with pytest.raises(ValueError, match="SHA"):
        load_config(CONFIG, source_commit="unknown")
    path = tmp_path / "bad.yaml"
    path.write_text("!!python/tuple [1, 2]")
    with pytest.raises(ValueError, match="YAML"):
        load_config(path)


def test_cli_reuse_and_corruption(
    saved: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in ("load_cifar10", "build_extractor"):
        monkeypatch.setattr(pipeline, name, Mock(side_effect=AssertionError))
    args = (
        "--cache-root",
        str(saved),
        "--data-root",
        "elsewhere",
        "--device",
        "cpu",
    )
    cli(monkeypatch, *args, "--download", "--batch-size", "8")
    assert "Reused" in capsys.readouterr().out
    cli(monkeypatch, *args, "--validate-only")
    assert "Validated" in capsys.readouterr().out
    (saved / "test_labels.npy").write_bytes(b"damaged")
    with pytest.raises(SystemExit) as error:
        cli(monkeypatch, *args)
    assert error.value.code == 1
    diagnostic = capsys.readouterr().err
    assert "Checksum mismatch" in diagnostic and "--force" in diagnostic


def test_cli_missing_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        pipeline, "load_cifar10", Mock(side_effect=AssertionError)
    )
    args = ("--cache-root", str(tmp_path / "missing"), "--validate-only")
    with pytest.raises(SystemExit) as error:
        cli(monkeypatch, *args)
    assert error.value.code == 1
    with pytest.raises(SystemExit) as error:
        cli(monkeypatch, *args, "--force")
    assert error.value.code == 2


def test_synthetic_end_to_end(
    tmp_path: Path, small_splits: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def initialize(
        self: CIFAR10, root: Path, train: bool, download: bool
    ) -> None:
        assert root == tmp_path / "data" and not download
        self.train = train
        self.transform = self.target_transform = None
        size = PARTITION_SIZES["train" if train else "test"]
        self.data = np.zeros((size, 32, 32, 3), dtype=np.uint8)
        self.data[:, :, :, 0] = np.arange(size)[:, None, None]
        self.targets = [(i + int(train)) % 10 for i in range(size)]

    class SyntheticEncoder(nn.Module):
        def forward(self, images: Tensor) -> Tensor:
            assert torch.is_inference_mode_enabled()
            assert images.shape[1:] == (3, 224, 224)
            assert len(images) <= 7
            features = torch.zeros(len(images), 512)
            features[:, 0] = images[:, 0, 0, 0]
            features[:, 1] = 1
            return features

    monkeypatch.setattr(CIFAR10, "__init__", initialize)
    build = Mock(return_value=SyntheticEncoder())
    monkeypatch.setattr(pipeline, "build_extractor", build)
    root = tmp_path / "features"
    cli(
        monkeypatch,
        "--cache-root",
        str(root),
        "--data-root",
        str(tmp_path / "data"),
        "--batch-size",
        "7",
        "--num-workers",
        "0",
        "--device",
        "cpu",
        "--source-commit",
        SHA,
    )
    build.assert_called_once_with(CPU)
    loaded = load_cache(root)
    info = loaded.metadata["provenance"]
    assert info["batch_size"] == 7 and info["num_workers"] == 0
    assert info["source_commit"] == SHA and not info["pin_memory"]
    for split, size in PARTITION_SIZES.items():
        rows = loaded.partitions[split]
        ids = np.arange(size)
        np.testing.assert_array_equal(rows.indices, ids)
        np.testing.assert_array_equal(
            rows.labels, (ids + int(split == "train")) % 10
        )
        values = (ids / 255 - 0.485) / 0.229
        expected = values / np.sqrt(1 + values**2)
        np.testing.assert_allclose(
            rows.features[:, 0], expected, atol=1e-6, rtol=0
        )


@pytest.mark.parametrize(
    "damage", ["schema", "provenance", "shape", "truncated"]
)
def test_corrupt_manifest(saved: Path, damage: str) -> None:
    path = saved / "metadata.json"
    record = json.loads(path.read_text())
    if damage == "schema":
        record["schema_version"] = 0
    elif damage == "provenance":
        del record["provenance"]["versions"]["torch"]
    elif damage == "shape":
        record["arrays"]["test_features.npy"]["shape"] = [10, 1000]
    path.write_text("{" if damage == "truncated" else json.dumps(record))
    with pytest.raises(ValueError, match="Invalid cache"):
        load_cache(saved)


def test_production_sizes_enforced(tmp_path: Path) -> None:
    assert PARTITION_SIZES == {"train": 50_000, "test": 10_000}
    ids = np.arange(10, dtype=np.int64)
    rows = Embeddings(np.eye(10, 512, dtype=np.float32), ids, ids)
    with pytest.raises(ValueError, match="50000"):
        save_cache(
            tmp_path,
            {"train": rows, "test": rows},
            batch_size=4,
            num_workers=0,
            device=CPU,
            source_commit=SHA,
        )
    assert not (tmp_path / "metadata.json").exists()
