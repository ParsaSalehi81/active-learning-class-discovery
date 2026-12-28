"""Offline production gate checks with independent evidence and synthetic inputs."""

import base64
import hashlib
import json
import runpy
import shutil
import sys
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import yaml
from sklearn.linear_model import LogisticRegression

from al_discovery import experiment, preflight, storage
from al_discovery import preflight_environment as env
from al_discovery import preflight_io as probes
from al_discovery import preflight_source as source
from al_discovery.cache import save_cache
from al_discovery.features import Embeddings
from al_discovery.preflight_checks import Check

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/check_environment.py"
SHA = "d" * 40


def by_id(checks: list[Check]) -> dict[str, Check]:
    return {c.id: c for c in checks}


def test_specification() -> None:
    profile = env.load_environment_profile()
    assert profile.python == "3.13.18"
    assert profile.feature_source_commit == "c21344c767f764660385974d31673963cfad77df"
    assert profile.metadata_file_sha256 == (
        "b3b0358c5637e2690b2b2250b2055a8031d17d7e0eaae3e7eff9a9d0ec57f0f7"
    )
    pins = env.load_pins(ROOT / profile.requirements)
    assert pins == {
        "numpy": "2.4.6", "scipy": "1.16.3", "scikit-learn": "1.6.1",
        "torch": "2.14.1+cpu", "torchvision": "0.29.1+cpu", "Pillow": "13.0.0",
        "PyYAML": "6.0.5", "matplotlib": "3.10.0", "pytest": "9.2.0",
        "threadpoolctl": "3.8.0",
    }
    project = (ROOT / "pyproject.toml").read_text()
    assert f"scikit-learn=={pins['scikit-learn']}" in project


@pytest.mark.parametrize("old,new", [
    ("system: Linux", ""), ("system: Linux", "system: Linux\nextra: false"),
    ("machine: x86_64", "machine: x86_64\nmachine: x86_64"),
    ("blas_threads: 1", "blas_threads: true"),
    ("schema_version: 1", "schema_version: 2"),
    ("execution: sequential CPU", "execution: GPU"),
    ("requirements/colab-cpu.txt", "elsewhere.txt"),
])
def test_bad_profiles(tmp_path: Path, old: str, new: str) -> None:
    path = tmp_path / "profile"
    path.write_text(env.PROFILE.read_text().replace(old, new))
    with pytest.raises(ValueError):
        env.load_environment_profile(path)


@pytest.mark.parametrize("old,new", [
    ("+cpu", ""), ("numpy==", "numpy>="), ("pytest==9.2.0", ""),
    ("numpy==2.4.6", "numpy==2.4.6\nnumpy==2.4.6"),
    ("scipy==1.16.3", "other==1.16.3"),
])
def test_bad_pin_sets(tmp_path: Path, old: str, new: str) -> None:
    path = tmp_path / "pins"
    path.write_text((ROOT / env.PINS).read_text().replace(old, new))
    with pytest.raises(ValueError):
        env.load_pins(path)


@pytest.fixture
def host() -> dict:
    pins = env.load_pins(ROOT / env.PINS)
    return {
        "system": "Linux", "machine": "x86_64", "python": "3.13.18",
        "platform": "Linux-6.6.159+-x86_64-with-glibc2.39", "colab_module": True,
        "packages": {
            name: {"distribution": pin, "imported": pin, "errors": []}
            for name, pin in pins.items()
        },
    }


@pytest.mark.parametrize("key,value", [
    ("python", "3.13.17"), ("machine", "arm64"), ("system", "Darwin"),
    ("colab_module", False), ("platform", "changed"),
    ("package.scipy", "1.18.0"), ("package.scikit-learn", "1.7.0"),
    ("package.torch", "2.14.1"), ("package.torchvision", "0.29.1"),
    ("package.numpy", None),
])
def test_runtime_drift(host: dict, key: str, value: object) -> None:
    if key.startswith("package."):
        host["packages"][key.split(".")[1]]["distribution"] = value
    else:
        host[key] = value
    checks = by_id(env.check_environment(
        env.load_environment_profile(), env.load_pins(ROOT / env.PINS), host
    ))
    assert checks[key].status == ("WARN" if key == "platform" else "FAIL")
    assert checks[key].mandatory == (key != "platform")


def test_missing_package_and_import_drift(host: dict) -> None:
    missing = env.metadata.PackageNotFoundError
    with patch.object(env.metadata, "version", side_effect=missing):
        result = env.inspect_environment()
    assert result["packages"]["scipy"]["distribution"] is None
    assert "PackageNotFoundError" in result["packages"]["scipy"]["errors"]
    host["packages"]["torch"]["imported"] = "2.14.1"
    host["packages"]["numpy"]["imported"] = "2.4.7"
    with patch.object(torch, "get_default_device", return_value=torch.device("cuda")):
        checks = by_id(env.check_environment(
            env.load_environment_profile(), env.load_pins(ROOT / env.PINS), host
        ))
    assert checks["package.torch"].status == checks["package.numpy"].status == "FAIL"
    assert checks["cpu"].status == "FAIL"


@pytest.mark.parametrize("limit,expected", [(1, "PASS"), (2, "FAIL")])
def test_engine_blas_scope(
    monkeypatch: pytest.MonkeyPatch, limit: int, expected: str,
) -> None:
    pools = [
        {"num_threads": 8, "internal_api": "openblas",
         "version": version, "user_api": "blas"}
        for version in ("0.3.31.188.0", "0.3.29.dev")
    ]

    @contextmanager
    def scope(limits: int, user_api: str) -> Iterator[None]:
        assert (limits, user_api) == (1, "blas")
        try:
            for pool in pools:
                pool["num_threads"] = limit
            yield
        finally:
            for pool in pools:
                pool["num_threads"] = 8

    monkeypatch.setattr(experiment.platform, "system", lambda: "Linux")
    monkeypatch.setattr(experiment, "threadpool_info", lambda: pools)
    monkeypatch.setattr(experiment, "threadpool_limits", scope)
    check = env.check_blas(env.load_environment_profile())
    assert check.status == expected
    assert [pool["num_threads"] for pool in pools] == [8, 8]
    if limit == 1:
        assert check.observed["threads"] == [1, 1]


def git_object(kind: str, content: bytes) -> bytes:
    return hashlib.sha1(f"{kind} {len(content)}\0".encode() + content).digest()


@pytest.fixture
def archive(tmp_path: Path) -> tuple[Path, Path, str]:
    # Construct tiny, complete Git objects independently in wire order.
    root = tmp_path / "tree"
    root.mkdir()
    entries = []
    top = b""
    for name in ("configs", "pyproject.toml", "requirements.txt",
                 "requirements", "scripts", "src"):
        file = root / name
        if not file.suffix:
            file.mkdir()
            file = file / "sample"
        file.write_bytes(name.encode())
        blob = git_object("blob", name.encode())
        entries.append({"mode": "100644", "path": str(file.relative_to(root)),
                        "sha": blob.hex()})
        if file.parent == root:
            top += b"100644 " + name.encode() + b"\0" + blob
        else:
            subtree = git_object("tree", b"100644 sample\0" + blob)
            top += b"40000 " + name.encode() + b"\0" + subtree
    tree = git_object("tree", top).hex()
    body = f"tree {tree}\n\nsynthetic\n".encode()
    commit = git_object("commit", body).hex()
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps({
        "commit_base64": base64.b64encode(body).decode(), "blobs": entries[::-1],
    }))
    return root, path, commit


def test_snapshot_identity(archive: tuple[Path, Path, str]) -> None:
    root, evidence, commit = archive
    assert source.check_source(commit, root=root).status == "NOT_CHECKED"
    assert source.check_source(SHA, evidence, root=root).status == "FAIL"
    passed = source.check_source(commit, evidence, root=root)
    assert passed.status == "PASS"
    assert passed.observed["verified_files"] == 6
    (root / "src/sample").write_text("changed")
    assert source.check_source(commit, evidence, root=root).status == "FAIL"


@pytest.mark.parametrize(
    "damage", ["extra", "deleted", "duplicate", "omitted", "forged"]
)
def test_snapshot_damage(archive: tuple[Path, Path, str], damage: str) -> None:
    root, evidence, commit = archive
    data = json.loads(evidence.read_bytes())
    if damage == "extra":
        (root / "scripts/new.py").touch()
    elif damage == "deleted":
        (root / "configs/sample").unlink()
    elif damage == "duplicate":
        data["blobs"].append(data["blobs"][0])
    elif damage == "omitted":
        data["blobs"].pop()
    else:
        data["blobs"][0]["sha"] = SHA
    evidence.write_text(json.dumps(data))
    assert source.check_source(commit, evidence, root=root).status == "FAIL"


def test_checkout(archive: tuple[Path, Path, str]) -> None:
    root, evidence, commit = archive
    (root / ".git").mkdir()
    listing = b"".join(
        f"100644 blob {item['sha']}\t{item['path']}\0".encode()
        for item in json.loads(evidence.read_bytes())["blobs"]
    )
    replies = [commit.encode(), SHA.encode(), b"", listing]
    with patch.object(source.subprocess, "check_output", side_effect=replies) as git:
        assert source.check_source(commit, root=root).status == "PASS"
        assert all("--no-optional-locks" in call.args[0] for call in git.call_args_list)
        assert "configs" in git.call_args_list[2].args[0]
    for dirty, expected in ((b" M configs/pilot.yaml", commit), (b"", SHA)):
        with patch.object(source, "_git", side_effect=[*replies[:2], dirty]):
            result = source.check_source(expected, root=root)
        assert result.status == "FAIL"
        assert result.observed["dirty"] is bool(dirty)


def test_settings_and_fingerprints(tmp_path: Path) -> None:
    folder = shutil.copytree(ROOT / "configs", tmp_path / "configs")
    result = source.check_configurations(tmp_path)
    assert result.status == "PASS"
    for name, runs, evaluations in (("pilot", 5, 105), ("primary", 500, 10500)):
        observed = result.observed[name]
        assert (observed["runs"], observed["evaluations"]) == (runs, evaluations)
        assert (observed["checkpoints"], observed["rounds"]) == (21, 20)
        settings = yaml.safe_load((folder / f"{name}.yaml").read_bytes())
        classifier = folder / "classifier.yaml"
        settings["classifier"] = yaml.safe_load(classifier.read_bytes())
        payload = json.dumps(settings, sort_keys=True).encode()
        assert observed["effective_sha256"] == hashlib.sha256(payload).hexdigest()
    pilot = folder / "pilot.yaml"
    pilot.write_bytes(pilot.read_bytes() + b"\n")
    after = source.check_configurations(tmp_path).observed["pilot"]
    before = result.observed["pilot"]
    assert before["file_sha256"] != after["file_sha256"]
    assert before["effective_sha256"] == after["effective_sha256"]
    pilot.write_bytes((folder / "primary.yaml").read_bytes())
    assert source.check_configurations(tmp_path).status == "FAIL"


@pytest.mark.parametrize("name,line", [
    ("features", "batch_size: 128"), ("classifier", "C: 1.0"),
    ("pilot", "seeds: [81]"), ("primary", "other: 1"),
])
def test_configuration_rejection(tmp_path: Path, name: str, line: str) -> None:
    folder = shutil.copytree(ROOT / "configs", tmp_path / "configs")
    with (folder / f"{name}.yaml").open("a") as stream:
        stream.write(f"\n{line}\n")
    assert source.check_configurations(tmp_path).status == "FAIL"


def test_full_size_synthetic_cache(tmp_path: Path) -> None:
    def rows(size: int) -> Embeddings:
        features = np.zeros((size, 512), dtype=np.float32)
        features[:, 0] = 1
        ids = np.arange(size, dtype=np.int64)
        return Embeddings(features, ids % 10, ids)

    root = tmp_path / "synthetic"
    profile = env.load_environment_profile()
    assert probes.check_feature_cache(root, profile).status == "FAIL"
    metadata = save_cache(
        root, {"train": rows(50000), "test": rows(10000)}, batch_size=128,
        num_workers=0, device=torch.device("cpu"), source_commit=SHA,
    )
    original = {p.name: p.stat().st_mtime_ns for p in root.iterdir()}
    raw = (root / "metadata.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    reference = replace(profile, metadata_file_sha256=digest)
    wrong = probes.check_feature_cache(root, reference)
    assert wrong.status == "FAIL" and wrong.observed["source_commit"] == SHA
    reference = replace(reference, feature_source_commit=SHA)
    valid = probes.check_feature_cache(root, reference)
    assert valid.status == "PASS"
    assert valid.observed["metadata_file_sha256"] == digest
    canonical = json.dumps(metadata, sort_keys=True).encode()
    fingerprint = hashlib.sha256(canonical).hexdigest()
    assert valid.observed["feature_manifest_sha256"] == fingerprint
    assert valid.observed["feature_manifest_sha256"] != digest
    assert valid.observed["partitions"]["train"]["class_counts_0_to_9"] == [5000] * 10
    assert {p.name: p.stat().st_mtime_ns for p in root.iterdir()} == original
    (root / "metadata.json").write_bytes(raw + b"\n")
    assert probes.check_feature_cache(root, reference).status == "FAIL"
    (root / "metadata.json").write_bytes(raw)
    (root / "test_labels.npy").write_bytes(b"damage")
    assert probes.check_feature_cache(root, reference).status == "FAIL"


@pytest.fixture
def roots(tmp_path: Path) -> tuple[Path, Path]:
    cache = tmp_path / "cache"
    output = tmp_path / "output"
    cache.mkdir()
    output.mkdir()
    return output, cache


@pytest.mark.parametrize("fault", ["none", "permission", "lock", "publication"])
def test_disposable_probe(
    roots: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    output, cache = roots
    study = output / "pilot" / "existing"
    study.mkdir(parents=True)
    file = study / "manifest.json"
    file.write_bytes(b"preserve")
    before = set(output.rglob("*"))
    if fault == "permission":
        fail = Mock(side_effect=PermissionError)
        monkeypatch.setattr(probes.tempfile, "mkdtemp", fail)
    if fault == "lock":
        monkeypatch.setattr(storage.fcntl, "flock", Mock())
    if fault == "publication":
        monkeypatch.setattr(storage.os, "replace", Mock(side_effect=OSError))
    result = probes.check_storage(output, cache)
    assert result.status == ("PASS" if fault == "none" else "FAIL")
    if fault == "none":
        assert all(result.observed.values())
    assert file.read_bytes() == b"preserve"
    assert set(output.rglob("*")) == before
    assert probes.check_storage(study, cache).status == "FAIL"


def test_reject_overlaps_and_aliases(roots: tuple[Path, Path]) -> None:
    output, cache = roots
    alias = output / "alias"
    alias.symlink_to(cache)
    (output / "pilot").symlink_to(cache)
    with patch.object(probes.tempfile, "mkdtemp", side_effect=AssertionError):
        for root, other in (
            (cache, cache), (cache.parent, cache), (output, output.parent),
            (alias, cache), (output, cache),
        ):
            assert probes.check_storage(root, other).status == "FAIL"
        for path in (cache / "report", output / "report", alias / "new"):
            with pytest.raises(ValueError):
                probes.write_report({}, path, cache, output)


def test_unknown_resources() -> None:
    with (
        patch.object(probes.os, "cpu_count", return_value=None),
        patch.object(probes, "_available_memory", side_effect=OSError),
        patch.object(probes.shutil, "disk_usage", side_effect=OSError),
    ):
        result = probes.check_resources(None)
    assert result.status == "WARN" and not result.mandatory
    for name in ("logical_cpus", "disk_free_bytes", "available_ram_bytes"):
        assert result.observed[name] is None


def test_gate_is_fail_closed() -> None:
    # Logical truth table only. Never issue or store a synthetic production report.
    checks = [Check(key, key, "PASS", True) for key in preflight._REQUIRED]
    warning = Check("platform", "kernel", "WARN", "reference", mandatory=False)
    assert preflight.summarize("preflight", checks + [warning])["ready"]
    assert not preflight.summarize("inspect", checks)["ready"]
    assert not preflight.summarize("preflight", checks[:-1])["ready"]
    assert not preflight.summarize("preflight", checks + checks)["ready"]
    for status in ("NOT_CHECKED", "FAIL", "WARN"):
        changed = [replace(checks[0], status=status), *checks[1:]]
        assert not preflight.summarize("preflight", changed)["ready"]


def test_strict_report(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            probes.write_report({"bad": value}, path, None, None)
        assert not path.exists()
    probes.write_report({"unknown": None}, path, None, None)
    with pytest.raises(FileExistsError):
        probes.write_report({}, path, None, None)
    assert json.loads(path.read_bytes()) == {"unknown": None}


def invoke(*args: str) -> int:
    with (
        patch.object(sys, "path", sys.path.copy()),
        patch.object(sys, "argv", [str(SCRIPT), *args]),
        pytest.raises(SystemExit) as exc,
    ):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    return exc.value.code


def test_cli_no_comparative_actions(roots: tuple[Path, Path]) -> None:
    output, cache = roots
    report = output.parent / "inspect.json"
    with (
        patch.object(LogisticRegression, "fit", side_effect=AssertionError),
        patch("al_discovery.study.run_study", side_effect=AssertionError),
        patch("al_discovery.experiment.run_experiment", side_effect=AssertionError),
        patch("al_discovery.pipeline.load_cifar10", side_effect=AssertionError),
        patch("al_discovery.pipeline.build_extractor", side_effect=AssertionError),
        patch("torch.hub.download_url_to_file", side_effect=AssertionError),
        patch("socket.socket.connect", side_effect=AssertionError),
    ):
        assert invoke("--help") == 0
        assert invoke("preflight") == 2
        with (
            patch("al_discovery.cache.load_cache", side_effect=AssertionError),
            patch.object(probes.tempfile, "mkdtemp", side_effect=AssertionError),
        ):
            assert invoke("inspect", "--report", str(report)) == 0
            assert invoke("inspect", "--report", str(report)) == 1
        data = json.loads(report.read_bytes())
        assert not data["ready"] and data["mode"] == "inspect"
        assert datetime.fromisoformat(data["timestamp_utc"]).tzinfo == timezone.utc
        assert {"cache", "storage"} <= set(data["blockers"])
        negative = report.with_name("negative.json")
        assert invoke(
            "preflight", "--cache-root", str(cache), "--output-root", str(output),
            "--expected-commit", SHA, "--report", str(negative),
        ) == 1
    data = json.loads(negative.read_bytes())
    assert not data["ready"] and "cache" in data["failures"]
    assert str(output.parent) not in negative.read_text()
    assert not list(output.iterdir()) and not list(cache.iterdir())


def test_unreviewed_profile(tmp_path: Path) -> None:
    path = tmp_path / "unapproved.yaml"
    path.write_text(env.PROFILE.read_text().replace("3.13.18", "3.13.17"))
    report = preflight.run_preflight("preflight", profile=path)
    assert not report["ready"]
    assert "profile" in report["failures"]
    assert "cache" in report["blockers"]


def test_wrong_backend_with_correct_thread_limit() -> None:
    with (
        patch.object(experiment.platform, "system", return_value="Linux"),
        patch.object(experiment, "threadpool_info", return_value=[
            dict(user_api="blas", internal_api="other", version="1", num_threads=1)
        ]),
    ):
        result = env.check_blas(env.load_environment_profile())
    assert result.status == "FAIL"
    assert result.observed["threads"] == [1]


def test_runtime_package_import_error(host: dict) -> None:
    pins = env.load_pins(ROOT / env.PINS)
    host["packages"]["scipy"]["errors"] = ["ImportError"]
    result = by_id(env.check_packages(pins, host))["package.scipy"]
    assert result.status == "FAIL" and "ImportError" in result.diagnostic


def test_probe_leaves_unowned_file(roots: tuple[Path, Path]) -> None:
    output, cache = roots
    original = storage.publish

    def unexpected(path: Path, payload: bytes, **kwargs: bool) -> None:
        original(path, payload, **kwargs)
        path.with_name("unrelated").write_bytes(b"keep")

    with patch.object(storage, "publish", unexpected):
        result = probes.check_storage(output, cache)
    assert result.status == "FAIL"
    (foreign,) = output.rglob("unrelated")
    assert foreign.read_bytes() == b"keep"


def test_invalid_commit_not_echoed(archive: tuple[Path, Path, str]) -> None:
    root, evidence, _ = archive
    result = source.check_source("private-input", evidence, root=root)
    assert result.status == "NOT_CHECKED"
    assert "private-input" not in repr(result)
