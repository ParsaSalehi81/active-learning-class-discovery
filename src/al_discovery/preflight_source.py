"""Offline Git object verification and scientific configuration checks."""

import base64
import hashlib
import json
import re
import subprocess
from dataclasses import asdict
from pathlib import Path

from .preflight_checks import Check, diagnostic
from .preflight_environment import ROOT, read_yaml

_SCOPE = ("src", "scripts", "configs", "requirements", "pyproject.toml",
          "requirements.txt")
_SHA = re.compile("[0-9a-f]{40}")


def _git_hash(kind: str, data: bytes) -> str:
    header = f"{kind} {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


def _tree_id(directory: dict) -> str:
    """Rebuild Git's sorted tree body from nested directories and blob IDs."""
    entries = {}
    for name, value in directory.items():
        if isinstance(value, dict):
            mode, sha = "40000", _tree_id(value)
            key = name.encode() + b"/"
        else:
            mode, sha = value
            key = name.encode()
        entries[key] = f"{mode} {name}\0".encode() + bytes.fromhex(sha)
    return _git_hash("tree", b"".join(entries[k] for k in sorted(entries)))


def _snapshot(evidence: Path, commit: str) -> tuple[str, dict[str, str]]:
    """Bind the complete recursive blob listing to an independent commit body."""
    document = json.loads(evidence.read_bytes())
    if not isinstance(document, dict) or document.keys() != {"commit_base64", "blobs"}:
        raise ValueError("Invalid snapshot evidence fields")
    body = base64.b64decode(document["commit_base64"], validate=True)
    if _git_hash("commit", body) != commit or not isinstance(document["blobs"], list):
        raise ValueError("Wrong commit or missing blobs")
    tree = {}
    blobs = {}
    for item in document["blobs"]:
        name, mode, sha = item["path"], item["mode"], item["sha"]
        if (
            mode not in ("100644", "100755") or not _SHA.fullmatch(sha)
            or not isinstance(name, str) or "\0" in name
            or any(part in ("", ".", "..") for part in name.split("/"))
        ):
            raise ValueError("Unsupported Git entry")
        *parents, filename = name.split("/")
        directory = tree
        for parent in parents:
            directory = directory.setdefault(parent, {})
            if not isinstance(directory, dict):
                raise ValueError("Conflicting Git paths")
        if filename in directory:
            raise ValueError("Duplicate Git path")
        directory[filename] = mode, sha
        blobs[name] = sha
    tree_id = _tree_id(tree)
    if not body.startswith(f"tree {tree_id}\n".encode()):
        raise ValueError("Incomplete or inconsistent tree")
    return tree_id, blobs


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(
        ["git", "--no-optional-locks", *args], cwd=root,
        stderr=subprocess.PIPE, timeout=15,
    )


def _checkout_blobs(root: Path) -> dict[str, str]:
    blobs = {}
    for entry in _git(root, "ls-tree", "-rz", "HEAD", "--", *_SCOPE).split(b"\0"):
        if entry:
            header, name = entry.split(b"\t", 1)
            mode, kind, sha = header.decode().split()
            if mode not in ("100644", "100755") or kind != "blob":
                raise ValueError("Expected regular files")
            blobs[name.decode()] = sha
    return blobs


def _verify_files(root: Path, blobs: dict[str, str]) -> int:
    expected = {p: sha for p, sha in blobs.items() if p.split("/")[0] in _SCOPE}
    actual = set()

    def visit(path: Path) -> None:
        if path.is_symlink():
            raise ValueError("Symlink in source")
        if path.is_dir():
            if path.name in ("__pycache__", "al_discovery.egg-info"):
                return
            for child in path.iterdir():
                visit(child)
        elif path.name != ".DS_Store":
            key = path.relative_to(root).as_posix()
            if not path.is_file() or key not in expected:
                raise ValueError("Unexpected source entry")
            if _git_hash("blob", path.read_bytes()) != expected[key]:
                raise ValueError("Source bytes changed")
            actual.add(key)

    for name in _SCOPE:
        visit(root / name)
    if actual != expected.keys():
        raise ValueError("Missing source files")
    return len(actual)


def check_source(
    expected_commit: str | None, evidence: Path | None = None, *, root: Path = ROOT,
) -> Check:
    """Compare HEAD or independently supplied Git evidence with live files."""
    git = (root / ".git").exists() or (root / ".git").is_symlink()
    observed = {"method": "git" if git else "snapshot", "commit": None,
                "tree": None, "verified_files": None, "dirty": None}
    expected = (expected_commit or "").lower()
    valid = bool(_SHA.fullmatch(expected))
    requirement = expected if valid else "Full reviewed commit"
    stage = "Check Git access and HEAD"
    try:
        if git:
            observed["commit"] = _git(root, "rev-parse", "HEAD").decode().strip()
            observed["tree"] = _git(root, "rev-parse", "HEAD^{tree}").decode().strip()
            observed["dirty"] = bool(_git(
                root, "status", "--porcelain", "--untracked-files=all", "--", *_SCOPE
            ))
            if observed["dirty"]:
                stage = "Source or configuration differs from HEAD"
                raise ValueError(stage)
            if expected_commit is not None and observed["commit"] != expected:
                stage = "Reviewed commit differs from HEAD"
                raise ValueError(stage)
            blobs = _checkout_blobs(root)
        elif evidence is not None and valid:
            stage = "Check original commit body and complete recursive Git tree"
            observed["tree"], blobs = _snapshot(evidence, expected)
            observed["commit"] = expected
        else:
            return Check("source", "Source identity", "NOT_CHECKED", requirement,
                         observed, "Snapshot requires reviewed SHA and Git evidence")
        stage = "Compare live source and config files against Git blobs"
        observed["verified_files"] = _verify_files(root, blobs)
    except (OSError, ValueError, TypeError, KeyError, RecursionError,
            subprocess.SubprocessError) as exc:
        return Check("source", "Source identity", "FAIL", requirement,
                     observed, f"{stage} ({diagnostic(exc)})")
    return Check("source", "Source identity", "PASS" if valid else "NOT_CHECKED",
                 requirement, observed, "" if valid else "Supply a reviewed SHA")


def check_configurations(root: Path = ROOT) -> Check:
    """Use production loaders and unbound schedules. Never construct a study."""
    expected = {"pilot": [5, 105], "primary": [500, 10500]}
    observed = {}
    name = "loaders"
    try:
        from .classifier import load_classifier_config
        from .pipeline import load_config
        from .run_config import _digest
        from .study_config import load_study_config

        for name in ("features", "classifier", "pilot", "primary"):
            path = root / "configs" / f"{name}.yaml"
            record = {"file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            observed[name] = record
            settings = read_yaml(path)
            if name == "features":
                # Validate extraction settings, never select a GPU for comparison.
                if settings.get("device") != "auto":
                    raise ValueError("Unexpected extraction device policy")
                load_config(path, device="cpu")
            elif name == "classifier":
                settings = asdict(load_classifier_config(path))
                record["settings"] = settings
            else:
                config = load_study_config(path)
                runs = len(config.schedule())
                rounds = config.annotation_budget // config.batch_size
                checkpoints = rounds + 1
                evaluations = runs * checkpoints
                settings = asdict(config)
                record.update(settings=settings, runs=runs, rounds=rounds,
                              checkpoints=checkpoints, evaluations=evaluations)
                if (config.study_type != name or rounds != 20
                        or [runs, evaluations] != expected[name]):
                    raise ValueError("Schedule or namespace differs")
            record["effective_sha256"] = _digest(settings)
    except (ValueError, TypeError, OSError, ImportError, RuntimeError,
            AttributeError) as exc:
        return Check("configurations", "Approved settings and schedules", "FAIL",
                     expected, observed, f"Check {name} ({diagnostic(exc)})")
    return Check("configurations", "Approved settings and schedules", "PASS",
                 expected, observed)
