"""Strict Colab reference profile and scoped runtime measurements."""

import hashlib
import importlib
import platform
import re
from dataclasses import dataclass, fields
from importlib import metadata
from pathlib import Path

from .preflight_checks import Check, diagnostic

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "configs/production_environment.yaml"
PINS = "requirements/colab-cpu.txt"
# matplotlib and pytest are distribution checks only. Avoid startup of
# plotting backends or test plugins during read-only inspection.
_MODULES = {
    "numpy": "numpy", "scipy": "scipy", "scikit-learn": "sklearn",
    "torch": "torch", "torchvision": "torchvision", "Pillow": "PIL",
    "PyYAML": "yaml", "threadpoolctl": "threadpoolctl",
    "matplotlib": None, "pytest": None,
}


@dataclass(frozen=True)
class Profile:
    """The reviewed YAML describes the host and points to one pin set."""

    schema_version: int
    runtime: str
    system: str
    machine: str
    python: str
    requirements: str
    execution: str
    blas_threads: int
    blas: list[str]
    observed_platform: str
    feature_source_commit: str
    metadata_file_sha256: str


def read_yaml(path: Path) -> dict:
    """Reject duplicate keys even in the less restrictive feature YAML."""
    import yaml

    class UniqueLoader(yaml.SafeLoader):
        def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
            mapping = super().construct_mapping(node, deep)
            if len(mapping) != len(node.value):
                raise ValueError("Duplicate YAML keys")
            return mapping

    try:
        values = yaml.load(path.read_bytes(), Loader=UniqueLoader)
    except (yaml.YAMLError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError("Invalid YAML") from exc
    if type(values) is not dict:
        raise ValueError("Expected a mapping")
    return values


def load_environment_profile(path: Path = PROFILE) -> Profile:
    """Validate schema and policy. Production additionally binds file bytes."""
    values = read_yaml(path)
    if values.keys() != {field.name for field in fields(Profile)}:
        raise ValueError("Incorrect profile fields")
    profile = Profile(**values)
    if (
        any(type(values[k]) is not str for k in values if k not in {
            "schema_version", "blas_threads", "blas"
        })
        or type(profile.schema_version) is not int or profile.schema_version != 1
        or type(profile.blas_threads) is not int or profile.blas_threads != 1
        or profile.runtime != "Google Colab CPU"
        or profile.execution != "sequential CPU"
        or profile.system != "Linux" or profile.machine != "x86_64"
        or profile.requirements != PINS
        or not re.fullmatch(r"\d+\.\d+\.\d+", profile.python)
        or not re.fullmatch("[0-9a-f]{40}", profile.feature_source_commit)
        or not re.fullmatch("[0-9a-f]{64}", profile.metadata_file_sha256)
        or not profile.observed_platform.strip()
        or type(profile.blas) is not list or not profile.blas
        or any(type(b) is not str or not re.fullmatch(r"openblas [\w.]+", b)
               for b in profile.blas)
    ):
        raise ValueError("Invalid production profile")
    return profile


def load_pins(path: Path) -> dict[str, str]:
    """Accept exactly one literal version per required distribution."""
    pins = {}
    for line in path.read_text("utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([\w-]+)==(\d+\.\d+\.\d+(?:\+cpu)?)", line)
        if not match or match[1] in pins:
            raise ValueError("Invalid or repeated package pin")
        name, version = match.groups()
        if version.endswith("+cpu") != (name in {"torch", "torchvision"}):
            raise ValueError("Incorrect CPU suffix")
        pins[name] = version
    if pins.keys() != _MODULES.keys():
        raise ValueError("Incorrect production package set")
    return pins


def check_profile(path: Path) -> tuple[Check, Profile | None, dict[str, str]]:
    """Allow only the reviewed profile or a byte-identical copy."""
    expected = "Reviewed profile and complete CPU requirements"
    observed = {}
    pins = {}
    try:
        pins = load_pins(ROOT / PINS)
        observed["requirements_sha256"] = hashlib.sha256(
            (ROOT / PINS).read_bytes()
        ).hexdigest()
        observed["profile_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.read_bytes() != PROFILE.read_bytes():
            raise ValueError("Profile differs from reviewed source")
        profile = load_environment_profile(PROFILE)
    except (ValueError, ImportError, OSError) as exc:
        detail = f"{diagnostic(exc)}. Check profile bytes, YAML keys and pins."
        return Check("profile", "Production profile", "FAIL", expected,
                     observed, detail), None, pins
    check = Check("profile", "Production profile", "PASS", expected, observed)
    return check, profile, pins


def _package(name: str, module: str | None) -> dict:
    result = {"distribution": None, "imported": None, "errors": []}
    try:
        result["distribution"] = metadata.version(name)
    except (metadata.PackageNotFoundError, OSError) as exc:
        result["errors"].append(diagnostic(exc))
    if module:
        try:
            result["imported"] = str(importlib.import_module(module).__version__)
        except (ImportError, OSError, RuntimeError, AttributeError, ValueError) as exc:
            result["errors"].append(diagnostic(exc))
    return result


def inspect_environment() -> dict:
    """Observe distribution and runtime versions without fitting or loading data."""
    packages = {key: _package(key, module) for key, module in _MODULES.items()}
    try:
        importlib.import_module("google.colab")
        colab_error = None
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError) as exc:
        colab_error = diagnostic(exc)
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "colab_module": colab_error is None,
        "colab_error": colab_error,
        "packages": packages,
    }


def check_blas(profile: Profile) -> Check:
    """Measure under exactly the engine's BLAS scope, including on macOS."""
    expected = {"libraries": sorted(profile.blas), "threads": profile.blas_threads}
    observed = None
    try:
        from .experiment import _single_threaded_blas, threadpool_info

        with _single_threaded_blas() as description:
            pools = [p for p in threadpool_info() if p["user_api"] == "blas"]
            observed = {
                "description": description,
                "threads": [p["num_threads"] for p in pools],
            }
            valid = (
                description == ", ".join(expected["libraries"]) + " (1 thread)"
                and observed["threads"] == [1] * len(profile.blas)
            )
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError) as exc:
        detail = f"{diagnostic(exc)}. Check BLAS control, imports and restoration."
        if str(exc) in {
            "BLAS thread limit was not applied", "Could not limit Accelerate BLAS",
            "Cannot verify a single-threaded BLAS backend",
            "Could not restore Accelerate BLAS",
        }:
            detail = str(exc)
        return Check("blas", "Scoped BLAS", "FAIL", expected, observed, detail)
    return Check("blas", "Scoped BLAS", "PASS" if valid else "FAIL", expected,
                 observed, "" if valid else f"Observed {description}")


def check_packages(pins: dict[str, str], host: dict) -> list[Check]:
    """Compare distributions and imports even when YAML cannot be loaded."""
    checks = []
    for name, module in _MODULES.items():
        actual = host["packages"][name]
        pin = pins[name]
        valid = (
            not actual["errors"] and actual["distribution"] == pin
            and (module is None or actual["imported"] == pin)
        )
        detail = f"Expected {pin}, installed {actual['distribution']}"
        if module:
            detail += f", imported {actual['imported']}"
        if actual["errors"]:
            detail += " " + " ".join(actual["errors"])
        checks.append(Check(
            f"package.{name}", f"{name} version", "PASS" if valid else "FAIL",
            pin, actual, "" if valid else detail,
        ))
    return checks


def check_environment(
    profile: Profile, pins: dict[str, str], host: dict,
) -> list[Check]:
    """Compare exact pins, host policy and effective numerical controls."""
    checks = []
    for key, expected in (
        ("python", profile.python), ("system", profile.system),
        ("machine", profile.machine), ("colab_module", True),
        ("platform", profile.observed_platform),
    ):
        actual = host[key]
        advisory = key == "platform"
        status = "PASS" if actual == expected else "WARN" if advisory else "FAIL"
        detail = f"Expected {expected}, found {actual}"
        if key == "colab_module":
            detail = "Google Colab runtime module unavailable"
            if host.get("colab_error"):
                detail += f" ({host['colab_error']})"
        checks.append(Check(
            key, f"Runtime {key}", status, expected, actual,
            "" if actual == expected else detail,
            mandatory=not advisory,
        ))
    checks.extend(check_packages(pins, host))
    try:
        import sklearn
        import torch

        actual = {
            "default_device": torch.get_default_device().type,
            "array_api_dispatch": sklearn.get_config()["array_api_dispatch"],
            "cuda_build": torch.version.cuda,
        }
        expected = {"default_device": "cpu", "array_api_dispatch": False,
                    "cuda_build": None}
        valid = actual == expected
        cpu = Check("cpu", profile.execution, "PASS" if valid else "FAIL",
                    expected, actual, "" if valid else "Check CPU build and defaults")
    except (
        ImportError, AttributeError, OSError, RuntimeError, KeyError, ValueError,
    ) as exc:
        cpu = Check("cpu", profile.execution, "FAIL", "CPU defaults", None,
                    f"{diagnostic(exc)}. Check torch and sklearn imports.")
    return [*checks, cpu, check_blas(profile)]
