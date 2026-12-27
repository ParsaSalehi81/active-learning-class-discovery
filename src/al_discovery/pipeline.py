"""Configure and run a complete two-partition feature cache build."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from .cache import (
    SCIENTIFIC_SETTINGS,
    SOURCE_SHA,
    check_destination,
    load_cache,
    save_cache,
)
from .data import (
    PARTITION_SIZES,
    load_cifar10,
    make_feature_loader,
    validate_cifar10,
)
from .features import (
    build_extractor,
    extract_embeddings,
    get_transform,
    select_device,
)

_RUNTIME_FIELDS = {
    "data_root",
    "cache_root",
    "batch_size",
    "num_workers",
    "device",
}


@dataclass(frozen=True)
class FeatureConfig:
    """Effective runtime settings after scientific validation."""

    data_root: Path
    cache_root: Path
    batch_size: int
    num_workers: int
    device: torch.device
    source_commit: str | None


def load_config(
    path: str | Path, *, source_commit: str | None = None, **overrides: Any
) -> FeatureConfig:
    """Read safe YAML and apply only supplied runtime overrides."""
    try:
        settings = yaml.safe_load(Path(path).read_text("utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}") from exc
    if not isinstance(settings, dict):
        raise ValueError("Expected a YAML mapping")
    required = _RUNTIME_FIELDS.union(SCIENTIFIC_SETTINGS)
    if settings.keys() != required or not overrides.keys() <= _RUNTIME_FIELDS:
        raise ValueError(
            f"Expected configuration keys: {', '.join(sorted(required))}"
        )
    for key, value in SCIENTIFIC_SETTINGS.items():
        if type(settings[key]) is not type(value) or settings[key] != value:
            raise ValueError(f"Unsupported {key}. Expected {value}")
    settings.update({k: v for k, v in overrides.items() if v is not None})
    for key in ("data_root", "cache_root"):
        if (
            not isinstance(settings[key], (str, Path))
            or not str(settings[key]).strip()
        ):
            raise ValueError(f"{key} must be a nonempty path")
    data_root = Path(settings["data_root"]).expanduser()
    cache_root = Path(settings["cache_root"]).expanduser()
    if data_root.resolve().is_relative_to(cache_root.resolve()):
        raise ValueError("cache_root must not contain data_root")
    batch_size = settings["batch_size"]
    workers = settings["num_workers"]
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if type(workers) is not int or workers < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    if source_commit is not None and not SOURCE_SHA.fullmatch(source_commit):
        raise ValueError(
            "source_commit must be a full 40-digit hexadecimal Git SHA"
        )
    return FeatureConfig(
        data_root,
        cache_root,
        batch_size,
        workers,
        select_device(settings["device"]),
        source_commit,
    )


def run_pipeline(
    config: FeatureConfig,
    *,
    download: bool = False,
    force: bool = False,
    validate_only: bool = False,
) -> None:
    """Validate or reuse before touching CIFAR-10 or constructing a network."""
    root = config.cache_root
    if validate_only and force:
        raise ValueError("Cannot rebuild in validation-only mode")
    if validate_only or (not force and root.is_dir() and any(root.iterdir())):
        try:
            metadata = load_cache(root).metadata
        except ValueError as exc:
            raise ValueError(f"{exc}. Use --force to rebuild") from exc
        action = "Validated" if validate_only else "Reused"
    else:
        check_destination(root, force=force)
        transform = get_transform()
        datasets = {}
        for split in PARTITION_SIZES:
            print(f"Loading and validating CIFAR-10 {split}", flush=True)
            dataset = load_cifar10(
                config.data_root, split, transform=transform, download=download
            )
            validate_cifar10(dataset, split)
            datasets[split] = dataset

        print(f"Loading pretrained ResNet-18 on {config.device}", flush=True)
        model = build_extractor(config.device)
        partitions = {}
        for split, dataset in datasets.items():
            print(f"Extracting {split} ({len(dataset)} images)", flush=True)
            loader = make_feature_loader(
                dataset,
                batch_size=config.batch_size,
                num_workers=config.num_workers,
                pin_memory=config.device.type == "cuda",
            )
            partitions[split] = extract_embeddings(
                model, loader, dataset.dataset.targets, config.device
            )
        print("Writing and validating arrays and metadata", flush=True)
        metadata = save_cache(
            root,
            partitions,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            device=config.device,
            source_commit=config.source_commit,
            force=force,
        )
        action = "Created and validated"

    sizes = metadata["specification"]["partitions"]
    counts = ", ".join(
        f"{key}={value['samples']}" for key, value in sizes.items()
    )
    print(f"{action} cache ({counts}) at {root}")
    print(f"Manifest: {root / 'metadata.json'}")
