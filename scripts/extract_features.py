"""Command-line entry point for frozen CIFAR-10 feature extraction."""

import argparse
from pathlib import Path
from time import perf_counter

from al_discovery.pipeline import load_config, run_pipeline


def main(argv: list[str] | None = None) -> None:
    """Apply runtime overrides and report total wall time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/features.yaml")
    )
    parser.add_argument("--data-root")
    parser.add_argument("--cache-root")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument(
        "--source-commit", help="Full Git SHA for archive builds"
    )
    parser.add_argument(
        "--download", action="store_true", help="Allow CIFAR-10 download"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--force", action="store_true", help="Rebuild an existing cache"
    )
    mode.add_argument(
        "--validate-only", action="store_true", help="Check cache offline"
    )
    mode.add_argument(
        "--check-config", action="store_true", help="Check settings only"
    )
    args = parser.parse_args(argv)
    start = perf_counter()
    try:
        config = load_config(
            args.config,
            data_root=args.data_root,
            cache_root=args.cache_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
            source_commit=args.source_commit,
        )
        if args.check_config:
            print(f"Valid configuration: {config}")
        else:
            run_pipeline(
                config,
                download=args.download,
                force=args.force,
                validate_only=args.validate_only,
            )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Extraction error: {exc}\n")
    print(f"Elapsed: {perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
