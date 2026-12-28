"""Inspect or execute the fixed random acquisition validation."""

import argparse
from dataclasses import asdict
from pathlib import Path

from al_discovery.random_evidence import run_validation
from al_discovery.random_simulation import InvariantFailure
from al_discovery.random_validation import (
    MathematicalFailure,
    ValidationConfig,
    exact_reference,
    load_validation_config,
)


def _describe(config: ValidationConfig, root: Path | None, name: str | None) -> None:
    ref = exact_reference(config)
    print(" ".join(f"{key}={value}" for key, value in asdict(config).items()))
    print(f"checkpoints={list(config.checkpoints)}")
    print(f"E[T]={float(ref.first_position)} E[C]={float(ref.capped_cost)}")
    print(
        f"F(B)={float(ref.discovery(config.annotation_budget))} "
        f"S(B)={float(ref.survival[-1])}"
    )
    print(
        f"two-sided binomial tests={config.test_count} "
        f"Bonferroni review if raw p <= {config.individual_alpha}"
    )
    print(f"Planned directory {root or '<output-root>'}/{name or '<validation-id>'}/")
    print(
        "manifest.json results.json discovery_curve.csv validation_report.md "
        "figures/{discovery,deviations,survival}.{png,pdf}"
    )


def main(argv: list[str] | None = None) -> None:
    """Only explicit run mode can create validation evidence."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("check-config", "dry-run", "run"))
    parser.add_argument("--config", type=Path, required=True, help="Validation YAML")
    parser.add_argument("--output-root", type=Path, help="Dedicated validation root")
    parser.add_argument("--validation-id", help="Unused ID within the validation root")
    args = parser.parse_args(argv)
    try:
        config = load_validation_config(args.config)
    except (OSError, ValueError) as exc:
        parser.error(f"Invalid configuration: {exc}")
    if args.mode == "check-config":
        print("Valid random validation configuration")
        return
    if args.mode == "dry-run":
        _describe(config, args.output_root, args.validation_id)
        return
    if args.output_root is None or not args.validation_id:
        parser.error("run requires --output-root and --validation-id")
    try:
        status = run_validation(config, args.output_root, args.validation_id)
    except MathematicalFailure as exc:
        parser.exit(4, f"Deterministic mathematical failure: {exc}\n")
    except InvariantFailure as exc:
        parser.exit(5, f"Implementation invariant failure: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Preserve any partial evidence.\n")
    except Exception as exc:
        parser.exit(1, f"Technical failure ({type(exc).__name__}): {exc}\n")
    folder = args.output_root / args.validation_id
    if status == "review":
        parser.exit(3, f"Statistical discrepancy requires investigation in {folder}\n")
    print(f"Statistically consistent. Evidence in {folder}")


if __name__ == "__main__":
    main()
