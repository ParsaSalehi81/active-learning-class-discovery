"""Inspect a fixed schedule or operate on a persistent study."""

import argparse
import subprocess
from pathlib import Path

from al_discovery.cache import load_cache
from al_discovery.study import MODES, run_study
from al_discovery.study_config import StudyConfig, load_study_config
from al_discovery.summary import SummaryError


def _describe(config: StudyConfig) -> None:
    keys = config.schedule()
    count = len(keys)
    rounds = config.annotation_budget // config.batch_size
    fits = count * (rounds + 1)
    print(
        f"{config.study_type} runs={count} "
        f"pairs={len({key[:2] for key in keys})} checkpoints_per_run={rounds + 1} "
        f"checkpoints={fits} rounds={count * rounds} "
        f"annotations={count * config.annotation_budget} fits={fits}"
    )
    print(f"missing_classes={list(config.missing_classes)}")
    print(f"seeds={list(config.seeds)}")
    print(f"strategies={list(config.strategies)}")


def main(argv: list[str] | None = None) -> None:
    """Parse explicit modes. Inspection never opens a feature cache."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "mode",
        choices=("check-config", "dry-run", *MODES),
        help="Only start and resume can execute experiments",
    )
    parser.add_argument("--config", type=Path, required=True, help="Study YAML")
    parser.add_argument("--cache-root", type=Path, help="Verified feature cache")
    parser.add_argument("--output-root", type=Path, default=Path("results/local"))
    parser.add_argument("--study-id", help="Unique ID within the study type")
    parser.add_argument("--source-commit", help="Full caller-verified snapshot SHA")
    args = parser.parse_args(argv)
    try:
        config = load_study_config(args.config)
        if args.mode == "check-config":
            print(f"Valid {config.study_type} configuration")
            return
        if args.mode == "dry-run":
            _describe(config)
            return
        if not args.study_id or args.cache_root is None:
            parser.error("this mode requires --study-id and --cache-root")
        result = run_study(
            config,
            load_cache(args.cache_root),
            output_root=args.output_root,
            study_id=args.study_id,
            source_commit=args.source_commit,
            mode=args.mode,
        )
        if result.pending:
            parser.exit(1, f"Incomplete study ({result.pending} pending)\n")
        if args.mode == "validate":
            print("Verified complete records and summaries")
    except SummaryError as exc:
        parser.exit(1, f"Complete valid records. {exc}. Regenerate with summarize.\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Check records before resuming.\n")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Study error ({type(exc).__name__}) {exc}\n")


if __name__ == "__main__":
    main()
