"""Analyze an extracted primary study without changing its evidence."""

import argparse
from pathlib import Path

from al_discovery.analysis_export import run_analysis
from al_discovery.analysis_input import load_analysis_config


def main(argv: list[str] | None = None) -> None:
    """Run the approved analysis on an explicit study directory."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=Path("configs/analysis.yaml"))
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Directory containing manifest.json, runs/ and summaries/")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory outside the input")
    args = parser.parse_args(argv)
    try:
        config = load_analysis_config(args.config)
        run_analysis(args.input_dir, args.output_dir, config)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Analysis failed: {exc}\n")
    print(f"Analysis written to {args.output_dir}")


if __name__ == "__main__":
    main()
