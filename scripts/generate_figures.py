"""Render eight primary figures and six tables from validated analysis CSVs."""

import argparse
from pathlib import Path

from al_discovery.visualization.publication import generate_publication


def main(argv: list[str] | None = None) -> None:
    """Generate a fresh publication directory without modifying analysis files."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Directory containing manifest.json and 13 analysis CSVs")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory outside the analysis input")
    args = parser.parse_args(argv)
    try:
        generate_publication(args.input_dir, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Publication failed: {exc}\n")
    print(f"Publication written to {args.output_dir}")


if __name__ == "__main__":
    main()
