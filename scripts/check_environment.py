"""Command-line entry point for offline inspection and production preflight."""

import argparse
import sys
from pathlib import Path

# Prefer the reviewed tree even on a Colab snapshot without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from al_discovery.preflight import run_preflight  # noqa: E402
from al_discovery.preflight_environment import PROFILE  # noqa: E402
from al_discovery.preflight_io import write_report  # noqa: E402


def main() -> int:
    """Print non-passing checks and optionally retain a new evidence file."""
    parser = argparse.ArgumentParser(
        description="Offline checks only. Never downloads, fits or runs a study."
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    for name, description in (
        ("inspect", "Read-only local comparison. Cannot authorize production."),
        ("preflight", "Check production inputs and probe disposable storage."),
    ):
        mode = modes.add_parser(name, help=description, description=description)
        production = name == "preflight"
        mode.add_argument("--profile", type=Path, default=PROFILE,
                          help="Reviewed configs/production_environment.yaml")
        mode.add_argument("--report", type=Path,
                          help="New JSON file outside study/cache")
        mode.add_argument("--expected-commit", required=production,
                          help="Full reviewed experiment commit SHA")
        mode.add_argument("--snapshot-evidence", type=Path,
                          help="Required without Git. See docs/production_readiness.md")
        if production:
            mode.add_argument("--cache-root", type=Path, required=True,
                              help="Verified feature cache")
            mode.add_argument("--output-root", type=Path, required=True,
                              help="Existing dedicated study output directory")
    args = vars(parser.parse_args())
    destination = args.pop("report")
    report = run_preflight(**args)
    for item in report["checks"]:
        if item["status"] != "PASS":
            print(item["status"], item["id"], item["diagnostic"])
    config = next(c for c in report["checks"] if c["id"] == "configurations")
    if config["status"] == "PASS":
        for key in ("pilot", "primary"):
            counts = config["observed"][key]
            print(f"{key} schedule: {counts['runs']} runs, "
                  f"{counts['evaluations']} evaluations")
    if destination:
        try:
            write_report(report, destination, args.get("cache_root"),
                         args.get("output_root"))
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Report failed ({type(exc).__name__}). Use a new writable "
                  "path outside study and cache directories.", file=sys.stderr)
            return 1
        print("JSON report saved.")
    if report["mode"] == "inspect":
        print("Local inspection only. Production readiness not granted.")
        return int(bool(report["failures"]))
    print("Production preflight", "PASS" if report["ready"] else "BLOCKED")
    return int(not report["ready"])


if __name__ == "__main__":
    raise SystemExit(main())
