"""
Entry point for the G39 P12 Faculty Timetable Scheduling System.

Usage:
    python -m src.main
    python -m src.main --generate-data
    python -m src.main --experiments
    python -m src.main --experiments --runs 10 --evals 2000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.dataset_generator import generate_all_presets
from src.experiments import run_benchmark_suite


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for GUI, data generation, or benchmarks."""

    parser = argparse.ArgumentParser(
        description=(
            "G39 P12 Automated Faculty Timetable Scheduling System "
            "(GA vs MA)"
        )
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--generate-data",
        action="store_true",
        help="Generate preset JSON datasets into data/ and exit.",
    )

    mode.add_argument(
        "--experiments",
        action="store_true",
        help=(
            "Run the multi-scale GA vs MA benchmark suite "
            "and save CSV/SVG outputs."
        ),
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help=(
            "Number of independent paired runs per instance "
            "(minimum: 10, default: 10)."
        ),
    )

    parser.add_argument(
        "--evals",
        type=int,
        default=2000,
        help="Evaluation budget E_max per run (default: 2000).",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Main application dispatcher."""

    try:
        args = parse_args(argv)

        if args.generate_data:
            print("Generating preset datasets...")

            saved = generate_all_presets(
                PROJECT_ROOT / "data"
            )

            for key, path in saved.items():
                print(f"Generated {key}: {path}")

            print("Dataset generation completed.")
            return 0

        if args.experiments:
            # Benchmark-specific validation.
            if args.runs < 10:
                raise ValueError(
                    "--runs must be at least 10 to satisfy benchmark requirements."
                )

            if args.evals < 30:
                raise ValueError(
                    "--evals must be at least 30 for the benchmark configuration."
                )

            print("Starting GA vs MA benchmark suite...")

            run_benchmark_suite(
                output_dir=PROJECT_ROOT / "results",
                num_runs=args.runs,
                max_evaluations=args.evals,
            )

            print("Benchmark suite completed successfully.")
            return 0

        # Default mode: launch GUI.
        from src.gui import launch_gui

        launch_gui(PROJECT_ROOT)

        return 0

    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        return 130

    except (ValueError, RuntimeError, OSError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())