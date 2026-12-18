#!/usr/bin/env python
"""Print a model-run directory without creating it or loading model artifacts."""

import argparse

from ai_arr.model_paths import resolve_run_directory


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-prefix", required=True, help="Run name without a directory or file suffix.")
    parser.add_argument("--target", help="Simulation target, required when selecting a new import directory.")
    parser.add_argument(
        "--existing-only", action="store_true",
        help="Print an existing run directory, or nothing when the run is missing.",
    )
    args = parser.parse_args(argv)
    try:
        directory = resolve_run_directory(
            args.model_prefix, args.target, existing_only=args.existing_only,
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if directory is not None:
        print(directory)


if __name__ == "__main__":
    main()
