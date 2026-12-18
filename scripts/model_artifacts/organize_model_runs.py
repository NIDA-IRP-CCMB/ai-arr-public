#!/usr/bin/env python
"""Inspect or migrate loose residue-model artifacts below a directory tree."""

import argparse
from pathlib import Path

from ai_arr.core.model_artifacts import (
    ModelArtifactError,
    find_loose_model_runs,
    organize_model_run,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Move checkpoint pairs and archive training diagnostics for model runs."
    )
    parser.add_argument("--root", default="analysis", help="Root directory to scan recursively.")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Perform validated migrations; without this flag the command is a dry run.",
    )
    args = parser.parse_args()

    candidates = find_loose_model_runs(args.root)
    if not candidates:
        print(f"No loose residue-model runs found below {Path(args.root)}")
        return

    valid = []
    for run_dir, model_prefix in candidates:
        try:
            inventory = organize_model_run(run_dir, model_prefix, dry_run=True)
        except (ModelArtifactError, OSError) as exc:
            print(f"SKIP {run_dir}: {exc}")
            continue
        print(f"READY {run_dir}: {len(inventory.member_indices)} members")
        valid.append((run_dir, model_prefix))

    if not args.apply:
        print(f"Dry run complete: {len(valid)} of {len(candidates)} runs are ready")
        return

    for run_dir, model_prefix in valid:
        inventory = organize_model_run(run_dir, model_prefix)
        print(f"MIGRATED {run_dir}: {len(inventory.member_indices)} members")
    print(f"Migration complete: {len(valid)} runs migrated")


if __name__ == "__main__":
    main()
