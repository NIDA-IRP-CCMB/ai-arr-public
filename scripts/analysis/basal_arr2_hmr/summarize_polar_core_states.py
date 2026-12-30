"""Count assigned basal frames with neither, one, or both R393 polar-core bridges."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ai_arr.clustering import polar_core
from ai_arr.clustering.run_results import FINAL_BASAL_RUN_ID
from ai_arr.config import target_basal_arr2_hmr

TARGET = target_basal_arr2_hmr
OUTPUT = Path(__file__).resolve().parents[3] / "docs" / TARGET / "data"


def validate_reference(counts: pd.DataFrame, reference: Path) -> None:
    """Check exact frame counts and the fractions in the reference's saved precision."""
    previous = pd.read_csv(reference).set_index("cluster")
    aligned = counts.set_index("cluster").reindex(previous.index)
    if len(counts) != len(previous) or not np.array_equal(aligned.frames, previous.frames):
        raise ValueError("current frame counts do not match the saved polar-core cluster table")
    for state, old_column in (("neither", "disrupted_fraction"), ("both", "intact_fraction")):
        actual = aligned[f"{state}_frames"] / aligned.frames
        if not np.allclose(actual, previous[old_column], rtol=0, atol=0.000501):
            raise ValueError(f"{state} fractions do not match the saved table's three-decimal precision")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", nargs="?", type=Path, help="basal run with assignments and polar-core distances")
    parser.add_argument("--output-dir", type=Path, help="directory for the per-cluster counts and prevalence tables")
    parser.add_argument("--reference-cluster-table", type=Path,
                        help="compare counts and fractions against a saved polar_core_clusters.csv")
    args = parser.parse_args(argv)

    folder = (args.run_folder or polar_core.reference_basal_run()).resolve()
    prefix = folder.name
    assignments = folder / f"{prefix}_umap_cluster_assignments.csv"
    clustered = polar_core.clustered_frames(assignments)
    distances = polar_core.read_frame_distances(folder / f"{prefix}_{polar_core.FRAME_DISTANCES_SUFFIX}", TARGET)
    frames = polar_core.validate_frame_distances(distances, clustered, TARGET)
    counts = polar_core.bridge_state_counts(frames, TARGET)
    output_dir = args.output_dir or OUTPUT
    reference = args.reference_cluster_table
    if reference is None and args.run_folder is None and args.output_dir is None:
        reference = OUTPUT / "polar_core_clusters.csv"
    if reference is not None:
        validate_reference(counts, reference)
    subsets = {"all_clusters": counts}
    if prefix == f"protein_tae_{FINAL_BASAL_RUN_ID}":
        # Preserve the published CSV scope key. The figure was subsequently numbered S8.
        subsets["figure_s6"] = counts[~counts.cluster.isin(polar_core.EXCLUDED)]
    rows = []
    for scope, subset in subsets.items():
        result = polar_core.bridge_state_prevalence(subset)
        result.insert(0, "scope", scope)
        rows.append(result)
    prevalence = pd.concat(rows, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output_dir / "polar_core_state_counts.csv", index=False)
    prevalence.to_csv(output_dir / "polar_core_state_prevalence.csv", index=False)
    n_input = len(pd.read_csv(assignments, usecols=polar_core.KEYS))
    print(f"{len(frames)} assigned frames of {n_input} input frames; "
          f"{n_input - len(frames)} noise frames not measured here")
    print(prevalence.to_string(index=False, float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    main()
