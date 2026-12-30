"""Aggregate basal polar-core disruption by cluster and relate it to tail placement."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ai_arr.clustering import polar_core
from ai_arr.clustering.decoupling import run_pooled
from ai_arr.clustering.run_results import FINAL_BASAL_RUN_ID
from ai_arr.config import target_basal_arr2_hmr

TARGET = target_basal_arr2_hmr
OUTPUT = Path(__file__).resolve().parents[3] / "docs" / TARGET / "data"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", nargs="?", type=Path, help="basal run with assignments and all-pairs RMSDs")
    parser.add_argument("--output-dir", type=Path, help="write full-precision cluster and Figure S8 numerical tables")
    parser.add_argument("--topology", type=Path, help="protein-only PDB if distances need to be calculated")
    parser.add_argument("--trajectory-dir", type=Path, help="sorted wrapped DCD directory for calculating distances")
    args = parser.parse_args(argv)

    folder = (args.run_folder or polar_core.reference_basal_run()).resolve()
    prefix = folder.name
    clustered = polar_core.clustered_frames(folder / f"{prefix}_umap_cluster_assignments.csv")
    stored = folder / f"{prefix}_{polar_core.FRAME_DISTANCES_SUFFIX}"
    if stored.exists():
        distances = polar_core.read_frame_distances(stored, TARGET)
        print(f"distances from {stored}")
    else:
        distances = polar_core.frame_distances(clustered, TARGET, topology=args.topology,
                                               trajectory_dir=args.trajectory_dir)
    frames = polar_core.validate_frame_distances(distances, clustered, TARGET)
    segments = polar_core.MANUSCRIPT_SEGMENTS if args.output_dir else ("middle",)
    pooled = {name: table.set_index("cluster", verify_integrity=True)
              for name, table in run_pooled(folder, segments, all_clusters=True).items()}
    table = polar_core.cluster_table(frames, TARGET, pooled["middle"])
    output = (args.output_dir or OUTPUT) / "polar_core_clusters.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.output_dir:
        core = table.set_index("cluster")[["disrupted_fraction"]]
        if any(set(part.index) != set(core.index) for part in pooled.values()):
            raise ValueError("clusters differ between the RMSD and polar-core tables")
        rmsd = pd.DataFrame({name: part.mean_body_align_A for name, part in pooled.items()})
        excluded = polar_core.EXCLUDED if prefix == f"protein_tae_{FINAL_BASAL_RUN_ID}" else ()
        compared, _ = polar_core.grouped_rmsds(core, rmsd, excluded=excluded)
        correlations = pd.DataFrame(((name, *polar_core.spearman(compared, name)) for name in segments),
                                    columns=["segment", "spearman_rho", "p_value"])
        table.to_csv(output, index=False)
        compared.to_csv(output.parent / "polar_core_rmsd_groups.csv")
        correlations.to_csv(output.parent / "polar_core_rmsd_correlations.csv", index=False)
    else:
        polar_core.format_cluster_table(table).to_csv(output, index=False)
    print(f"wrote {output}")
    print(polar_core.summary(frames, table, TARGET))


if __name__ == "__main__":
    main()
