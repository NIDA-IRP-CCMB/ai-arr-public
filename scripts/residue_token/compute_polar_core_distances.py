"""Per-frame polar-core distances of every clustered frame of a basal run.

Run from the repository root, where the trajectories are (on Biowulf, the compute node; about a
minute for ten replicas):
``python scripts/residue_token/compute_polar_core_distances.py <run folder> [--target TARGET]``.

For every frame of HDBSCAN rank 0 or more in ``<prefix>_umap_cluster_assignments.csv``, the
shortest distance from the R393 guanidinium nitrogens to the carboxylate oxygens of each
polar-core aspartate, read from the target's sorted trajectories
(``ai_arr.clustering.polar_core``; residues from ``ai_arr.config.polar_core_residues``). Writes
``<prefix>_polar_core_frame_distances.csv`` into the run folder, with the columns ``traj``,
``frame``, and ``d<aspartate>`` in the target's numbering (``d26`` and ``d297`` for
``basal_arr2_hmr``, ``d27`` and ``d298`` for ``basal_arr3_hmr``) at full precision, one row per
clustered frame, sorted by replica and frame. A trajectory shorter than the frames the
assignments name, or a clustered frame without distances, is an error, and no file is written.
``scripts/analysis/<collection>/polar_core_clusters.py`` aggregates the file per cluster.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from ai_arr.clustering.polar_core import FRAME_DISTANCES_SUFFIX, clustered_frames, frame_distances
from ai_arr.config import polar_core_residues


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_folder", type=Path, help="run folder with <prefix>_umap_cluster_assignments.csv")
    parser.add_argument("--target", choices=sorted(polar_core_residues), default=None,
                        help="simulation target (default: the name of the run's collection folder; required "
                             "for a run folder outside a collection folder, as on Biowulf)")
    parser.add_argument("--topology", type=Path, help="protein-only PDB (default: the target's checkout PDB)")
    parser.add_argument("--trajectory-dir", type=Path,
                        help="sorted wrapped DCD directory (default: the target's configured trajectory directory)")
    parser.add_argument("--workers", type=int, default=None,
                        help="processes, one per replica at most (default: the CPUs available)")
    args = parser.parse_args()
    folder = args.run_folder.resolve()
    target = args.target or folder.parent.name
    if target not in polar_core_residues:
        raise ValueError(f"{folder}: collection folder {folder.parent.name!r} is not a target with polar-core "
                         f"residues ({sorted(polar_core_residues)}); pass --target")
    clustered = clustered_frames(folder / f"{folder.name}_umap_cluster_assignments.csv")
    distances = frame_distances(clustered, target, topology=args.topology,
                                trajectory_dir=args.trajectory_dir, workers=args.workers)
    output = folder / f"{folder.name}_{FRAME_DISTANCES_SUFFIX}"
    partial = output.with_name(output.name + ".partial")
    distances.to_csv(partial, index=False)
    os.replace(partial, output)
    counts = distances.groupby("traj").size()
    print(f"{target}: {len(distances)} clustered frames of {len(counts)} replicas "
          f"({counts.min()}-{counts.max()} per replica); wrote {output}")


if __name__ == "__main__":
    main()
