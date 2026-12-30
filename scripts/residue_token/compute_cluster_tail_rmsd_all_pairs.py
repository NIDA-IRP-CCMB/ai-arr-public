"""Intra-cluster tail RMSDs over all pairs of each cluster's frames, for every exported HDBSCAN cluster.

Calculates segment RMSD after superposing the segment on itself or after
superposing the main body. Inputs are the cluster DCDs, cluster statistics,
and ``<prefix>_cres_ranges.json``. Writes a CSV per segment under ``rmsd/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ai_arr.clustering.statistics import read_hdbscan_cluster_statistics
from ai_arr.clustering.tail_rmsd_pairs import body_selection, compute_all_pair_rmsds
from ai_arr.config import dynamic_config

JOB = "compute_cluster_tail_rmsd"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# A run outside a state-specific collection folder needs --target.
TARGETS = {"basal_arr2_hmr": "basal_arr2_hmr", "v2rpp_arr2_hmr": "v2rpp_arr2dp_hmr", "basal_arr3_hmr": "basal_arr3_hmr"}


def output_path(run_folder: Path, segment: str) -> Path:
    return run_folder / "rmsd" / f"{run_folder.name}_{JOB}_{segment}_hdbscan_all_pairs.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_folder", type=Path, help="run folder with dcd/, rmsd/, and <prefix>_cres_ranges.json")
    parser.add_argument("--workers", type=int, default=None, help="processes (default: one per CPU core)")
    parser.add_argument("--target", choices=sorted(set(TARGETS.values())), default=None,
                        help="simulation target (default: from the collection folder of the run)")
    args = parser.parse_args()
    folder = args.run_folder.resolve()
    target = args.target or TARGETS.get(folder.parent.name)
    if target is None:
        raise ValueError(f"unknown collection {folder.parent.name!r} (expected one of {sorted(TARGETS)}); "
                         "pass --target")
    dynamic_config.real_target = target
    ranges = json.loads((folder / f"{folder.name}_cres_ranges.json").read_text())
    expected = read_hdbscan_cluster_statistics(folder)["size"].to_dict()
    table = compute_all_pair_rmsds(
        folder / "dcd", ranges, str(PROJECT_ROOT / dynamic_config.pdb_path),
        workers=args.workers, body=body_selection(target),
    )
    observed = table.groupby("cluster").frames.first().to_dict()
    if observed != expected:
        mismatches = [rank for rank in expected.keys() | observed.keys() if observed.get(rank) != expected.get(rank)]
        rank = min(mismatches)
        raise ValueError(f"cluster {rank}: DCD frame count {observed.get(rank)} differs from "
                         f"cluster statistics count {expected.get(rank)} ({len(mismatches)} mismatches)")
    (folder / "rmsd").mkdir(exist_ok=True)
    for segment, part in table.groupby("segment"):
        out = pd.DataFrame({
            "method": "HDBSCAN", "cluster": part.cluster, "frames": part.frames, "n_replicas": part.replicas,
            "pairs": part.all_pairs, "mean_tail_align_A": part.all_tail_align_A,
            "sd_tail_align_A": part.all_tail_sd_A, "mean_body_align_A": part.all_body_align_A,
            "sd_body_align_A": part.all_body_sd_A,
        }).sort_values("cluster")
        path = output_path(folder, segment)
        out.to_csv(path, index=False)
        print(f"Wrote {path} ({len(out)} clusters)")


if __name__ == "__main__":
    main()
