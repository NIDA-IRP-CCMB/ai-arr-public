"""Measure agreement between HDBSCAN and K-means on the same frame embedding.

By default, report both reference runs. Pass an assignment CSV to report one
run. Clustered-frame ARI excludes HDBSCAN noise. Best-match Jaccard uses the
full membership of each K-means cluster, including HDBSCAN noise in the union.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from ai_arr.clustering.decoupling import analyzed_count
from ai_arr.clustering.run_results import FINAL_ACTIVE_RUN_ID, FINAL_BASAL_RUN_ID, best_match_jaccard
from ai_arr.clustering.statistics import ANALYZED_CLUSTER_ROUNDING, REPRODUCED_JACCARD, analyzed_cluster_count
from ai_arr.model_paths import resolve_run_directory


def agreement(assignments: Path) -> dict:
    """Measure the two partitions and the best matches to analyzed HDBSCAN ranks."""
    columns = ["traj", "frame", "HDBSCAN", "HDBSCAN_rank", "KMeans"]
    frames = pd.read_csv(assignments, usecols=columns, dtype={name: int for name in columns})
    if frames.duplicated(["traj", "frame"]).any():
        raise ValueError(f"Duplicate frame identities in {assignments}")
    hdbscan, ranks, kmeans = (frames[name].to_numpy() for name in columns[2:])
    if (kmeans < 0).any():
        raise ValueError("K-means must assign every frame")
    clustered = hdbscan >= 0
    if not clustered.any():
        raise ValueError("HDBSCAN has no clustered frames")
    ranked_sizes = frames.loc[clustered, "HDBSCAN_rank"].value_counts().sort_index()
    if ranked_sizes.index.tolist() != list(range(len(ranked_sizes))):
        raise ValueError("HDBSCAN cluster ranks must be contiguous from zero")

    if (assignments.parent / "cluster_stats").is_dir():
        count = analyzed_count(assignments.parent)
        if count > len(ranked_sizes):
            raise ValueError(f"{assignments}: analyzed cluster count exceeds the number of ranks")
    else:
        stats = [{"ratio": size / clustered.sum()} for size in ranked_sizes]
        count = analyzed_cluster_count(stats, round_up_to=ANALYZED_CLUSTER_ROUNDING)

    jaccard = np.array([best_match_jaccard(ranks == rank, kmeans) for rank in range(count)])
    return {
        "HDBSCAN clusters": len(ranked_sizes),
        "K-means clusters": len(np.unique(kmeans)),
        "HDBSCAN noise fraction": (~clustered).mean(),
        "Adjusted Rand index, clustered frames": adjusted_rand_score(hdbscan[clustered], kmeans[clustered]),
        "Adjusted Rand index, all frames": adjusted_rand_score(hdbscan, kmeans),
        "Analyzed clusters": count,
        "Median best-match Jaccard index": np.median(jaccard),
        f"Analyzed clusters with Jaccard index at least {REPRODUCED_JACCARD}": (jaccard >= REPRODUCED_JACCARD).sum(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("assignments", type=Path, nargs="?", help="Frame clustering assignment CSV")
    args = parser.parse_args()
    if args.assignments is not None:
        for label, value in agreement(args.assignments).items():
            print(f"{label}: {value}")
        return

    for state, run_id in (("basal", FINAL_BASAL_RUN_ID), ("active", FINAL_ACTIVE_RUN_ID)):
        prefix = f"protein_tae_{run_id}"
        folder = resolve_run_directory(prefix, existing_only=True)
        if folder is None:
            parser.error(f"Reference run {prefix} not found. Pass an assignment CSV explicitly.")
        print(state)
        for label, value in agreement(folder / f"{prefix}_umap_cluster_assignments.csv").items():
            print(f"{label}: {value}")


if __name__ == "__main__":
    main()
