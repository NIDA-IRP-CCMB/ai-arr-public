"""Calculate active-state crevice contacts and middle-segment cluster selection."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ai_arr.clustering.decoupling import analyzed_count
from ai_arr.clustering.run_results import assignment_labels_and_ranks
from ai_arr.conf_analysis.crevice_engagement import (
    TAIL_RESIDUES,
    clusters_by_size,
    middle_crevice_data,
    proximal_side_population,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path, help="run with assignments, cluster statistics, DCDs and all-pairs RMSDs")
    parser.add_argument("--distances", type=Path, required=True, help="output of compute_crevice_engagement.py")
    parser.add_argument("--topology", type=Path, required=True, help="protein-only active-state PDB")
    parser.add_argument("--largest", type=int, help="number of largest clusters to analyze (default: coverage rule)")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    folder = args.run_folder.resolve()
    _, ranks = assignment_labels_and_ranks(folder / f"{folder.name}_umap_cluster_assignments.csv")
    clusters = clusters_by_size(ranks)
    largest = analyzed_count(folder) if args.largest is None else args.largest
    if not 1 <= largest <= len(clusters):
        raise ValueError(f"largest must be between 1 and {len(clusters)}")
    distances = pd.read_csv(args.distances)
    selected, shares = middle_crevice_data(folder, distances, clusters[:largest], args.topology, workers=args.workers)
    first, last = TAIL_RESIDUES
    frequencies = pd.DataFrame.from_dict(shares, orient="index", columns=range(first, last + 1))
    population = proximal_side_population(selected, ranks)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.output_dir / "middle_crevice_clusters.csv", index=False)
    frequencies.to_csv(args.output_dir / "crevice_two_loop_contact_frequencies.csv", index_label="cluster")
    population.to_csv(args.output_dir / "crevice_proximal_side_population.csv", index=False)


if __name__ == "__main__":
    main()
