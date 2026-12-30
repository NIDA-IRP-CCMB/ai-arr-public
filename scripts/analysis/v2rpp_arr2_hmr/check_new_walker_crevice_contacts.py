"""Measure middle-segment crevice-contact persistence along replica-exchange walkers."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ai_arr.conf_analysis.walker import add_history_peaks, check_walker, summarize, walker_windows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, required=True, help="cluster assignments with walker identifiers")
    parser.add_argument("--selection", type=Path, required=True, help="middle_crevice_clusters.csv from crevice_contacts.py")
    parser.add_argument("--topology", type=Path, required=True, help="protein-only active-state PDB")
    parser.add_argument("--history-dir", type=Path, required=True, help="directory of unsorted histories")
    parser.add_argument("--trajectory-dir", type=Path, required=True, help="directory of unsorted wrapped DCDs")
    parser.add_argument("--reference-distances", type=Path, help="optional previously measured stride-10 distances")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    assignments = pd.read_csv(args.assignments, usecols=["traj", "frame", "unsorted_traj", "HDBSCAN_rank"])
    windows = walker_windows(assignments, pd.read_csv(args.selection))
    saved = pd.read_csv(args.reference_distances) if args.reference_distances else None
    contacts, distances = [], []
    with TemporaryDirectory(prefix="aiarr-walker-contacts-") as temporary:
        for walker, group in windows.groupby("walker"):
            reference = None if saved is None else saved[saved.walker == walker]
            matches, measurements, _ = check_walker(
                walker, group, reference, assignments, Path(temporary),
                args.topology, args.history_dir, args.trajectory_dir,
            )
            contacts.extend(matches)
            distances.extend(measurements)
    frame_table = pd.DataFrame(contacts)
    summary = add_history_peaks(summarize(frame_table, windows), args.history_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame_table.to_csv(args.output_dir / "walker_crevice_contact_frames.csv", index=False)
    pd.DataFrame(distances).to_csv(args.output_dir / "walker_crevice_distances.csv", index=False)
    summary.to_csv(args.output_dir / "walker_crevice_contact_summary.csv", index=False)


if __name__ == "__main__":
    main()
