"""Compute the three active-state crevice C-alpha distances for assigned frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ai_arr.conf_analysis.crevice_engagement import FRAME_DISTANCE_FORMAT, frame_distances


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--topology", type=Path, required=True, help="protein-only active-state PDB")
    parser.add_argument("--trajectory-dir", type=Path, required=True, help="directory of sorted wrapped DCDs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frames = pd.read_csv(args.assignments, usecols=["traj", "frame"])
    frame_distances(frames, args.topology, args.trajectory_dir).to_csv(
        args.output, index=False, float_format=FRAME_DISTANCE_FORMAT
    )


if __name__ == "__main__":
    main()
