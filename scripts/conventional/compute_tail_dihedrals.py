"""Backbone dihedrals of the tail in the frames of the TAE analysis of a state.

Run from the repository root (about a minute per state with 10 workers):
``python scripts/conventional/compute_tail_dihedrals.py --state active [--workers 10]`` and
``--state basal``.

For each of replicas 37-46 (``ai_arr.conf_analysis.conventional.TAE_REPLICAS``), reads the
temperature-sorted trajectory of ``sorted_wrapped/`` (``conventional.STATES``: 7,586 frames from
frame 1000 on in the active state, 4,021 frames from frame 400 on in the basal state, the frames the
TAE analysis clustered) and writes the phi and psi of tail residues 357-417 by VMD
(``ai_arr.conf_analysis.backbone_conformation.tail_phi_psi``; residue 418 has no psi) to
``conventional.tail_dihedrals_file(state, replica)``. Figure 1B and the backbone-region figures read
them. The command also writes residue-wise conformation shares as a CSV.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from ai_arr.conf_analysis.backbone_conformation import conformation_classes, tail_phi_psi
from ai_arr.conf_analysis.conventional import (
    DIHEDRALS_DIR, DIHEDRAL_RESIDUES, STATES, TAE_REPLICAS, load_tail_dihedrals, tail_dihedrals_file,
)
from ai_arr.utils.cpus import available_cpus

def run(replica: int, state: str, out_dir: Path = DIHEDRALS_DIR) -> str:
    frames = STATES[state]
    phi, psi = tail_phi_psi(frames.structure, frames.trajectory(replica), DIHEDRAL_RESIDUES,
                            first_frame=frames.first_frame, expected_frames=frames.frames)
    out = tail_dihedrals_file(state, replica, out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial_path = out.with_name(f".{out.stem}.part.npz")
    np.savez_compressed(partial_path, residues=np.array(DIHEDRAL_RESIDUES), phi=phi, psi=psi)
    os.replace(partial_path, out)
    return f"wrote {out}: {phi.shape[0]} frames x {phi.shape[1]} residues"


def write_shares(state: str, out_dir: Path) -> Path:
    residues, phi, psi = load_tail_dihedrals(state, out_dir)
    classes = conformation_classes(phi, psi)
    shares = [(classes == code).mean(axis=0) for code in ("E", "P", "H", "-")]
    path = out_dir / f"{STATES[state].condition}_tail_conformation_shares.csv"
    temporary = path.with_name(f".{path.name}.part")
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("residue", "frames", "strand", "ppii", "helix", "other"))
        writer.writerows((residue, len(classes), *values) for residue, values in zip(residues, zip(*shares)))
    os.replace(temporary, path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--state", choices=sorted(STATES), required=True)
    parser.add_argument("--out-dir", type=Path, default=DIHEDRALS_DIR)
    parser.add_argument("--workers", type=int, default=min(len(TAE_REPLICAS), available_cpus()))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    process = partial(run, state=args.state, out_dir=args.out_dir)
    if args.workers == 1:
        for replica in TAE_REPLICAS:
            print(process(replica), flush=True)
    else:
        # VMD in forked workers crashes on Linux; spawn, as on macOS.
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for line in pool.map(process, TAE_REPLICAS):
                print(line, flush=True)
    print(f"wrote {write_shares(args.state, args.out_dir)}")


if __name__ == "__main__":
    main()
