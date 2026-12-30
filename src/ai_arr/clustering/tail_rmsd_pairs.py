"""Pairwise tail RMSDs of a set of cluster frames, under the two alignment schemes of Figure 4.

``pairwise_rmsd``: the tail (or segment) of each pair of frames superposed on
itself (tail-tail). ``pairwise_tail_rmsd_body_aligned``: the pair superposed on
the structured main body, then the tail RMSD (main-body-tail). Both use the
Kabsch superposition of the deposited figures (``ai_arr.conf_analysis.superposition``).

``compute_all_pair_rmsds`` evaluates, for every cluster of a run's DCD export, the
RMSDs over all pairs of its frames, within and across replicas, which the figures use since
October 11, 2026 (``scripts/residue_token/compute_cluster_tail_rmsd_all_pairs.py``); the earlier
pairs within each replica (``compute_cluster_tail_rmsd.py``) remain for the comparison check
(``_ms_ctail/_revised/fig4-S8-S9_rmsd/make_fig_s9_check_within_replica_pairs.py``).
"""

from __future__ import annotations

import logging
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Tuple

import numpy as np
import pandas as pd

from ai_arr.conf_analysis.superposition import kabsch
from ai_arr.utils.cpus import available_cpus

BODY_SELECTION = "protein and chain B and resid 7 to 356 and name CA"


def body_selection(target: str) -> str:
    """C-alpha selection of the structured main body of a simulation target
    (``ai_arr.config.main_body_residues``; ``BODY_SELECTION`` for beta-arrestin 1)."""
    from ai_arr.config import main_body_residues

    first, last = main_body_residues[target]
    return f"protein and chain B and resid {first} to {last} and name CA"


def pairwise_rmsd(coords: np.ndarray) -> Tuple[float, float, int]:
    """
    Compute mean/std of pairwise RMSD over all unique frame pairs using Kabsch alignment.

    Args:
        coords: (F, N, 3) array, F frames, N atoms (CA of residues 357-418)

    Returns:
        mean_rmsd, std_rmsd, num_pairs
    """
    F = coords.shape[0]
    if F < 2:
        return math.nan, math.nan, 0
    values = []
    for i in range(F - 1):
        Pi = coords[i]
        for j in range(i + 1, F):
            _, _, r = kabsch(Pi, coords[j])
            values.append(r)
    arr = np.array(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0, arr.size


def pairwise_tail_rmsd_body_aligned(body_coords: np.ndarray, tail_coords: np.ndarray) -> Tuple[float, float, int]:
    """
    Compute mean/std of pairwise RMSD on tail, after aligning frames by the main body.

    Args:
        body_coords: (F, Nb, 3) CA coordinates for body (e.g., residues 7-356)
        tail_coords: (F, Nt, 3) CA coordinates for tail (e.g., residues 357-418)

    Returns:
        mean_rmsd, std_rmsd, num_pairs
    """
    F = body_coords.shape[0]
    if F < 2:
        return math.nan, math.nan, 0
    values = []
    for i in range(F - 1):
        Bi = body_coords[i]
        Ti = tail_coords[i]
        for j in range(i + 1, F):
            Bj = body_coords[j]
            Tj = tail_coords[j]
            R, t, _ = kabsch(Bi, Bj)
            Ti_aligned = Ti @ R + t  # apply body alignment to the tail of frame i
            diff = Ti_aligned - Tj
            r = float(np.sqrt((diff * diff).sum() / diff.shape[0]))

            # DEBUG: compare to direct Kabsch on the tail
            # If Kabsch is not implemented properly, r could be larger than r_tail_direct
            R_tail, t_tail, r_tail_direct = kabsch(Ti, Tj)
            if r < r_tail_direct - 1e-8:
                logging.info(
                    f"Weird pair (body-align better than tail-Kabsch):{i}, {j}, direct={r_tail_direct}, body={r}")

            values.append(r)
    arr = np.array(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0, arr.size


def cluster_frames(paths, pdb_path, ranges, body_atoms=BODY_SELECTION):
    """Main-body (selection ``body_atoms``) and segment C-alpha coordinates of all frames of the given DCDs,
    concatenated."""
    from vmd import atomsel, molecule

    body, segments = [], {key: [] for key in ranges}
    for path in paths:
        molid = molecule.load("pdb", pdb_path)
        molecule.read(molid, "dcd", str(path), first=0, stride=1, waitfor=-1)
        try:
            frames = molecule.numframes(molid) - 1  # frame 0 is the PDB
            selections = {"body": atomsel(body_atoms, molid=molid, frame=0)}
            selections.update({key: atomsel(f"protein and chain B and resid {cres} and name CA", molid=molid, frame=0)
                               for key, cres in ranges.items()})
            if any(len(sel) == 0 for sel in selections.values()):
                raise ValueError(f"{path}: an empty C-alpha selection")
            for frame in range(1, frames + 1):
                for name, sel in selections.items():
                    sel.frame = frame
                    xyz = np.column_stack([sel.get("x"), sel.get("y"), sel.get("z")]).astype(np.float64)
                    (body if name == "body" else segments[name]).append(xyz)
        finally:
            molecule.delete(molid)
    return np.array(body), {key: np.array(value) for key, value in segments.items()}


def _all_pairs_task(task) -> list[dict]:
    cluster, paths, pdb_path, ranges, selection = task
    body, segments = cluster_frames(paths, pdb_path, ranges, selection)
    rows = []
    for key, coords in segments.items():
        tail_mean, tail_std, pairs = pairwise_rmsd(coords)
        body_mean, body_std, _ = pairwise_tail_rmsd_body_aligned(body, coords)
        se = (lambda std: std / math.sqrt(pairs) if pairs else math.nan)
        rows.append({"cluster": cluster, "segment": key, "frames": len(coords), "replicas": len(paths),
                     "all_pairs": pairs, "all_tail_align_A": tail_mean, "all_tail_se_A": se(tail_std),
                     "all_tail_sd_A": tail_std, "all_body_align_A": body_mean, "all_body_se_A": se(body_std),
                     "all_body_sd_A": body_std})
    return rows


def compute_all_pair_rmsds(dcd_dir, ranges: dict, pdb_path: str, *, workers: int | None = None,
                           body: str = BODY_SELECTION) -> pd.DataFrame:
    """RMSDs over all pairs of frames (within and across replicas) of every exported cluster, one row
    per cluster and segment, with one process per CPU core (largest clusters first); ``body`` is the
    main-body superposition selection (``body_selection`` of the target)."""
    from ai_arr.clustering.dcd_layout import discover_cluster_dcds

    by_cluster = {}
    for path, rep, method, cluster, name in discover_cluster_dcds(dcd_dir):
        by_cluster.setdefault(cluster, []).append(path)
    if not by_cluster:
        raise FileNotFoundError(f"No exported HDBSCAN cluster trajectories in {dcd_dir}")
    sizes = {c: sum(os.path.getsize(p) for p in paths) for c, paths in by_cluster.items()}
    tasks = [(c, sorted(by_cluster[c]), pdb_path, dict(ranges), body) for c in sorted(by_cluster, key=lambda c: -sizes[c])]
    workers = workers or available_cpus()
    logging.info("All-pairs RMSDs of %s clusters with %s processes", len(tasks), workers)
    # VMD in forked workers crashes on Linux (Biowulf); spawn, as on macOS.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = [row for result in pool.map(_all_pairs_task, tasks) for row in result]
    return pd.DataFrame(rows).sort_values(["segment", "cluster"]).reset_index(drop=True)
