"""Tail-body contact shares of Figure S4 and their local maxima.

Port of ``calc_ca_dist_range_to_range`` and ``ratio_with_minima_centers`` of
``conf_analysis/ctail/remd_ctail_cluster_network_analysis.py`` (modeling_B2V2R), the earlier Figure S1:
for every pair of a tail residue (357-418) and a main-body residue (1-356) of chain B, the share of
frames in which their C-alpha atoms are closer than ``CUTOFF_A`` (14.5 A; distances rounded to three
decimals first, as deposited). The deposited matrix carries an empty first row (residue 356) and an
empty first column (residue 0), so that a tail residue's row index is its number minus 356 and a body
residue's column index its number; the local maxima were found on that padded matrix, where the empty
row and column bound the maximum filter at the edges. ``padded`` and ``local_maxima`` keep that layout
so that the maxima are the deposited ones.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ai_arr.conf_analysis.conventional import FIGURE_REPLICA, STATES, TAIL

CUTOFF_A = 14.5
BODY = range(1, 357)
MAXIMA_THRESHOLD = 0.09  # Figure S4
MAXIMA_FOOTPRINT = (5, 5)


def contact_shares(structure: str | Path, dcd: str | Path, *, first_frame: int = 0, chain: str = "B",
                   tail=TAIL, body=BODY, cutoff_a: float = CUTOFF_A, expected_frames: int | None = None) -> np.ndarray:
    """Share of the frames of ``dcd`` from ``first_frame`` on (0-based) in which the C-alpha atoms of a
    ``tail`` and a ``body`` residue of ``chain`` are closer than ``cutoff_a``: a tail x body array.
    ``expected_frames`` is the number of frames read; a different count is an error."""
    from vmd import atomsel, molecule

    tail, body = list(tail), list(body)
    molid = molecule.load("pdb", str(structure))
    try:
        molecule.delframe(molid, 0, 0)  # the structure's own coordinates are not a frame
        molecule.read(molid, "dcd", str(dcd), first=first_frame, waitfor=-1)
        frames = molecule.numframes(molid)
        if not frames:
            raise ValueError(f"{dcd}: no frames from {first_frame} on")
        if expected_frames is not None and frames != expected_frames:
            raise ValueError(f"{dcd}: {frames} frames from {first_frame} on, expected {expected_frames}")
        selections = []
        for residues in (tail, body):
            sel = atomsel(f"chain {chain} and name CA and resid {' '.join(map(str, residues))}", molid=molid)
            if [int(r) for r in sel.resid] != residues:
                raise ValueError(f"{structure}: chain {chain} CA atoms of residues {residues[0]}-{residues[-1]} not found in order")
            selections.append(sel)
        counts = np.zeros((len(tail), len(body)), dtype=np.int64)
        for frame in range(frames):
            xyz = []
            for sel in selections:
                sel.frame = frame
                sel.update()
                xyz.append(np.column_stack([sel.x, sel.y, sel.z]))
            distances = np.round(np.linalg.norm(xyz[0][:, None, :] - xyz[1][None, :, :], axis=2), 3)
            counts += distances < cutoff_a
    finally:
        molecule.delete(molid)
    return counts / frames


def padded(shares: np.ndarray) -> np.ndarray:
    """``shares`` (TAIL x BODY) in the deposited layout, with an empty row 0 (residue 356) and column 0."""
    shares = np.asarray(shares, float)
    if shares.shape != (len(TAIL), len(BODY)):
        raise ValueError(f"shares must be {len(TAIL)} x {len(BODY)}, not {shares.shape}")
    out = np.zeros((len(TAIL) + 1, len(BODY) + 1))
    out[1:, 1:] = shares
    return out


def local_maxima(matrix: np.ndarray, *, threshold: float = MAXIMA_THRESHOLD, footprint=MAXIMA_FOOTPRINT) -> np.ndarray:
    """Centers (row, column; fractional, in the deposited padded layout) of the regions of local maxima
    of ``matrix`` above ``threshold``: elements equal to the maximum over ``footprint`` (odd sizes),
    connected regions labeled, and each region's center of mass weighted by the matrix values."""
    from scipy.ndimage import center_of_mass, label, maximum_filter

    if footprint[0] % 2 == 0 or footprint[1] % 2 == 0:
        raise ValueError("the footprint must be odd in both dimensions")
    matrix = np.asarray(matrix, float)
    peaks = (matrix == maximum_filter(matrix, footprint=np.ones(footprint))) & (matrix > threshold)
    labeled, count = label(peaks)
    centers = np.array(center_of_mass(matrix, labeled, range(1, count + 1)), float).reshape(count, 2)
    # A one-step roundoff error in a weighted center can truncate a peak to the preceding
    # residue. Restore only adjacent integers, leaving fractional plateau centers intact.
    nearest = np.rint(centers)
    return np.where(np.nextafter(centers, nearest) == nearest, nearest, centers)


def maxima_residues(centers: np.ndarray) -> list[tuple[int, int]]:
    """(tail residue, body residue) of each center, truncated to whole residues as the deposited printout."""
    return [(int(row) + TAIL.start - 1, int(col)) for row, col in centers]


def contact_map_data(shares: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The residue-indexed contact shares and their local maxima with padded coordinates."""
    centers = local_maxima(padded(shares))
    table = pd.DataFrame(shares, index=pd.Index(TAIL, name="tail_residue"), columns=list(BODY))
    maxima = pd.DataFrame(
        [(t, b, row, column, shares[t - TAIL.start, b - BODY.start])
         for (t, b), (row, column) in zip(maxima_residues(centers), centers)],
        columns=("tail_residue", "body_residue", "center_row", "center_column", "share"),
    )
    return table, maxima


def active_tail_contact_map() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tail-to-body contact shares and maxima for the analyzed frames of active replica 46."""
    frames = STATES["active"]
    shares = contact_shares(frames.structure, frames.trajectory(FIGURE_REPLICA), first_frame=frames.first_frame,
                            expected_frames=frames.frames - frames.first_frame)
    return contact_map_data(shares)
