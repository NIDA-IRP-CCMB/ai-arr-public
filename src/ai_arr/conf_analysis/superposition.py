"""Rigid superposition and body-aligned segment geometry of arrestin frames.

``kabsch`` is the superposition used by the cluster tail-RMSD analysis
(``scripts/residue_token/compute_cluster_tail_rmsd.py``) of the deposited
figures. ``align_on_body`` places tail segments in the frame of a reference
main body, as in the main-body–tail RMSD scheme: each frame's main body is
superposed on the reference body and the same transform is applied to its tail
coordinates, so a segment's coordinates reflect both its own conformation and
its placement relative to the body.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def kabsch(P, Q):
    """Rotation ``R``, translation ``t``, and RMSD aligning ``P`` onto ``Q``.

    Both are ``(N, 3)``; the aligned coordinates are ``P @ R + t``.
    """
    mu_P = P.mean(axis=0)
    mu_Q = Q.mean(axis=0)
    Pc = P - mu_P
    Qc = Q - mu_Q
    # align_vectors(a, b) finds the rotation that maps b onto a.
    rot_obj, rmsd_val = Rotation.align_vectors(Qc, Pc)
    R_matrix = rot_obj.as_matrix().T  # row-vector convention
    t = mu_Q - mu_P @ R_matrix
    # SciPy returns sqrt(sum of squared deviations); normalize to per-atom RMSD.
    real_rmsd = rmsd_val / np.sqrt(P.shape[0])
    return R_matrix, t, real_rmsd


def align_on_body(body: np.ndarray, segments: np.ndarray, reference_body: np.ndarray) -> np.ndarray:
    """Segment coordinates of each frame after superposing its body on ``reference_body``.

    ``body`` is ``(F, Nb, 3)``, ``segments`` ``(F, Ns, 3)``, ``reference_body``
    ``(Nb, 3)``; returns ``(F, Ns, 3)``.
    """
    if body.shape[0] != segments.shape[0] or body.shape[1:] != reference_body.shape:
        raise ValueError(f"shape mismatch: body {body.shape}, segments {segments.shape}, "
                         f"reference {reference_body.shape}")
    aligned = np.empty(segments.shape, dtype=np.float64)
    for frame in range(body.shape[0]):
        R, t, _ = kabsch(body[frame].astype(np.float64), reference_body.astype(np.float64))
        aligned[frame] = segments[frame].astype(np.float64) @ R + t
    return aligned


def rmsd_to(coords: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Per-frame RMSD of ``(F, N, 3)`` coordinates to ``(N, 3)`` without refitting."""
    return np.sqrt(((coords - reference) ** 2).sum(axis=2).mean(axis=1))
