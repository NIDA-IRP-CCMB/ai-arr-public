"""Backbone conformation of tail residues from their dihedral angles alone.

The manuscript assigns the secondary structure of the tail everywhere (Figure 1B, the molecular
graphics of Figures 6, S13, and S15, and the backbone-region figures) from the backbone dihedral angles
only, with three regions of the Ramachandran plot (the user, October 15, 2026: "it will only defined
by dihedral angles", with beta-strand and PPII "as two categories"):

- alpha (helical): -125 <= phi < -30 and -65 <= psi < 25 degrees (``ALPHA_BOX``);
- beta (beta-strand-like, extended): -180 <= phi < -95 degrees (``BETA_PHI``);
- PPII (polyproline II): -95 <= phi < -30 degrees (``PPII_PHI``);

beta and PPII both with psi >= 90 or psi < -170 degrees (``EXTENDED_PSI``; the band continues across
psi = 180). The regions are built around the centers of Hollingsworth and Karplus (alpha -63/-43,
beta -120/+130, PPII -65/+145); the beta/PPII border is the narrow bridge between the two regions,
"centered near phi, psi = -95, +140" (Hollingsworth, Berkholz, and Karplus, Protein Sci 2009); the
PPII upper phi limit of -30 is this study's rectangular approximation guided by the general-case
MolProbity Top8000 contours (Williams et al., Protein Sci 2018), not a published universal cutoff; the
alpha box was chosen to preserve the helical stretches under the earlier, broader rule.

- in a frame, a residue counts as helix only within a run of at least ``RUN_LENGTH`` (3)
  consecutive alpha residues, and as beta-strand-like or PPII (by its own region) only within a run
  of at least 3 consecutive residues of the extended band, beta or PPII (``runs``,
  ``conformation_classes``). An extended chain can alternate between the two regions: the tail strand
  paired with beta-strand I in the inactive crystal structure 1G4M has PPII angles at I386 and F388
  and beta angles at V387 and E389, and runs of one region alone would leave it without a class;
"""

from __future__ import annotations

import numpy as np

ALPHA_BOX = ((-125.0, -30.0), (-65.0, 25.0))  # (phi range, psi range), degrees, lower bound included
EXTENDED_PSI = (90.0, -170.0)  # psi at least the first or below the second (the band across psi = 180)
BETA_PHI = (-180.0, -95.0)
PPII_PHI = (-95.0, -30.0)  # study rectangle guided by the general-case Top8000 contours
RUN_LENGTH = 3
CLASSES = ("H", "E", "P", "-")  # helix, beta-strand-like, PPII, other (``conformation_classes``)


def regions(phi, psi) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Alpha, beta, and PPII masks of dihedral arrays (any shape, degrees); NaN is none of them."""
    phi, psi = np.asarray(phi, float), np.asarray(psi, float)
    (phi_lo, phi_hi), (psi_lo, psi_hi) = ALPHA_BOX
    alpha = (phi >= phi_lo) & (phi < phi_hi) & (psi >= psi_lo) & (psi < psi_hi)
    extended = (psi >= EXTENDED_PSI[0]) | (psi < EXTENDED_PSI[1])
    beta = extended & (phi >= BETA_PHI[0]) & (phi < BETA_PHI[1])
    ppii = extended & (phi >= PPII_PHI[0]) & (phi < PPII_PHI[1])
    return alpha, beta, ppii


def tail_phi_psi(structure, dcd, residues, *, chain: str = "B", first_frame: int = 0,
                 expected_frames: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Backbone phi and psi (frames x residues, degrees, by VMD) of ``residues`` of ``chain`` in the
    frames of ``dcd`` from ``first_frame`` on (0-based; the coordinates of ``structure`` are not a frame).
    ``expected_frames`` is the number of frames of the whole trajectory; a different count is an
    error. Every residue needs its neighbors' backbone atoms (the C-terminal residue has no psi)."""
    from vmd import atomsel, molecule

    residues = [int(r) for r in residues]
    molid = molecule.load("pdb", str(structure))
    try:
        selection = atomsel(f"chain {chain} and name CA and resid {' '.join(map(str, residues))}", molid=molid)
        if [int(r) for r in selection.resid] != residues:
            raise ValueError(f"{structure}: chain {chain} CA atoms of {residues[0]}-{residues[-1]} not found in order")
        molecule.delframe(molid, 0, 0)
        molecule.read(molid, "dcd", str(dcd), waitfor=-1)
        frames = molecule.numframes(molid)
        if expected_frames is not None and frames != expected_frames:
            raise ValueError(f"{dcd}: {frames} frames, expected {expected_frames}")
        if not 0 <= first_frame < frames:
            raise ValueError(f"{dcd}: first frame {first_frame} outside 0-{frames - 1}")
        phi, psi = [], []
        for frame in range(first_frame, frames):
            molecule.set_frame(molid, frame)
            selection.update()
            phi.append(selection.phi)
            psi.append(selection.psi)
    finally:
        molecule.delete(molid)
    return np.array(phi, float), np.array(psi, float)


def in_runs(mask, length: int = RUN_LENGTH) -> np.ndarray:
    """``mask`` (frames x residues) restricted to runs of at least ``length`` consecutive residues."""
    mask = np.asarray(mask, bool)
    if mask.ndim != 2:
        raise ValueError(f"mask must be frames x residues, not {mask.shape}")
    out = np.zeros_like(mask)
    width = mask.shape[1]
    if length > width:
        return out
    windows = np.ones((mask.shape[0], width - length + 1), bool)  # all of residues i to i + length - 1
    for offset in range(length):
        windows &= mask[:, offset:width - length + 1 + offset]
    for offset in range(length):
        out[:, offset:width - length + 1 + offset] |= windows
    return out


def _check(phi, psi):
    phi, psi = np.asarray(phi, float), np.asarray(psi, float)
    if phi.shape != psi.shape or phi.ndim != 2 or not len(phi):
        raise ValueError(f"phi and psi must be equal non-empty frames x residues arrays: {phi.shape}, {psi.shape}")
    return phi, psi


def runs(phi, psi, *, length: int = RUN_LENGTH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Helix, beta-strand-like, and PPII masks (frames x residues): alpha residues in runs of at
    least ``length`` alpha residues, and beta and PPII residues in runs of at least ``length``
    residues of the extended band (beta or PPII)."""
    alpha, beta, ppii = regions(*_check(phi, psi))
    extended = in_runs(beta | ppii, length)
    return in_runs(alpha, length), extended & beta, extended & ppii


def conformation_shares(phi, psi, *, length: int = RUN_LENGTH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Share of frames in which each residue counts as helix, as beta-strand-like, and as PPII
    (``phi`` and ``psi`` are frames x residues, consecutive residues in sequence order; ``runs``)."""
    return tuple(mask.mean(axis=0) for mask in runs(phi, psi, length=length))


def conformation_classes(phi, psi, *, length: int = RUN_LENGTH) -> np.ndarray:
    """Class of each residue in each frame (frames x residues of ``CLASSES``, ``runs``): helix ``H``,
    beta-strand-like ``E``, PPII ``P``, or other ``-``. The regions do not overlap, so a residue has
    one class."""
    alpha, beta, ppii = runs(phi, psi, length=length)
    classes = np.full(alpha.shape, "-", dtype="<U1")
    classes[alpha], classes[beta], classes[ppii] = "H", "E", "P"
    return classes
