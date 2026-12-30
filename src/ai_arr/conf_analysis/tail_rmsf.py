"""Per-residue C-alpha RMSF of the tail after superposition on the stable main body.

The frames of one temperature-sorted replica are superposed with the iterative protocol of the
conventional analysis (``ai_arr.conf_analysis.seeded_clusters.align_on_stable_body``: first on the
C-alpha atoms of residues 1-356, then on those with an RMSF below 1.4 A, until that set no longer
changes or its mean RMSF no longer decreases), and the RMSF of every C-alpha atom of the chain is
computed over the trajectory frames only (the structure, frame 0, which the alignment uses as its
reference, is left out). Figure S2 (``_ms_ctail/_revised/figS2_basal_tail_rmsf/``) plots the tail
of basal replica 46.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ai_arr.conf_analysis.conventional import FIGURE_REPLICA, STATES, TAIL
from ai_arr.conf_analysis.seeded_clusters import CHAIN, AlignmentRecord, align_on_stable_body

# Asher et al., Cell 2022 (PMC9191627), define D384-L396 as the middle segment.
ASHER_2022 = (("proximal", 357, 383), ("middle", 384, 396), ("distal", 397, 418))


def aligned_rmsf(structure: Path, dcd: Path, *, first_frame: int, expected_frames: int,
                 chain: str = CHAIN) -> tuple[np.ndarray, np.ndarray, AlignmentRecord]:
    """Residue numbers and C-alpha RMSF (A) of ``chain`` over frames ``first_frame`` to the last of
    ``dcd`` (0-based), after superposition on the stable main body, with the alignment record. The
    trajectory must hold ``expected_frames`` frames; a different count is an error."""
    from vmd import atomsel, molecule

    molid = molecule.load("pdb", str(structure))
    try:
        molecule.read(molid, "dcd", str(dcd), first=first_frame, waitfor=-1)
        loaded = molecule.numframes(molid) - 1
        if loaded != expected_frames - first_frame:
            raise ValueError(f"{dcd}: {loaded} frames from frame {first_frame}, expected "
                             f"{expected_frames - first_frame} ({expected_frames} in all)")
        record = align_on_stable_body(molid, chain=chain)
        calpha = atomsel(f"all and name CA and chain {chain}", molid=molid)
        residues = np.array(calpha.resid, dtype=int)
        rmsf = np.array(calpha.rmsf(first=1, last=loaded), dtype=float)
    finally:
        molecule.delete(molid)
    return residues, rmsf, record


def basal_tail_rmsf() -> tuple[pd.DataFrame, AlignmentRecord]:
    """Tail C-alpha RMSF and alignment record for the analyzed frames of basal replica 46."""
    frames = STATES["basal"]
    residues, rmsf, record = aligned_rmsf(frames.structure, frames.trajectory(FIGURE_REPLICA),
                                         first_frame=frames.first_frame, expected_frames=frames.frames)
    data = pd.DataFrame({"residue": residues, "rmsf_A": rmsf})
    data = data[data.residue.isin(TAIL)].reset_index(drop=True)
    if data.residue.tolist() != list(TAIL):
        raise ValueError(f"tail residues {TAIL.start}-{TAIL.stop - 1} are not all present in sequence order")
    data["segment"] = [next(name for name, first, last in ASHER_2022 if first <= residue <= last)
                       for residue in data.residue]
    return data, record
