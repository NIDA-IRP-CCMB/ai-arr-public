"""Inputs and outputs of the conventional analysis of Figures 1 and S4 (the seeded clusters c1-c3,
the tail secondary structure, and the tail-body contact map of the active-state TREMD simulations).

The analysis was first made in the modeling_B2V2R repository (``ms_remd/fig5_ctail_cluster`` and
``ms_remd/si_ctail_interaction``, with ``conf_analysis/``), on the temperature-sorted trajectories of
``sorted_wrapped_wrong_stride/`` (7,599 frames per replica). Ported here, it reproduced those results
from the same inputs (October 15, 2026; the figure READMEs). It now reads the trajectories of
``sorted_wrapped/`` (7,586 frames per replica), which the latent-space analysis also reads
(``ai_arr.config``), by the user's decision of October 15, 2026.

Intermediate results (distances, frame indices, aligned trajectories, cluster DCDs) are written below
``OUTPUT_DIR`` (``AI_ARR_CONVENTIONAL_DIR``, normally ``~/work/ai-arr/conventional``), never
into the deposited folders; the plotted values of each figure are written to its folder under
``_ms_ctail/_revised/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ai_arr.config import conventional_dir, target_data_directory

CONDITION = "v2rpp_arr2dp_hmr"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
STRUCTURE = PROJECT_ROOT / "data" / "v2rpp_arr2dp_proteinonly.pdb"
INPUT_DIR = target_data_directory(CONDITION) / "sorted_wrapped"
REPLICAS = range(200)  # temperature-sorted, 0 = 290 K
FIGURE_REPLICA = 46  # single-replica views in Figures 1A, 1D, 1F, 1H, S2 and S4
TAIL = range(357, 419)  # chain B tail residues of Figures 1B and S3
DIHEDRAL_RESIDUES = range(TAIL.start, TAIL.stop - 1)  # the last residue has no psi angle
FRAMES_PER_REPLICA = 7586
FIRST_ANALYZED_FRAME = 1000  # Figures 1B and S3 leave out the first 0.5 us
OUTPUT_DIR = Path(conventional_dir)
DIHEDRALS_DIR = OUTPUT_DIR / "dihedrals"


T_LOW_K, T_HIGH_K = 290.0, 400.0  # temperatures of replicas 0 and 199

# The frames of the TAE analysis of each state (``ai_arr.run_registry.N_FRAMES``, ``BASAL_N_FRAMES``):
# replicas 37-46, from ``first_frame`` to the last of ``frames`` per replica. Figure 1B and the
# backbone-region figures read the tail dihedrals of these frames (``tail_dihedrals_file``).
TAE_REPLICAS = range(37, 47)


@dataclass(frozen=True)
class StateFrames:
    condition: str
    structure: Path
    frames: int
    first_frame: int

    def trajectory(self, replica: int) -> Path:
        """The temperature-sorted, wrapped trajectory of ``replica``; a missing file is an error."""
        if replica not in REPLICAS:
            raise ValueError(f"replica {replica} outside {REPLICAS.start}-{REPLICAS.stop - 1}")
        path = target_data_directory(self.condition) / "sorted_wrapped" / f"{self.condition}_rep{replica}_wrapped.dcd"
        if not path.is_file():
            raise FileNotFoundError(f"trajectory not found: {path}")
        return path


STATES = {
    "active": StateFrames(CONDITION, STRUCTURE, FRAMES_PER_REPLICA, FIRST_ANALYZED_FRAME),
    "basal": StateFrames("basal_arr2_hmr", PROJECT_ROOT / "data" / "basal_arr2_proteinonly.pdb", 4021, 400),
}


def tail_dihedrals_file(state: str, replica: int, out_dir: Path = DIHEDRALS_DIR) -> Path:
    """The tail backbone dihedrals of ``replica`` of ``state`` written by
    ``scripts/conventional/compute_tail_dihedrals.py`` (``residues``, ``phi``, ``psi``; analyzed frames)."""
    if state not in STATES:
        raise ValueError(f"unknown state {state!r}; expected one of {sorted(STATES)}")
    return Path(out_dir) / f"{STATES[state].condition}_rep{replica}_tail_dihedrals.npz"


def load_tail_dihedrals(state: str, out_dir: Path | None = None):
    """Residues and phi and psi (frames x residues) of the TAE frames of ``state``, all of
    ``TAE_REPLICAS`` in order (``tail_dihedrals_file``); a missing replica is an error."""
    import numpy as np

    residues, phi, psi = None, [], []
    for replica in TAE_REPLICAS:
        path = tail_dihedrals_file(state, replica) if out_dir is None else tail_dihedrals_file(state, replica, out_dir)
        if not path.is_file():
            raise FileNotFoundError(f"run scripts/conventional/compute_tail_dihedrals.py --state {state} first: {path}")
        with np.load(path) as data:
            if residues is not None and list(data["residues"]) != residues:
                raise ValueError(f"{path}: residues differ from those of the other replicas")
            expected = STATES[state].frames - STATES[state].first_frame
            angles_phi, angles_psi = data["phi"], data["psi"]
            if angles_phi.shape[0] != expected:
                raise ValueError(f"{path}: {angles_phi.shape[0]} frames, expected {expected}")
            residues = [int(r) for r in data["residues"]]
            shape = (expected, len(residues))
            if angles_phi.shape != shape or angles_psi.shape != shape:
                raise ValueError(f"{path}: expected phi and psi arrays of shape {shape}")
            phi.append(angles_phi)
            psi.append(angles_psi)
    return residues, np.concatenate(phi), np.concatenate(psi)


def replica_temperature(replica: int) -> float:
    """Temperature (K) of temperature-sorted replica ``replica``: the geometric ladder from 290 K to
    400 K over the 200 replicas, T_i = 290 (400/290)^(i/199), which gives the temperatures recorded in
    ``ai_arr.config`` (309.9 K for replica 41, 310.4 K for 42)."""
    if replica not in REPLICAS:
        raise ValueError(f"replica {replica} outside {REPLICAS.start}-{REPLICAS.stop - 1}")
    return T_LOW_K * (T_HIGH_K / T_LOW_K) ** (replica / (len(REPLICAS) - 1))


def trajectory(replica: int) -> Path:
    """The temperature-sorted, wrapped trajectory of ``replica`` (0-199); a missing file is an error."""
    if replica not in REPLICAS:
        raise ValueError(f"replica {replica} outside {REPLICAS.start}-{REPLICAS.stop - 1}")
    path = INPUT_DIR / f"{CONDITION}_rep{replica}_wrapped.dcd"
    if not path.is_file():
        raise FileNotFoundError(f"trajectory not found: {path}")
    return path
