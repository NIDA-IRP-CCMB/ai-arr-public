"""The conventional "seeded clusters" c1-c3 of Figure 1, ported from the deposited analysis.

Port of ``conf_analysis/ctail/remd_ctail_cdomain.py`` and ``conf_analysis/ctail/common/export.py`` of
the modeling_B2V2R repository as they were run for the deposited results (commit ``0066829``,
December 15, 2024). The trajectories and structure are those of ``ai_arr.conf_analysis.conventional``.
The steps, per replica:

1. **Seeds** (``ca_distances``, ``seed_frames``, ``cluster_seeds``). The chain B C-alpha distance of
   a residue pair is measured in every frame of the unaligned trajectory and rounded to three
   decimals, as in the deposited ``<pair>_dist/*.dist`` files; frames with a rounded distance below
   14.5 A, the contact cutoff of Figure S4 (``contact_ratios.CUTOFF_A``), seed a cluster (the earlier
   analysis took at most 14.6 A; one contact definition since October 18, 2026, the user): residues 374 and 307 (``374-307``) for c1, 375 and 255 (``375-255``)
   for c2, and 392 and 244 (``392-244``) for c3 (the earlier analysis left the c2 seeds out of the c3
   seeds; since October 17, 2026, no cluster leaves out another's seeds, the user). The c1 pair is the one of
   the deposited expansion (set December 15, 2024); the modeling_B2V2R code later names 376-312
   (``cdomain.py:288``), whose seeds are not contained in the deposited expanded c1 of any replica.
2. **Alignment** (``align_on_stable_body``, ``export.py:223-312``). Every frame is superposed on
   the structure by the chain B C-alpha atoms of residues 1-356; then the C-alpha atoms whose RMSF
   (over the structure and all frames) is below 1.4 A are taken and the frames refitted on them, for
   as long as the mean RMSF of the taken atoms decreases and the set changes, at most 21 rounds.
3. **Expansion** (``expand_seeds``, ``cdomain.py:135-247``). The C-alpha RMSD of the cluster's tail
   segment (366-381 for c1 and c2, 383-397 for c3) is computed between aligned frames without
   refitting, so that it measures the segment's conformation and placement on the main body. Each
   round takes the frame of the set with the smallest mean RMSD to the others as the centroid and
   the mean plus the standard deviation of its RMSDs as the threshold (capped at ``cap``, initially
   the segment's last minus first residue number in A: 15 A and 14 A), and collects every frame of
   the replica closer than the threshold to the centroid. Two variants differ in when they stop
   (see ``expand_seeds``). The earlier Figure 1 counted the ``statistics`` variant in its
   distributions and drew the ``clean`` variant, with c3 reduced by the frames of clean c2, as its
   cluster DCDs. Since October 17, 2026 (the user), both come from the ``clean`` variant, which keeps
   every cluster within its RMSD bound, and c3 is not reduced by c2. Each cluster is defined by its
   own residue pair and segment only, so c3 (residues 383-397) can share frames with c1 or c2
   (residues 366-381); the ``statistics`` variant remains available.
4. **Distributions** (``block_statistics``, ``cdomain.py:50-97``), over all 200 replicas: the
   cumulative number of cluster frames of each replica in blocks of 500 frames, divided by the sum
   over the replicas at the same block.

All RMSDs, fits, and RMSFs are computed by VMD (``vmd-python``), as in the deposited code, so that
the decisions at a threshold are made on the same single-precision values. On the deposited inputs
(``sorted_wrapped_wrong_stride/``) the port reproduced the deposited seeds, frame sets, distributions,
and the aligned and cluster trajectories of replicas 46-49 (October 15, 2026; Figure 1 README). The
workflow entry point is
``scripts/conventional/build_seeded_clusters.py``; its output layout is that of the deposited
``clustering_results`` folder (``OUTPUT_DIR / "seeded_clusters"``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ai_arr.conf_analysis.contact_ratios import CUTOFF_A
from ai_arr.conf_analysis.conventional import (CONDITION, FRAMES_PER_REPLICA, OUTPUT_DIR, REPLICAS,
                                               STRUCTURE, trajectory)

SEEDED_DIR = OUTPUT_DIR / "seeded_clusters"
CHAIN = "B"

SEED_CUTOFF = CUTOFF_A  # A, the contact cutoff of Figure S4, applied below to the distance rounded to SEED_DECIMALS
SEED_DECIMALS = 3  # calc_geometry.py:62 and the .dist format (cdomain.py:115)
SEED_PAIRS = {"374-307": (374, 307), "375-255": (375, 255), "392-244": (392, 244)}

# alignment (export.py:223-312, ctail/config.py:17, 28)
INITIAL_BODY = "1 to 356"
RMSF_CUTOFF = 1.4  # A
INITIAL_MEAN_RMSF = 2.0  # A, the value the first round's mean RMSF must fall below (export.py:246)
MAX_ALIGNMENT_ROUNDS = 21  # the loop stops after the round in which its counter exceeds 20 (export.py:295)

VARIANTS = ("statistics", "clean")
GROWTH_LIMIT = 0.4  # new frames above this share of the set halve the cap (cdomain.py:160, 237)

# distributions (cdomain.py:50-97, 317-318)
BLOCK_SIZE = 500
BLOCK_FRAME_OFFSET = 1  # block of 0-based frame f: int((f + 1) / 500), so block 0 holds 499 frames
BLOCKS_USED = FRAMES_PER_REPLICA // BLOCK_SIZE  # 15: range(num_block - 1) with num_block = frames // 500 + 1


@dataclass(frozen=True)
class SeededCluster:
    """A seeded cluster: its seed pair (a key of ``SEED_PAIRS``), the clusters whose seed frames it
    leaves out, and its tail segment (first and last residue)."""
    seed_pair: str
    segment: tuple[int, int]
    exclude_seeds_of: tuple[str, ...] = ()

    @property
    def initial_cap(self) -> float:
        """The first RMSD cap: the last minus the first residue number of the segment, in A
        (``hard_threshold = epitope_end - epitope_start``, cdomain.py:150)."""
        return float(self.segment[1] - self.segment[0])


# keys as in the deposited files (cluster1-3 = c1-c3; a "p" suffix marks the expanded clusters)
CLUSTERS = {
    "cluster1": SeededCluster("374-307", (366, 381)),
    "cluster2": SeededCluster("375-255", (366, 381)),
    "cluster3": SeededCluster("392-244", (383, 397)),
}


def ca_selection(first: int, last: int | None = None, chain: str = CHAIN) -> str:
    """VMD selection of the C-alpha atoms of ``chain`` residues ``first``-``last`` (or one residue)."""
    residues = f"{first}" if last is None else f"{first} to {last}"
    return f"resid {residues} and name CA and chain {chain}"


# ----------------------------------------------------------------------------------------------- files

def dist_file(out_dir: Path, pair: str, replica: int) -> Path:
    return Path(out_dir) / f"{pair}_dist" / f"{CONDITION}_rep{replica}_wrapped_{pair}.dist"


def aligned_dcd_file(out_dir: Path, replica: int) -> Path:
    return Path(out_dir) / "aligned_traj" / f"aligned_{CONDITION}_rep{replica}_wrapped.dcd"


def rmsf_file(out_dir: Path, replica: int) -> Path:
    return Path(f"{aligned_dcd_file(out_dir, replica)}.rmsf")


def seed_file(out_dir: Path, replica: int) -> Path:
    return Path(out_dir) / "seeds" / f"replica{replica}.index"


def replica_index_file(out_dir: Path, replica: int, variant: str) -> Path:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    folder = "replica_index" if variant == "statistics" else "replica_index_clean"
    return Path(out_dir) / folder / f"replica{replica}.index"


def expansion_log_file(out_dir: Path, replica: int, variant: str) -> Path:
    return Path(out_dir) / "expansion_log" / variant / f"replica{replica}.json"


def cluster_dcd_file(out_dir: Path, replica: int, cluster: str) -> Path:
    return Path(out_dir) / f"{CONDITION}_rep{replica}_wrapped_{cluster}p.dcd"


def _write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary name, so that a file is either complete or absent."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.part")
    partial.write_text(text)
    os.replace(partial, path)


def write_json(path: Path, data) -> None:
    _write_text(path, json.dumps(data))


def read_json(path: Path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"not found: {path}")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------------------------- seeds

def ca_distances(molid: int, pair: tuple[int, int], chain: str = CHAIN) -> np.ndarray:
    """C-alpha distance of the residue ``pair`` of ``chain`` in every trajectory frame of ``molid``
    (frame 0 is the structure and is left out), rounded to ``SEED_DECIMALS``
    (``calc_dist_twoatoms``, calc_geometry.py:54-65)."""
    from vmd import atomsel, measure

    atoms = []
    for residue in pair:
        index = atomsel(ca_selection(residue, chain=chain), molid=molid).index
        if len(index) != 1:
            raise ValueError(f"expected one C-alpha atom of chain {chain} residue {residue}, found {len(index)}")
        atoms.append(int(index[0]))
    return np.round(np.array(measure.bond(atoms[0], atoms[1], molid=molid, first=1, last=-1)), SEED_DECIMALS)


def format_dist(distances: np.ndarray) -> str:
    """The deposited ``.dist`` format: one line ``<1-based frame>, <distance with three decimals>``."""
    return "".join(f"{frame + 1}, {value:.{SEED_DECIMALS}f}\n" for frame, value in enumerate(distances))


def read_dist(path: Path) -> np.ndarray:
    """Distances of a ``.dist`` file, in frame order; the 1-based frame numbers must run 1, 2, ..."""
    rows = [line.split(",") for line in Path(path).read_text().splitlines() if line.strip()]
    frames = [int(row[0]) for row in rows]
    if frames != list(range(1, len(rows) + 1)):
        raise ValueError(f"{path}: frame numbers are not 1-{len(rows)} in order")
    return np.array([float(row[1]) for row in rows])


def seed_frames(distances: np.ndarray, cutoff: float = SEED_CUTOFF) -> list[int]:
    """0-based frames whose distance, as written with ``SEED_DECIMALS`` decimals, is below ``cutoff``, as
    a contact of Figure S4 (``contact_ratios.contact_shares``)."""
    return [frame for frame, value in enumerate(distances) if float(f"{value:.{SEED_DECIMALS}f}") < cutoff]


def cluster_seeds(pair_seeds: dict[str, list[int]], clusters: dict[str, SeededCluster] = CLUSTERS
                  ) -> dict[str, list[int]]:
    """Seed frames of each cluster from the seed frames of each pair; a cluster leaves out the seed
    frames of the clusters in its ``exclude_seeds_of`` (the earlier analysis: c3 without c2,
    cdomain.py:338-347; no cluster of ``CLUSTERS`` does so)."""
    seeds = {}
    for name, cluster in clusters.items():
        excluded = set()
        for other in cluster.exclude_seeds_of:
            excluded.update(pair_seeds[clusters[other].seed_pair])
        seeds[name] = [frame for frame in pair_seeds[cluster.seed_pair] if frame not in excluded]
    return seeds


# ------------------------------------------------------------------------------------------- alignment

def stable_residues(rmsf, cutoff: float = RMSF_CUTOFF, first_residue: int = 1) -> tuple[int, float, str, str]:
    """Residues with an RMSF below ``cutoff`` (``process_rmsf``, export.py:314-355): their number,
    their mean RMSF, and their consecutive ranges as a VMD (``"61 to 61 124 to 130"``) and a PyMOL
    (``"61:61+124:130"``) residue string. ``rmsf[i]`` belongs to residue ``first_residue + i``."""
    rmsf = np.asarray(rmsf, dtype=float)
    stable = np.flatnonzero(rmsf < cutoff)
    if stable.size == 0:
        raise ValueError(f"no residue with an RMSF below {cutoff} A")
    breaks = np.flatnonzero(np.diff(stable) > 1)
    starts = np.concatenate(([stable[0]], stable[breaks + 1])) + first_residue
    ends = np.concatenate((stable[breaks], [stable[-1]])) + first_residue
    vmd = " ".join(f"{a} to {b}" for a, b in zip(starts, ends))
    pymol = "+".join(f"{a}:{b}" for a, b in zip(starts, ends))
    total = 0.0
    for value in rmsf[stable]:  # summed in residue order as in the deposited loop
        total += value
    return int(stable.size), total / stable.size, vmd, pymol


def format_rmsf(rmsf, count: int, mean: float, vmd: str, pymol: str) -> str:
    """The deposited ``.rmsf`` format (export.py:340-352)."""
    lines = [f"{i + 1},{value:10.3f}" for i, value in enumerate(rmsf)]
    lines += [pymol, vmd, f"count:{count}, average:{mean:10.5f}"]
    return "\n".join(lines) + "\n"


@dataclass
class AlignmentRecord:
    """Rounds of ``align_on_stable_body``: the residues each round was fitted on, and the number and
    mean RMSF of the stable residues found after it; ``rmsf`` is that of the last round."""
    fitted_on: list[str] = field(default_factory=list)
    counts: list[int] = field(default_factory=list)
    means: list[float] = field(default_factory=list)
    found: list[str] = field(default_factory=list)
    pymol: str = ""
    rmsf: list[float] = field(default_factory=list)

    @property
    def final_body(self) -> str:
        """The residues of the last fit, on which the aligned trajectory is superposed."""
        return self.fitted_on[-1]

    def to_text(self) -> str:
        return format_rmsf(self.rmsf, self.counts[-1], self.means[-1], self.found[-1], self.pymol)


def align_on_stable_body(molid: int, *, initial: str = INITIAL_BODY, cutoff: float = RMSF_CUTOFF,
                         max_rounds: int = MAX_ALIGNMENT_ROUNDS, move: str = "all",
                         chain: str = CHAIN) -> AlignmentRecord:
    """Superpose every trajectory frame of ``molid`` (frames 1 onward) in place on frame 0 (the
    structure) by the C-alpha atoms of the stable main body (``align``, export.py:223-312).

    Each round fits the C-alpha atoms of ``chain`` residues ``initial`` (first round) or of the
    residues found stable in the previous round, moving the atoms ``move``; then the RMSF of all
    C-alpha atoms of ``chain`` is computed over frame 0 and all frames (VMD ``rmsf`` of frames 0 to
    the last, as deposited), and the residues below ``cutoff`` are found (``stable_residues``). A new
    round follows while their mean RMSF decreases (from ``INITIAL_MEAN_RMSF``) and the residues
    change, at most ``max_rounds``. The fits compound: each round moves the frames of the previous one.
    The C-alpha atoms of ``chain`` must be residues 1, 2, ..., as the deposited code numbers them by
    position.
    """
    from vmd import atomsel, molecule

    frames = molecule.numframes(molid) - 1
    if frames < 1:
        raise ValueError("no trajectory frames after the structure (frame 0)")
    calpha = atomsel(f"all and name CA and chain {chain}", molid=molid)
    residues = list(calpha.resid)
    if residues != list(range(1, len(residues) + 1)):
        raise ValueError(f"chain {chain} C-alpha residues are not numbered 1-{len(residues)} in order")
    whole = atomsel(move, molid=molid)
    record = AlignmentRecord()
    body, best_mean = initial, INITIAL_MEAN_RMSF
    for _ in range(max_rounds):
        fit = atomsel(f"resid {body} and name CA and chain {chain}", molid=molid)
        reference = atomsel(f"resid {body} and name CA and chain {chain}", molid=molid, frame=0)
        if len(fit) == 0:
            raise ValueError(f"no C-alpha atoms in residues {body}")
        for frame in range(1, frames + 1):
            fit.frame = frame
            whole.frame = frame
            fit.update()
            whole.update()
            whole.move(fit.fit(reference))
        rmsf = calpha.rmsf()
        count, mean, found, pymol = stable_residues(rmsf, cutoff)
        record.fitted_on.append(body)
        record.counts.append(count)
        record.means.append(mean)
        record.found.append(found)
        record.pymol, record.rmsf = pymol, [float(v) for v in rmsf]
        if mean < best_mean and found != body:
            best_mean, body = mean, found
        else:
            break
    return record


# ------------------------------------------------------------------------------------------- expansion

class SegmentRmsd:
    """C-alpha RMSD of a tail segment between frames of a VMD molecule without refitting
    (``atomsel.rmsd``, as ``calculate_pairwise_rmsd`` and ``get_frames_under_rmsd``, export.py:79-175).
    Frames are 0-based trajectory frames (molecule frame ``f + 1``; frame 0 is the structure)."""

    def __init__(self, molid: int, segment: tuple[int, int], chain: str = CHAIN):
        from vmd import atomsel, molecule

        self.frames = molecule.numframes(molid) - 1
        text = ca_selection(*segment, chain=chain)
        self._a = atomsel(text, molid=molid)
        self._b = atomsel(text, molid=molid)
        if len(self._a) != segment[1] - segment[0] + 1:
            raise ValueError(f"{text}: {len(self._a)} atoms, expected {segment[1] - segment[0] + 1}")

    def pairwise(self, frames: list[int]) -> np.ndarray:
        """Symmetric RMSD matrix of ``frames`` with a zero diagonal (each pair computed once; VMD's
        RMSD is symmetric bit for bit, and the deposited code filled both halves)."""
        n = len(frames)
        matrix = np.zeros((n, n))
        a, b = self._a, self._b
        for i in range(n):
            a.frame = int(frames[i]) + 1
            for j in range(i + 1, n):
                b.frame = int(frames[j]) + 1
                matrix[i, j] = matrix[j, i] = a.rmsd(b)
        return matrix

    def to_frame(self, reference: int) -> np.ndarray:
        """RMSD of every frame to frame ``reference``."""
        a, b = self._a, self._b
        a.frame = int(reference) + 1
        values = np.empty(self.frames)
        for j in range(self.frames):
            b.frame = j + 1
            values[j] = a.rmsd(b)
        return values


def centroid_and_threshold(matrix: np.ndarray) -> tuple[int, float]:
    """Row of the smallest mean (the first of ties) and the mean plus the standard deviation (the
    maximum-likelihood one, of ``scipy.stats.norm.fit``) of that row, which includes its zero
    diagonal (``calculate_pairwise_rmsd``, export.py:111-144)."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError(f"expected a non-empty square matrix, got shape {matrix.shape}")
    row = int(np.argmin(np.mean(matrix, axis=1)))
    values = matrix[row, :]
    mean = values.mean()
    std = np.sqrt(((values - mean) ** 2).mean())
    return row, float(mean + std)


def expand_seeds(seeds: list[int], rmsd, cap: float, variant: str, *, frames: int = FRAMES_PER_REPLICA,
                 growth_limit: float = GROWTH_LIMIT) -> tuple[list[int], list[dict]]:
    """Expand the ``seeds`` (0-based frames, in order) of one cluster in one replica.

    ``rmsd`` provides ``pairwise(frames) -> matrix`` and ``to_frame(frame) -> RMSD of every frame``
    (``SegmentRmsd``). Each round (``get_extra``, cdomain.py:178-201) takes the centroid and the
    uncapped threshold of the set (``centroid_and_threshold``), uses ``min(threshold, cap)``, and
    collects the frames with an RMSD to the centroid below it; frames not yet in the set are new.
    The rounds then continue as deposited:

    ``statistics`` (``expand_clusters``, cdomain.py:135-175): stop when there are no new frames;
    when the new frames exceed ``growth_limit`` of the set or the previous merged round's new
    frames (initially ``frames``), halve the cap and repeat; otherwise merge them, and stop if the
    uncapped threshold exceeds the cap.

    ``clean`` (``expand_clusters_clean``, cdomain.py:205-247): stop when there are no new frames;
    in the first round only, when the uncapped threshold exceeds the cap, replace the set by the
    frames under the cap and stop; otherwise halve or merge as above, without the stop after a
    merge. The round counter counts halving rounds too.

    Returns the frames (sorted after a merge) and one record per round.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    if not seeds:
        raise ValueError("no seed frames: the deposited expansion requires at least one")
    if sorted(set(seeds)) != list(seeds) or seeds[0] < 0 or seeds[-1] >= frames:
        raise ValueError(f"seed frames must be distinct, ascending, and within 0-{frames - 1}")
    members = list(seeds)
    last_new = frames
    log = []
    cached = None
    for round_ in range(10 ** 6):
        if cached is None or cached[0] != members:  # a halving round keeps the set and its centroid
            row, uncapped = centroid_and_threshold(rmsd.pairwise(members))
            cached = (list(members), row, uncapped)
        _, row, uncapped = cached
        centroid = members[row]
        threshold = cap if uncapped > cap else uncapped
        distances = rmsd.to_frame(centroid)
        if len(distances) != frames:
            raise ValueError(f"{len(distances)} RMSDs to the centroid, expected {frames}")
        under = [int(j) for j in np.flatnonzero(distances < threshold)]
        present = set(members)
        new = [j for j in under if j not in present]
        entry = {"round": round_, "members": len(members), "centroid": centroid, "uncapped": uncapped,
                 "cap": cap, "under": len(under), "new": len(new)}
        if not new:
            entry["action"] = "stop: no new frames"
        elif variant == "clean" and uncapped > cap and round_ == 0:
            members = under
            entry["action"] = "stop: replaced by the frames under the cap"
        elif len(new) > growth_limit * len(members) or len(new) > last_new:
            cap = cap / 2
            entry["action"] = "halve the cap"
        else:
            members = sorted(set(under + members))
            if variant == "statistics" and uncapped > cap:
                entry["action"] = "merge and stop: uncapped threshold above the cap"
            else:
                last_new = len(new)
                entry["action"] = "merge"
        log.append(entry)
        if entry["action"].startswith(("stop", "merge and stop")):
            return members, log
    raise RuntimeError("expansion did not stop")


# --------------------------------------------------------------------------------------- distributions

def block_statistics(indices: dict, *, replicas=REPLICAS, block_size: int = BLOCK_SIZE,
                     blocks: int = BLOCKS_USED, frame_offset: int = BLOCK_FRAME_OFFSET
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative frame counts of each replica by block and their share of the sum over the replicas
    (``index_to_statistics``, cdomain.py:50-97). ``indices`` maps every replica (``int`` or ``str``
    key) to its 0-based frames.

    As deposited, frame ``f`` falls in block ``int((f + frame_offset) / block_size)`` (with the
    default offset of 1, block 0 holds frames 0-498 and block ``b`` frames ``500 b - 1`` to
    ``500 b + 498``), and only blocks ``0`` to ``blocks - 1`` are counted (15 blocks: frames from
    7499 on, 1-based 7500 on, are left out). A block in which no replica has a frame gets shares of 0.
    Returns the cumulative counts and shares, ``(replicas, blocks)`` each.
    """
    replicas = list(replicas)
    keyed = {int(k): v for k, v in indices.items()}
    missing = [r for r in replicas if r not in keyed]
    if missing:
        raise ValueError(f"frame indices missing for {len(missing)} replicas (first: {missing[:5]})")
    counts = np.zeros((len(replicas), blocks), dtype=np.int64)
    for i, replica in enumerate(replicas):
        for frame in keyed[replica]:
            block = int((int(frame) + frame_offset) / block_size)
            if block < blocks:
                counts[i, block] += 1
    cumulative = np.cumsum(counts, axis=1)
    totals = cumulative.sum(axis=0)
    shares = np.divide(cumulative, totals, out=np.zeros(cumulative.shape), where=totals > 0)
    return cumulative, shares


def format_block_csv(values: np.ndarray, decimals: int, replicas=REPLICAS) -> str:
    """The deposited ``_acc.csv`` (``decimals=3``) and ``_acc_normalized.csv`` (``decimals=5``) layout:
    no header, one row per replica, ``<replica>, <block 0>, <block 1>, ...``."""
    return "".join(f"{replica}" + "".join(f", {v:.{decimals}f}" for v in row) + "\n"
                   for replica, row in zip(replicas, values))


def write_block_csvs(out_dir: Path, prefix: str, indices: dict, replicas=REPLICAS) -> None:
    """Write ``<prefix>_15A_acc.csv`` and ``<prefix>_15A_acc_normalized.csv`` of ``indices``."""
    cumulative, shares = block_statistics(indices, replicas=replicas)
    _write_text(Path(out_dir) / f"{prefix}_15A_acc.csv", format_block_csv(cumulative, 3, replicas))
    _write_text(Path(out_dir) / f"{prefix}_15A_acc_normalized.csv", format_block_csv(shares, 5, replicas))


def exported_frames(out_dir: Path, replica: int) -> dict[str, list[int]]:
    """Frames of each cluster DCD of ``replica``: its clean clusters, read from its clean index file, so
    that a scene can check the DCD it loads against the index the DCD was written from."""
    return read_json(replica_index_file(out_dir, replica, "clean"))


# --------------------------------------------------------------------------------------------- replica

def process_replica(replica: int, *, out_dir: Path = SEEDED_DIR, variants=VARIANTS, export: bool = False,
                    structure: Path = STRUCTURE, dcd: Path | None = None,
                    frames: int = FRAMES_PER_REPLICA) -> dict:
    """All per-replica steps for ``replica``: seed distances and frames, alignment, expansion in each
    of ``variants``, and, with ``export``, the aligned trajectory and the cluster DCDs (clean variant).
    ``dcd`` defaults to the conventional trajectory of the replica, which must hold ``frames``
    frames. Returns the frame counts of every result."""
    import time

    from vmd import molecule

    if export and "clean" not in variants:
        raise ValueError("the cluster DCDs are made from the clean variant; include it in the variants")
    out_dir = Path(out_dir)
    dcd = Path(dcd) if dcd is not None else trajectory(replica)
    started = time.perf_counter()
    molid = molecule.load("pdb", str(structure))
    try:
        molecule.read(molid, "dcd", str(dcd), waitfor=-1)
        if molecule.numframes(molid) - 1 != frames:
            raise ValueError(f"{dcd}: {molecule.numframes(molid) - 1} frames, expected {frames}")
        pair_seeds = {}
        for pair, residues in SEED_PAIRS.items():
            distances = ca_distances(molid, residues)
            if len(distances) != frames:
                raise ValueError(f"{pair}: {len(distances)} distances, expected {frames}")
            _write_text(dist_file(out_dir, pair, replica), format_dist(distances))
            pair_seeds[pair] = seed_frames(distances)
        seeds = cluster_seeds(pair_seeds)
        write_json(seed_file(out_dir, replica), {**pair_seeds, **seeds})
        timing = {"seeds_s": time.perf_counter() - started}

        record = align_on_stable_body(molid)
        _write_text(rmsf_file(out_dir, replica), record.to_text())
        timing["alignment_s"] = time.perf_counter() - started - timing["seeds_s"]

        summary = {"replica": replica, "seeds": {k: len(v) for k, v in {**pair_seeds, **seeds}.items()},
                   "alignment_rounds": len(record.counts), "fitted_on": record.final_body}
        results = {}
        for variant in variants:
            t0 = time.perf_counter()
            results[variant], logs = {}, {}
            for name, cluster in CLUSTERS.items():
                rmsd = SegmentRmsd(molid, cluster.segment)
                results[variant][name], logs[name] = expand_seeds(seeds[name], rmsd, cluster.initial_cap,
                                                                  variant, frames=frames)
            write_json(replica_index_file(out_dir, replica, variant), results[variant])
            write_json(expansion_log_file(out_dir, replica, variant), logs)
            summary[variant] = {k: len(v) for k, v in results[variant].items()}
            timing[f"{variant}_s"] = time.perf_counter() - t0

        if export:
            from ai_arr.clustering.analysis import export_cluster_dcd

            aligned = aligned_dcd_file(out_dir, replica)
            partial = aligned.with_name(f".{aligned.name}.part")
            partial.parent.mkdir(parents=True, exist_ok=True)
            molecule.write(molid, "dcd", str(partial), first=1, stride=1)
            os.replace(partial, aligned)
            summary["exported"] = {}
            for name, export_frames in results["clean"].items():
                path = cluster_dcd_file(out_dir, replica, name)
                partial = path.with_name(f".{path.name}.part")
                written = export_cluster_dcd(str(aligned), str(partial), export_frames, str(structure))
                if written != len(export_frames) or not export_frames:
                    raise ValueError(f"{path.name}: {written} frames written, expected {len(export_frames)}")
                os.replace(partial, path)
                summary["exported"][name] = written
    finally:
        molecule.delete(molid)
    timing["total_s"] = time.perf_counter() - started
    summary["timing"] = timing
    return summary


def collect(out_dir: Path, kind: str, replicas=REPLICAS) -> dict[int, dict]:
    """Per-replica results of every replica: ``kind`` is ``"seeds"`` or a variant. A missing replica
    is an error, since the distributions are normalized over all replicas."""
    files = {r: seed_file(out_dir, r) if kind == "seeds" else replica_index_file(out_dir, r, kind)
             for r in replicas}
    missing = [r for r, path in files.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{kind}: results missing for {len(missing)} of {len(files)} replicas "
                                f"(first: {missing[:5]}) under {out_dir}")
    return {r: read_json(path) for r, path in files.items()}


def write_distributions(out_dir: Path = SEEDED_DIR, replicas=REPLICAS, variant: str = "clean") -> list[Path]:
    """Write, from the per-replica results of all ``replicas``, the seed index files
    (``<pair>_15A.index``, ``cluster<n>_15A.index``) and the block distributions of the seeds
    (``<pair>_15A_acc*.csv``, ``cluster<n>_15A_acc*.csv``) and of the expanded clusters of
    ``variant`` (``cluster<n>p_15A_acc*.csv``; the deposited folder held the ``statistics``
    variant), in the layout of the deposited folder. Returns the written files."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    out_dir = Path(out_dir)
    written = []
    seeds = collect(out_dir, "seeds", replicas)
    for name in list(SEED_PAIRS) + list(CLUSTERS):
        indices = {str(r): seeds[r][name] for r in replicas}
        write_json(out_dir / f"{name}_15A.index", indices)
        write_block_csvs(out_dir, name, indices, replicas)
        written += [out_dir / f"{name}_15A{suffix}" for suffix in (".index", "_acc.csv", "_acc_normalized.csv")]
    expanded = collect(out_dir, variant, replicas)
    for name in CLUSTERS:
        write_block_csvs(out_dir, f"{name}p", {str(r): expanded[r][name] for r in replicas}, replicas)
        written += [out_dir / f"{name}p_15A{suffix}" for suffix in ("_acc.csv", "_acc_normalized.csv")]
    return written
