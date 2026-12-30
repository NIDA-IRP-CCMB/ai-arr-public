"""Crevice engagement of frame clusters by the Figure S14 distance criterion.

The deposited Figure S7 classifies clusters by three chain-B C-alpha distances
(374-307 and 375-255 for the proximal segment, 392-244 for the middle segment):
a cluster has the proximal segment up when its mean 374-307 or 375-255
distance is below 22 A, lies closer to the back side when its 374-307 mean is
the smaller of the two, and engages the crevice when the proximal segment is up
and its mean 392-244 distance is below 17 A. Cluster means use the frames of
replicas 41-43, as in the figure. The revised Figure S14 and Figure 6 apply the
same thresholds to each cluster's median distances over all ten replicas
(``classify_clusters(..., statistic="median", replicas=None)``).

The deposited figure was drawn by two clustering-pipeline steps from exported cluster DCDs (pooled
per-replica means), retired on October 17, 2026 (the user); this module is the one calculation of
these distances, from the per-frame distances of every clustered frame.

The revised Figure 6 selects clusters by contacts instead (``select_middle_crevice``: a middle-segment
residue between two crevice loops in at least half of the frames and a placed middle segment), with
the side from the median distances; the 392-244 rule is shown in the revised Figure S14B.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ai_arr.config import target_v2rpp_arr2dp_hmr
from ai_arr.utils.cpus import available_cpus

# Chain-B C-alpha pairs (tail residue, body residue) and their distance columns.
PAIRS = ((374, 307), (375, 255), (392, 244))
DISTANCE_COLUMNS = tuple(f"d_{tail}_{body}" for tail, body in PAIRS)
FRAME_DISTANCE_FORMAT = "%.4f"  # precision of the saved distances used in the submitted cluster analysis
FIGURE_REPLICAS = (41, 42, 43)
PROXIMAL_UP_BELOW = 22.0
MIDDLE_CREVICE_BELOW = 17.0


def clusters_by_size(labels: np.ndarray) -> np.ndarray:
    """Cluster labels (noise excluded) from largest to smallest, ties in label order."""
    ids, sizes = np.unique(labels[labels >= 0], return_counts=True)
    return ids[np.argsort(-sizes, kind="stable")]


def classify_clusters(labels: np.ndarray, distances: pd.DataFrame, clusters: np.ndarray, *,
                      statistic: str = "mean", replicas=FIGURE_REPLICAS) -> pd.DataFrame:
    """Per-cluster distances and the Figure S14 classes of ``clusters``.

    ``distances`` lists the frames of ``labels`` in the same order, with a ``traj`` column and the
    three ``DISTANCE_COLUMNS``. ``statistic`` is "mean" (the deposited Figure S7: means over the
    figure replicas 41-43) or "median" (the revised Figure S14 and Figure 6, decided with the user on
    October 10, 2026: medians over ``replicas=None``, every replica). A median below a threshold
    means that at least half of the cluster's frames are below it. The median rule also reports the
    quartiles (``q25_d_*``, ``q75_d_*``). Columns: ``cluster``, ``<statistic>_d_<tail>_<body>`` for
    each distance, ``proximal_up``, ``back_side``, ``crevice``. Clusters without frames in the chosen
    replicas are omitted.
    """
    if statistic not in ("mean", "median"):
        raise ValueError(f"statistic must be 'mean' or 'median', not {statistic!r}")
    if len(distances) != len(labels):
        raise ValueError(f"{len(distances)} distance rows for {len(labels)} labeled frames")
    chosen = (np.ones(len(distances), dtype=bool) if replicas is None
              else distances.traj.isin(replicas).to_numpy())
    values = [distances[c].to_numpy() for c in DISTANCE_COLUMNS]
    names = [f"{statistic}_{c}" for c in DISTANCE_COLUMNS]
    rows = []
    for cluster in clusters:
        member = (labels == cluster) & chosen
        if not member.any():
            continue
        row = {"cluster": int(cluster)}
        for name, column, value in zip(names, DISTANCE_COLUMNS, values):
            row[name] = float(np.mean(value[member]) if statistic == "mean" else np.median(value[member]))
            if statistic == "median":
                row[f"q25_{column}"], row[f"q75_{column}"] = (float(q) for q in np.percentile(value[member], [25, 75]))
        back, front, mid = (row[name] for name in names)
        up = bool(back < PROXIMAL_UP_BELOW or front < PROXIMAL_UP_BELOW)
        row.update({"proximal_up": up, "back_side": up and bool(back < front),
                    "crevice": up and bool(mid < MIDDLE_CREVICE_BELOW)})
        rows.append(row)
    quartiles = [f"q{q}_{c}" for c in DISTANCE_COLUMNS for q in (25, 75)] if statistic == "median" else []
    return pd.DataFrame(rows, columns=["cluster", *names, *quartiles, "proximal_up", "back_side", "crevice"])


def crevice_clusters(labels: np.ndarray, distances: pd.DataFrame,
                     top: int | None = None) -> tuple[list[int], int]:
    """Crevice clusters among the ``top`` largest clusters (or all), and how many were analyzed."""
    analyzed = clusters_by_size(labels)[:top]
    classes = classify_clusters(labels, distances, analyzed)
    return classes.cluster[classes.crevice].tolist(), len(analyzed)


def proximal_side_population(classes: pd.DataFrame, ranks: np.ndarray) -> pd.DataFrame:
    """Frame-weight the proximal-up classes, validating sizes against assignment ranks.

    A frame inherits its cluster's median-distance class; these are populations
    of the classified clusters, not an independent per-frame side assignment.
    ``classes`` contains the analyzed clusters' ``cluster``, ``size``,
    ``proximal_up`` and ``back_side`` columns, as saved for Figure S14.
    Noise and clusters outside this table do not enter any reported population.
    Fractions use all frames in the proximal-up clusters as their denominator.
    """
    required = {"cluster", "size", "proximal_up", "back_side"}
    missing = required - set(classes.columns)
    if missing:
        raise ValueError(f"missing population columns: {sorted(missing)}")
    ranks = np.asarray(ranks)
    if ranks.ndim != 1 or not np.issubdtype(ranks.dtype, np.integer):
        raise ValueError("assignment ranks must be a one-dimensional integer array")
    if classes.empty:
        raise ValueError("no analyzed clusters in population table")
    for name in ("cluster", "size"):
        if (not pd.api.types.is_integer_dtype(classes[name])
                or (classes[name] < (1 if name == "size" else 0)).any()):
            raise ValueError(f"{name} must contain {'positive' if name == 'size' else 'nonnegative'} integers")
    if classes.cluster.duplicated().any():
        raise ValueError("duplicate cluster rows in population table")
    for name in ("proximal_up", "back_side"):
        if not pd.api.types.is_bool_dtype(classes[name]) or classes[name].isna().any():
            raise ValueError(f"{name} must contain nonmissing booleans")
    if (classes.back_side & ~classes.proximal_up).any():
        raise ValueError("back-side classes must be proximal-up clusters")
    ids, sizes = np.unique(ranks[ranks >= 0], return_counts=True)
    counts = dict(zip(ids, sizes))
    for row in classes.itertuples():
        actual = int(counts.get(row.cluster, 0))
        if row.size != actual:
            raise ValueError(f"cluster {row.cluster}: saved size {row.size}, assignment frames {actual}")
    selected = classes[classes.proximal_up]
    total = int(selected["size"].sum())
    if not total:
        raise ValueError("no frames in proximal-up clusters")
    rows = []
    for side, subset in (("all_proximal_up", selected),
                         ("back", selected[selected.back_side]),
                         ("front", selected[~selected.back_side])):
        frames = int(subset["size"].sum())
        rows.append({"side": side, "clusters": len(subset), "frames": frames,
                     "fraction_of_proximal_up_frames": frames / total})
    return pd.DataFrame(rows)


# ---- contacts of the tail with the crevice loops -------------------------------------------------
# The crevice loops of the deposited Figure 6 surfaces (show_first_surface): finger loop (FL), middle
# loop (ML), and C loop (CL), chain B.
CREVICE_LOOPS = {"FL": (63, 75), "ML": (130, 138), "CL": (242, 246)}
TAIL_RESIDUES = (357, 418)
CONTACT_CUTOFF = 4.5  # A, any heavy atom of a tail residue to any heavy atom of a loop
FOOTPRINT_SHARE = 0.5  # a residue is in a cluster's footprint when it touches a loop in at least this share of frames


def contact_frequencies(dcds, pdb, *, cutoff: float = CONTACT_CUTOFF, min_loops: int = 1,
                        expected_counts: list[int] | None = None) -> tuple[int, np.ndarray]:
    """Share of frames (of the given cluster DCDs together) in which each tail residue
    (``TAIL_RESIDUES``) has a heavy atom within ``cutoff`` of heavy atoms of at least ``min_loops`` of
    the crevice loops (``CREVICE_LOOPS``) in the same frame; with ``min_loops=2`` the residue lies
    between two loops, that is, in the crevice. Returns the frame count and one share per tail residue."""
    from vmd import atomsel, molecule

    if not 1 <= min_loops <= len(CREVICE_LOOPS):
        raise ValueError(f"min_loops must be 1-{len(CREVICE_LOOPS)}")
    first, last = TAIL_RESIDUES
    selections = [f"chain B and resid {first} to {last} and noh and within {cutoff} of "
                  f"(chain B and noh and resid {a} to {b})" for a, b in CREVICE_LOOPS.values()]
    hits, frames = np.zeros(last - first + 1), 0
    dcds = tuple(dcds)
    counts = [None] * len(dcds) if expected_counts is None else expected_counts
    for path, expected in zip(dcds, counts, strict=True):
        molid = molecule.load("pdb", str(pdb))
        try:
            molecule.read(molid, "dcd", str(path), waitfor=-1)
            if expected is not None and molecule.numframes(molid) - 1 != expected:
                raise ValueError(f"{path}: expected {expected} cluster frames, read {molecule.numframes(molid) - 1}")
            for frame in range(1, molecule.numframes(molid)):  # frame 0 is the PDB
                loops_touched = np.zeros(last - first + 1, dtype=int)
                for selection in selections:
                    for residue in set(atomsel(selection, molid=molid, frame=frame).resid):
                        loops_touched[residue - first] += 1
                hits += loops_touched >= min_loops
                frames += 1
        finally:
            molecule.delete(molid)
    if not frames:
        raise ValueError("no frames in the given DCDs")
    return frames, hits / frames


def footprint(shares, *, share: float = FOOTPRINT_SHARE) -> list[int]:
    """Tail residues touching a crevice loop in at least ``share`` of frames."""
    first = TAIL_RESIDUES[0]
    return [first + i for i, value in enumerate(shares) if value >= share]


def contact_median_residue(shares) -> int:
    """The tail residue at which the contacts split in half: the first residue whose cumulative share
    of all contacts (residues weighted by their share of frames) reaches one half."""
    shares = np.asarray(shares, float)
    if shares.sum() == 0:
        raise ValueError("no tail residue touches the crevice loops")
    return int(TAIL_RESIDUES[0] + np.searchsorted(np.cumsum(shares) / shares.sum(), 0.5))


def _cluster_shares(task) -> tuple[int, np.ndarray]:
    from ai_arr.clustering.dcd_layout import cluster_dcds
    from ai_arr.clustering.statistics import replica_counts

    run_folder, cluster, pdb, min_loops = task
    counts = {rep: n for rep, n in replica_counts(run_folder, cluster).items() if n}
    replicas = sorted(counts)
    paths = cluster_dcds(Path(run_folder) / "dcd", cluster, replicas)
    _, shares = contact_frequencies(paths, pdb, min_loops=min_loops,
                                     expected_counts=[counts[replica] for replica in replicas])
    return cluster, shares


def cluster_contact_shares(run_folder, clusters, pdb, *, min_loops: int = 1,
                           workers: int | None = None) -> dict[int, np.ndarray]:
    """``contact_frequencies`` of each cluster over every frame of its DCDs (all replicas of the run
    folder's ``dcd/``, checked against the cluster statistics), one process per core."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    tasks = [(str(run_folder), int(c), str(pdb), min_loops) for c in clusters]
    if not tasks:
        raise ValueError("no clusters selected for crevice contact analysis")
    if workers is not None and workers < 1:
        raise ValueError("workers must be at least one")
    with ProcessPoolExecutor(max_workers=min(workers or available_cpus(), len(tasks)),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        return dict(pool.map(_cluster_shares, tasks))


# ---- the Figure 6 selection ------------------------------------------------------------------------
# Decided with the user on October 10, 2026: a cluster is shown in Figure 6 when, in at least half of
# its frames, a middle-segment residue lies between two crevice loops (``contact_frequencies`` with
# ``min_loops=2``, ``footprint``), and its middle segment is placed (tail-aligned RMSD below 4 A and
# main-body-aligned RMSD below 6 A, ``ai_arr.clustering.crevice_groups.signatures`` with these limits; relaxed
# from 5 A on October 10, 2026, which gives the same clusters). The side is the
# shorter of the two median proximal distances of Figure S14 (back when 374-307 is shorter than 375-255,
# the diagonal of Figure S14C), without the 22 A proximal-up threshold, which the selection does not use.
SIDES = ("back", "front")
MIDDLE_RESIDUES = (388, 399)
MIDDLE_PLACED_TAIL_A = 4.0
MIDDLE_PLACED_BODY_A = 6.0


def select_middle_crevice(classes: pd.DataFrame, shares: dict, middle: tuple[int, int], body_rmsd: pd.Series,
                          tail_rmsd: pd.Series) -> pd.DataFrame:
    """The Figure 6 selection among the clusters of ``classes`` (``classify_clusters`` with the median
    rule). ``shares`` gives each cluster's two-loop contact shares (``min_loops=2``), ``middle`` the
    first and last residue of the middle segment, and ``body_rmsd`` and ``tail_rmsd`` the middle
    segment's pooled RMSDs by cluster. Adds ``between_loops_first`` and ``between_loops_last`` (the
    two-loop footprint; missing when empty), ``middle_between_loops``, ``middle_body_rmsd_A``,
    ``middle_tail_rmsd_A``, ``middle_placed``, ``side`` (``SIDES``: back when the median 374-307 distance
    is shorter than the median 375-255 distance), and ``selected``."""
    clusters = classes.cluster.tolist()
    missing = [c for c in clusters if c not in shares or c not in body_rmsd.index or c not in tail_rmsd.index]
    if missing:
        raise ValueError(f"no contact shares or middle-segment RMSDs for clusters {missing}")
    table = classes.copy()
    prints = [footprint(shares[c]) for c in clusters]
    table["between_loops_first"] = pd.array([p[0] if p else None for p in prints], dtype="Int64")
    table["between_loops_last"] = pd.array([p[-1] if p else None for p in prints], dtype="Int64")
    table["middle_between_loops"] = [any(middle[0] <= r <= middle[1] for r in p) for p in prints]
    table["middle_body_rmsd_A"] = body_rmsd.reindex(clusters).to_numpy()
    table["middle_tail_rmsd_A"] = tail_rmsd.reindex(clusters).to_numpy()
    if table[["middle_body_rmsd_A", "middle_tail_rmsd_A"]].isna().any().any():
        raise ValueError("clusters have missing middle-segment RMSDs")
    table["middle_placed"] = ((table.middle_body_rmsd_A < MIDDLE_PLACED_BODY_A)
                              & (table.middle_tail_rmsd_A < MIDDLE_PLACED_TAIL_A))
    table["side"] = np.where(table.median_d_374_307 < table.median_d_375_255, SIDES[0], SIDES[1])
    table["selected"] = table.middle_between_loops & table.middle_placed
    return table


def middle_crevice_data(
    run, distances: pd.DataFrame, clusters, pdb, *, workers: int | None = None,
) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """``select_middle_crevice`` for ``clusters`` (size ranks) of an active run, with each cluster's
    ``size``: median distances over all replicas (``distances``, the frames of the run's assignment
    table), two-loop contacts over every frame of the clusters' DCDs, and the pooled middle-segment
    RMSDs of the run (``rmsd/``). Returns the cluster table and the two-loop contact shares."""
    from ai_arr.clustering.decoupling import run_pooled
    from ai_arr.clustering.run_results import assignment_labels_and_ranks

    folder = run if isinstance(run, Path) else run.folder
    prefix = folder.name if isinstance(run, Path) else run.prefix
    assignments = folder / f"{prefix}_umap_cluster_assignments.csv"
    _, ranks = assignment_labels_and_ranks(assignments)
    keys = ["traj", "frame"]
    if len(distances) != len(ranks):
        raise ValueError("distance and assignment frame counts differ")
    distances = pd.read_csv(assignments, usecols=keys).merge(distances, on=keys, how="left", validate="one_to_one")
    if not np.isfinite(distances[list(DISTANCE_COLUMNS)]).all().all():
        raise ValueError("missing or nonfinite distances for assigned frames")
    clusters = [int(c) for c in clusters]
    classes = classify_clusters(ranks, distances, np.array(clusters), statistic="median", replicas=None)
    if classes.cluster.tolist() != clusters:
        raise ValueError(f"no distances for clusters {sorted(set(clusters) - set(classes.cluster))}")
    ranges = json.loads((folder / f"{prefix}_cres_ranges.json").read_text())
    first, last = (int(value) for value in ranges["middle"].split(" to "))
    pooled = run_pooled(run, ["middle"], all_clusters=True)["middle"].set_index("cluster")
    shares = cluster_contact_shares(folder, clusters, pdb, min_loops=2, workers=workers)
    table = select_middle_crevice(classes, shares, (first, last), pooled.mean_body_align_A, pooled.mean_tail_align_A)
    table.insert(1, "size", [int((ranks == c).sum()) for c in clusters])
    return table, shares


def middle_crevice_table(run, distances: pd.DataFrame, clusters, pdb, *, workers: int | None = None) -> pd.DataFrame:
    """The middle crevice analysis table for the requested cluster ranks."""
    return middle_crevice_data(run, distances, clusters, pdb, workers=workers)[0]


def frame_distances(assignments: pd.DataFrame, topology: Path, trajectory_dir: Path) -> pd.DataFrame:
    """Compute distances in assignment order, using indices into the sorted DCDs (zero-based)."""
    from vmd import atomsel, molecule, vmdnumpy

    frames = assignments[["traj", "frame"]]
    if frames.empty or frames.duplicated().any() or any(
        not pd.api.types.is_integer_dtype(frames[column]) or (frames[column] < 0).any()
        for column in frames
    ):
        raise ValueError("assignment keys must be unique, nonnegative integer replica and frame indices")
    values = np.empty((len(frames), len(PAIRS)))
    for replica, positions in frames.groupby("traj", sort=True).indices.items():
        wanted = frames.frame.to_numpy()[positions]
        first, last = int(wanted.min()), int(wanted.max())
        path = trajectory_dir / f"{target_v2rpp_arr2dp_hmr}_rep{replica}_wrapped.dcd"
        molid = molecule.load("pdb", str(topology))
        try:
            molecule.read(molid, "dcd", str(path), first=first, last=last, stride=1, waitfor=-1)
            loaded = molecule.numframes(molid) - 1
            if loaded != last - first + 1:
                raise ValueError(f"{path}: loaded {loaded} frames, expected {last - first + 1}")
            indices = {}
            for resid in {r for pair in PAIRS for r in pair}:
                atoms = atomsel(f"protein and chain B and resid {resid} and name CA", molid=molid)
                if len(atoms) != 1:
                    raise ValueError(f"residue {resid}: expected one chain-B C-alpha, found {len(atoms)}")
                indices[resid] = atoms.index[0]
            for position, frame in zip(positions, wanted, strict=True):
                xyz = vmdnumpy.timestep(molid, int(frame - first + 1))
                values[position] = [np.linalg.norm(xyz[indices[a]] - xyz[indices[b]]) for a, b in PAIRS]
        finally:
            molecule.delete(molid)
    if not np.isfinite(values).all():
        raise ValueError("active crevice distances contain nonfinite values")
    return frames.assign(**dict(zip(DISTANCE_COLUMNS, values.T, strict=True)))
