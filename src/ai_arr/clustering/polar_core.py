"""Polar-core disruption of the basal clusters: per-frame R393-aspartate distances, their
aggregation per HDBSCAN cluster, the Figure S8 groups, and structural example identities.

Per-frame distances. For every clustered frame (HDBSCAN rank 0 or more) of a run, the
shortest distance from the R393 guanidinium nitrogens (NE, NH1, NH2) to the carboxylate
oxygens (OD1, OD2) of each of the two polar-core aspartates, read from the sorted
trajectories that the clustering used (``ai_arr.config.dynamic_config`` with the run's
``real_target``; residues from ``ai_arr.config.polar_core_residues``: beta-arrestin 1 D26 and
D297 in ``basal_arr2_hmr``, beta-arrestin 2 D27 and D298 in ``basal_arr3_hmr``).
``scripts/residue_token/compute_polar_core_distances.py`` writes them into the run folder as
``<prefix>_polar_core_frame_distances.csv`` (``FRAME_DISTANCES_SUFFIX``), so that a run whose
trajectories exist only on Biowulf is aggregated locally from the synchronized file.

Per-cluster table (``cluster_table``, written by
``scripts/analysis/<collection>/polar_core_clusters.py`` as
``docs/<collection>/data/polar_core_clusters.csv``). A salt bridge is a distance below
``BRIDGE_CUTOFF``; the polar core is disrupted in a frame when R393 bonds to neither
aspartate, and intact when it bonds to both. For every cluster: its size, the disrupted and
intact fractions, the fractions without each bridge, the median distances, and the
middle-segment RMSDs of Figures 4 and S9 (tail-tail and main-body-tail).

Column names. Distance columns name each aspartate by its residue number in the target's own
numbering (``distance_columns``): ``d26`` and ``d297`` for beta-arrestin 1, ``d27`` and
``d298`` for beta-arrestin 2, in the per-frame file and in the cluster table
(``no_d27_fraction``, ``median_d27_A``, ...). Generic names (``d_asp1``) were rejected: the
target numbering keeps the published beta-arrestin 1 table, which Figures 5 and S8 read,
unchanged, and keeps the residue a column refers to readable in each table. Code that reads
both collections takes the names from ``distance_columns(target)``, as ``end_representatives``
does.

Decisions about the groups and representatives (with the user, October 7, 2026;
structural examples updated November 1):

- Excluded: b317, whose middle segment is fully dissociated from the N-domain groove
  (the largest middle-segment main-body-tail RMSD, 12.3 A), and b422, which holds two
  states (the middle segment near the groove in 25 frames of walker 92, partly
  dissociated in 10 frames of walker 180; the largest middle-segment tail-tail RMSD, 4.4 A). They
  are outliers of a different kind. The Figure S8 legend explains the exclusions. The archived
  Figure X2 shows b317. The walker movies follow walker 180.
- Groups: four, cut at the mean of the disrupted fraction over the clusters and
  one standard deviation either side of it. The cut points depend only on the
  disrupted fractions, not on the RMSDs, so they cannot be tuned to the result.
- Test: Spearman's rank correlation between the disrupted fraction and each
  segment's main-body-tail RMSD over the clusters, which needs no groups; the
  groups only draw the box plots.
- Figure 5C now shows b266 and b70, chosen by contact state
  and complete-frame structural inspection independently of Figure S8 groups;
  Figure S8 has no highlighted examples. The previous median-window rule is
  retained in ``end_representatives`` for historical comparisons, not current
  example selection. Under that earlier rule, Figure 5C showed two ends:
  (four typical clusters, one per group, differed by about 2 A in R393 and
  looked alike). Each end is a cluster of the first or last group whose
  middle-segment and distal-I main-body-tail RMSDs both lie between the 30th and
  70th percentiles of its group (within 20 percentage points of the median; at
  10-15 points the first group has no cluster in which both bridges are often
  present). Among these, the intact end has the largest share of frames with
  both R393 bridges (to D26 and D297) present, and the disrupted end the largest
  share with both absent, then the farthest R393 from both aspartates; cluster
  size decides only ties.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ai_arr.clustering.run_results import FINAL_BASAL_RUN_ID
from ai_arr.config import DynamicConfig, plot_dir, polar_core_residues, target_basal_arr2_hmr
from ai_arr.model_paths import resolve_run_directory
from ai_arr.utils.cpus import available_cpus

EXCLUDED = {317: "middle segment fully dissociated", 422: "middle segment partly dissociated"}  # the user,
# October 10, 2026
BRIDGE_CUTOFF = 4.0  # A, R393 guanidinium N to aspartate carboxylate O (as in match_deposited_clusters.py)
END_HALF_WIDTH = 0.20  # percentile window around the group median for the Figure 5C ends
REPRESENTATIVE_SEGMENTS = ("middle", "distalI")
GROUP_LABELS = ("1", "2", "3", "4")
MANUSCRIPT_SEGMENTS = ("proximal", "middle", "distalI", "distalII")
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def reference_basal_run() -> Path:
    """Resolve the submitted basal run in the configured analysis layout."""
    prefix = f"protein_tae_{FINAL_BASAL_RUN_ID}"
    folder = resolve_run_directory(prefix, target_basal_arr2_hmr, plot_root=PROJECT_ROOT / plot_dir,
                                   existing_only=True)
    if folder is None:
        raise FileNotFoundError(f"Reference run {prefix} not found. Pass its run folder explicitly.")
    return folder


def group_cuts(fractions: pd.Series) -> tuple[float, float, float]:
    """Cut points of the four groups: mean - SD, mean, mean + SD of the disrupted fractions
    (population standard deviation)."""
    mean, sd = float(fractions.mean()), float(fractions.std(ddof=0))
    return mean - sd, mean, mean + sd


def assign_groups(fractions: pd.Series, cuts) -> pd.Series:
    """Group label of each cluster (``GROUP_LABELS``, lowest disrupted fraction first)."""
    groups = pd.cut(fractions, [-np.inf, *cuts, np.inf], labels=GROUP_LABELS)
    if groups.isna().any():
        raise ValueError("clusters outside the polar-core groups")
    return groups


def near_median(part: pd.DataFrame, half_width: float, segments=REPRESENTATIVE_SEGMENTS) -> pd.DataFrame:
    """Clusters of ``part`` whose RMSDs of ``segments`` all lie within ``half_width`` of the median in
    percentile (between the ``0.5 - half_width`` and ``0.5 + half_width`` quantiles)."""
    inside = part
    for segment in segments:
        low, high = part[segment].quantile([0.5 - half_width, 0.5 + half_width])
        inside = inside[(inside[segment] >= low) & (inside[segment] <= high)]
    return inside


def end_representatives(table: pd.DataFrame, *, half_width: float = END_HALF_WIDTH,
                        target: str = target_basal_arr2_hmr) -> dict[str, int]:
    """Historical median-window examples (``table`` indexed by cluster, with ``group``,
    ``frames``, ``intact_fraction``, ``disrupted_fraction``, the median distances of ``target``
    (``median_d26_A`` and ``median_d297_A`` for beta-arrestin 1), and the RMSD columns of
    ``REPRESENTATIVE_SEGMENTS``); see the module description for the rule."""
    first, last = GROUP_LABELS[0], GROUP_LABELS[-1]
    intact = near_median(table[table.group == first], half_width)
    disrupted = near_median(table[table.group == last], half_width)
    if intact.empty or disrupted.empty:
        raise ValueError(f"no cluster within {half_width:.0%} of the median in group {first} or {last}")
    medians = [f"median_{column}_A" for column in distance_columns(target)]
    disrupted = disrupted.assign(farthest=disrupted[medians].min(axis=1))
    return {"intact": int(intact.sort_values(["intact_fraction", "frames"], ascending=False).index[0]),
            "disrupted": int(disrupted.sort_values(["disrupted_fraction", "farthest", "frames"],
                                                   ascending=False).index[0])}


def spearman(table: pd.DataFrame, segment: str) -> tuple[float, float]:
    """Spearman's rho and p between the disrupted fraction and the segment's RMSD."""
    result = spearmanr(table.disrupted_fraction, table[segment])
    return float(result.correlation), float(result.pvalue)


def grouped_rmsds(core: pd.DataFrame, rmsd: pd.DataFrame, *,
                  excluded=()) -> tuple[pd.DataFrame, tuple[float, float, float]]:
    """Join the per-cluster tables and apply the Figure S8 grouping.

    The submitted group cut points and rank correlations use the disrupted
    fractions saved to three decimal places.
    """
    if not core.index.is_unique or not rmsd.index.is_unique or set(core.index) != set(rmsd.index):
        raise ValueError("clusters differ between the RMSD and polar-core tables")
    data = core.join(rmsd).drop(index=list(excluded))
    data["disrupted_fraction"] = data.disrupted_fraction.map(lambda value: float(f"{value:.3f}"))
    cuts = group_cuts(data.disrupted_fraction)
    data["group"] = assign_groups(data.disrupted_fraction, cuts)
    return data, cuts



FRAME_DISTANCES_SUFFIX = "polar_core_frame_distances.csv"  # <prefix>_<suffix> in the run folder
KEYS = ["traj", "frame"]


def distance_columns(target: str) -> tuple[str, str]:
    """Per-frame distance columns of a target: ``d<aspartate>`` in the target's numbering."""
    if target not in polar_core_residues:
        raise ValueError(f"no polar-core residues for target {target!r} (ai_arr.config.polar_core_residues)")
    _, aspartates = polar_core_residues[target]
    return tuple(f"d{resid}" for resid in aspartates)


def clustered_frames(assignments_path: Path) -> pd.DataFrame:
    """``traj``, ``frame``, and HDBSCAN ``rank`` of the clustered frames (rank 0 or more) of an
    assignment table, in table order."""
    from ai_arr.clustering.run_results import assignment_labels_and_ranks

    _, ranks = assignment_labels_and_ranks(assignments_path)
    assignments = pd.read_csv(assignments_path, usecols=KEYS)
    assignments["rank"] = ranks
    return assignments[assignments["rank"] >= 0]


def replica_distances(pdb_path, dcd_path, replica: int, frames, arginine: int, aspartates) -> pd.DataFrame:
    """Shortest R``arginine`` NE/NH1/NH2 to D``aspartate`` OD1/OD2 distance (A) of each of the given
    frames of one sorted trajectory (0-based frame indices), with ``traj`` = ``replica``; the frames
    from the first to the last requested one are loaded, and a trajectory that holds fewer is an
    error."""
    from vmd import atomsel, molecule, vmdnumpy

    frames = np.asarray(frames)
    first, last = int(frames.min()), int(frames.max())
    molid = molecule.load("pdb", str(pdb_path))
    try:
        molecule.read(molid, "dcd", str(dcd_path), first=first, last=last, stride=1, waitfor=-1)
        if molecule.numframes(molid) - 1 != last - first + 1:
            raise ValueError(f"{dcd_path}: loaded {molecule.numframes(molid) - 1} frames, expected {last - first + 1}")

        def indices(selection, count):
            atoms = atomsel(f"protein and chain B and {selection}", molid=molid)
            if len(atoms) != count:
                raise ValueError(f"{selection}: expected {count} atoms, found {len(atoms)}")
            return np.array(atoms.index)

        guanidinium = indices(f"resid {arginine} and resname ARG and name NE NH1 NH2", 3)
        carboxylates = {resid: indices(f"resid {resid} and resname ASP and name OD1 OD2", 2) for resid in aspartates}
        rows = []
        for frame in frames:
            xyz = vmdnumpy.timestep(molid, int(frame - first + 1))  # frame 0 is the structure file
            row = {"traj": int(replica), "frame": int(frame)}
            for resid, index in carboxylates.items():
                gap = np.linalg.norm(xyz[guanidinium][:, None, :] - xyz[index][None, :, :], axis=2)
                row[f"d{resid}"] = float(gap.min())
            rows.append(row)
        return pd.DataFrame(rows, columns=[*KEYS, *(f"d{resid}" for resid in aspartates)])
    finally:
        molecule.delete(molid)


def _target_replica_distances(task) -> pd.DataFrame:
    return replica_distances(*task)


def frame_distances(clustered: pd.DataFrame, target: str, *, topology: Path | None = None,
                    trajectory_dir: Path | None = None, workers: int | None = None) -> pd.DataFrame:
    """Per-frame distances (``traj``, ``frame``, ``distance_columns(target)``) of the ``clustered``
    frames (``clustered_frames``), from the target's sorted trajectories, one process per replica
    (at most ``workers``, by default the CPUs available to this process), sorted by replica and
    frame and checked to hold one row per clustered frame."""
    import multiprocessing
    distance_columns(target)
    if workers is not None and workers < 1:
        raise ValueError("workers must be at least one")
    config = DynamicConfig()
    config.real_target = target
    topology = topology if topology is not None else PROJECT_ROOT / config.pdb_path
    trajectory_dir = trajectory_dir if trajectory_dir is not None else Path(config.traj_dir)
    arginine, aspartates = polar_core_residues[target]
    tasks = [(topology, trajectory_dir / f"{target}_rep{rep}_wrapped.dcd", int(rep), group.frame.to_numpy(),
              arginine, aspartates) for rep, group in clustered.groupby("traj")]
    if not tasks:
        raise ValueError("no clustered frames")
    if workers is None:
        workers = available_cpus()
    # VMD crashes in forked workers on Linux; spawn them.
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks))),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        distances = pd.concat(pool.map(_target_replica_distances, tasks), ignore_index=True)
    distances = distances.sort_values(KEYS, ignore_index=True)
    validate_frame_distances(distances, clustered, target)
    return distances


def read_frame_distances(path: Path, target: str) -> pd.DataFrame:
    """The per-frame distance file written by ``scripts/residue_token/compute_polar_core_distances.py``,
    with its floats read back exactly."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no polar-core frame distances: {path}")
    distances = pd.read_csv(path, float_precision="round_trip")
    expected = [*KEYS, *distance_columns(target)]
    if list(distances.columns) != expected:
        raise ValueError(f"{path.name}: columns {list(distances.columns)}, expected {expected} for {target}")
    return distances


def validate_frame_distances(distances: pd.DataFrame, clustered: pd.DataFrame, target: str) -> pd.DataFrame:
    """The ``clustered`` frames (in their order) with their distances, after checking that
    ``distances`` holds exactly one complete row for every clustered frame and no other frame."""
    columns = list(distance_columns(target))
    missing = [c for c in (*KEYS, *columns) if c not in distances.columns]
    if missing:
        raise ValueError(f"polar-core distances lack columns {missing}")
    if distances.duplicated(KEYS).any():
        raise ValueError("polar-core distances repeat frames")
    if len(distances) != len(clustered):
        raise ValueError(f"{len(distances)} frames with polar-core distances, {len(clustered)} clustered frames")
    frames = clustered.merge(distances[[*KEYS, *columns]], on=KEYS, how="left", validate="one_to_one")
    if not np.isfinite(frames[columns]).all().all() or (frames[columns] < 0).any().any():
        raise ValueError("frames have missing or invalid polar-core distances")
    return frames


def cluster_table(frames: pd.DataFrame, target: str, middle: pd.DataFrame) -> pd.DataFrame:
    """Per-cluster polar-core table (see the module description) from the clustered ``frames``
    with their distances (``validate_frame_distances``) and the pooled middle-segment RMSD table
    (``ai_arr.clustering.decoupling.run_pooled``, indexed by cluster)."""
    first, second = distance_columns(target)
    frames = frames.assign(**{f"no_{first}": frames[first] >= BRIDGE_CUTOFF,
                              f"no_{second}": frames[second] >= BRIDGE_CUTOFF})
    frames["disrupted"] = frames[f"no_{first}"] & frames[f"no_{second}"]
    frames["intact"] = ~frames[f"no_{first}"] & ~frames[f"no_{second}"]  # both bridges present
    table = frames.groupby("rank").agg(**{
        "frames": ("rank", "size"), "disrupted_fraction": ("disrupted", "mean"),
        "intact_fraction": ("intact", "mean"),
        f"no_{first}_fraction": (f"no_{first}", "mean"), f"no_{second}_fraction": (f"no_{second}", "mean"),
        f"median_{first}_A": (first, "median"), f"median_{second}_A": (second, "median")}).reset_index()
    table["middle_tail_rmsd_A"] = table["rank"].map(middle.mean_tail_align_A)
    table["middle_body_rmsd_A"] = table["rank"].map(middle.mean_body_align_A)
    if table[["middle_tail_rmsd_A", "middle_body_rmsd_A"]].isna().any().any():
        raise ValueError("clusters without middle-segment RMSDs")
    return table.rename(columns={"rank": "cluster"})


def format_cluster_table(table: pd.DataFrame) -> pd.DataFrame:
    """``cluster_table`` as written: fractions with three decimals, distances and RMSDs with two."""
    out = table.copy()
    for column in out.columns[2:]:
        out[column] = out[column].map(lambda v: f"{v:.3f}" if "fraction" in column else f"{v:.2f}")
    return out


def bridge_state_counts(frames: pd.DataFrame, target: str) -> pd.DataFrame:
    """Exact per-cluster counts of neither, exactly one, and both R393 bridges.

    Input is the validated assigned-frame table, with nonnegative integer ranks.
    The strict distance cutoff is the same as ``cluster_table``. These counts
    describe the two contacts, not occupancy of the rest of the N-domain groove.
    """
    first, second = distance_columns(target)
    required = [*KEYS, "rank", first, second]
    missing = [column for column in required if column not in frames]
    if missing:
        raise ValueError(f"bridge-state frames lack columns {missing}")
    if frames.empty or frames.duplicated(KEYS).any():
        raise ValueError("bridge-state frames must be nonempty and unique")
    ranks = frames["rank"].to_numpy(dtype=float)
    if not np.isfinite(ranks).all() or (ranks < 0).any() or (ranks != np.floor(ranks)).any():
        raise ValueError("bridge-state ranks must be nonnegative integers")
    distances = frames[[first, second]].to_numpy(dtype=float)
    if not np.isfinite(distances).all() or (distances < 0).any():
        raise ValueError("bridge-state distances must be finite and nonnegative")
    present = distances < BRIDGE_CUTOFF
    data = frames.assign(neither=~present.any(axis=1), one=present.sum(axis=1) == 1,
                         both=present.all(axis=1),
                         **{f"{first}_only": present[:, 0] & ~present[:, 1],
                            f"{second}_only": present[:, 1] & ~present[:, 0]})
    return data.groupby("rank").agg(
        frames=("rank", "size"),
        **{f"{state}_frames": (state, "sum")
           for state in ("neither", "one", "both", f"{first}_only", f"{second}_only")}
    ).reset_index().rename(columns={"rank": "cluster"})


def bridge_state_prevalence(counts: pd.DataFrame) -> pd.DataFrame:
    """Frame shares and strict-majority (>50%) cluster counts; mixed is separate.

    ``counts`` is from ``bridge_state_counts`` (or a subset of its clusters).
    Each cluster has equal weight in the cluster share, while every frame has
    equal weight in the frame share. Exactly 50% is not a majority.
    """
    states = ("neither", "one", "both")
    columns = ["frames", *(f"{state}_frames" for state in states)]
    missing = [column for column in ("cluster", *columns) if column not in counts]
    if missing:
        raise ValueError(f"bridge-state counts lack columns {missing}")
    if counts.empty or counts.cluster.duplicated().any():
        raise ValueError("bridge-state counts must have nonempty, unique clusters")
    values = counts[columns].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values < 0).any()
            or (values != np.floor(values)).any() or (values[:, 0] == 0).any()
            or not np.array_equal(values[:, 0], values[:, 1:].sum(axis=1))):
        raise ValueError("bridge-state counts must be complete nonnegative integer counts")
    n_frames, n_clusters = int(counts.frames.sum()), len(counts)
    rows = []
    majority_total = 0
    for state in states:
        n = int(counts[f"{state}_frames"].sum())
        majority = int((2 * counts[f"{state}_frames"] > counts.frames).sum())
        majority_total += majority
        rows.append({"state": state, "frames": n, "frame_fraction": n / n_frames,
                     "majority_clusters": majority, "cluster_fraction": majority / n_clusters,
                     "total_frames": n_frames, "total_clusters": n_clusters})
    mixed = n_clusters - majority_total
    rows.append({"state": "no_majority", "frames": np.nan, "frame_fraction": np.nan,
                 "majority_clusters": mixed, "cluster_fraction": mixed / n_clusters,
                 "total_frames": n_frames, "total_clusters": n_clusters})
    result = pd.DataFrame(rows)
    result["frames"] = result["frames"].astype("Int64")
    return result


def summary(frames: pd.DataFrame, table: pd.DataFrame, target: str) -> str:
    """Disrupted fraction over all clustered frames and the most disrupted clusters."""
    arginine, (aspartate, _) = polar_core_residues[target]
    first, second = distance_columns(target)
    disrupted = ((frames[first] >= BRIDGE_CUTOFF) & (frames[second] >= BRIDGE_CUTOFF)).mean()
    lines = [f"all clustered frames: disrupted {disrupted:.3f}, without R{arginine}-D{aspartate} "
             f"{(frames[first] >= BRIDGE_CUTOFF).mean():.3f}"]
    for minimum in (0, 50, 100):
        part = table[table.frames >= minimum].sort_values("disrupted_fraction", ascending=False).head(8)
        lines += ["", f"most disrupted clusters with at least {minimum} frames:",
                  part.to_string(index=False, float_format=lambda v: f"{v:.2f}")]
    return "\n".join(lines)
