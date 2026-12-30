"""Read the clustering results of synchronized ensemble run folders.

A run folder (``<collection>/protein_tae_<run_id>/``) holds the outputs of
``scripts/residue_token/frame_embedding_clustering_biowulf.sh``: the broad
selection under the current policy, the ten-seed (robust) selection, their
assignment tables and stability labels, and, after a policy rescan, the
preserved earlier results in ``<prefix>_clustering_results.pre-rescan-*.tar.gz``.
These readers validate the invariants the reports rely on and raise
``ValueError`` when an artifact is missing, inconsistent, or ambiguous.
"""

from __future__ import annotations

import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ai_arr.clustering.metrics import meets_resolution_floors

FINAL_BASAL_RUN_ID = "20261003_002256"
FINAL_ACTIVE_RUN_ID = "20260921_150336"

CONFIGURATION_COLUMNS = ("umap_dim", "umap_n_neighbors", "umap_min_dist", "umap_metric",
                         "hdbscan_min_cluster_size", "hdbscan_min_samples", "hdbscan_metric")


@dataclass(frozen=True)
class Run:
    epochs: int
    mask: float
    label: str  # the mask as reported, for example "0.7 A"
    run_id: str
    collection: Path  # the synchronized folder holding the run
    legacy: bool = False  # a single deposited model, not a current-protocol ensemble

    @property
    def prefix(self) -> str:
        return f"protein_tae_{self.run_id}"

    @property
    def folder(self) -> Path:
        return self.collection / self.prefix

    def path(self, suffix: str) -> Path:
        """The run artifact ``<prefix>_<suffix>``."""
        return self.folder / f"{self.prefix}_{suffix}"


def _capped_results_archive(run: Run) -> Path:
    """The run's preserved capped results archive."""
    archives = sorted(run.folder.glob(f"{run.prefix}_clustering_results.pre-rescan-*.tar.gz"))
    if len(archives) != 1:
        raise ValueError(f"{run.prefix}: expected one preserved capped result archive")
    return archives[0]


def _capped_grid(run: Run, archive: tarfile.TarFile) -> dict:
    grid = json.load(archive.extractfile(f"{run.prefix}_umap_hdbscan_full_params.json"))
    # Archives written before the policy was recorded hold capped results.
    if grid.get("_selection_policy", "cluster-cap") != "cluster-cap":
        raise ValueError(f"{run.prefix}: the preserved results are not from the capped policy")
    return grid


def capped_selection(run: Run) -> pd.Series | None:
    """The capped broad selection, preserved in the run's pre-rescan results archive,
    or ``None`` when no configuration was eligible."""
    best = f"{run.prefix}_umap_hdbscan_best_params.csv"
    with tarfile.open(_capped_results_archive(run), "r:gz") as archive:
        status = _capped_grid(run, archive).get("_boundary_expansion", {}).get("status")
        if status == "no_eligible":
            if best in archive.getnames():
                raise ValueError(f"{run.prefix}: no_eligible capped search has a best-parameter table")
            return None
        return pd.read_csv(io.BytesIO(archive.extractfile(best).read())).iloc[0]


def lowest_capped_noise(run: Run) -> float:
    """Smallest noise fraction among configurations a no-eligible capped search considered."""
    with tarfile.open(_capped_results_archive(run), "r:gz") as archive:
        expansion = _capped_grid(run, archive).get("_boundary_expansion", {})
    if expansion.get("status") != "no_eligible":
        raise ValueError(f"{run.prefix}: the capped search has an eligible configuration")
    return float(expansion["no_eligible_configuration"]["min_noise_ratio"])


def lowest_capped_scan_noise(run: Run, n_frames: int) -> float:
    """Smallest noise fraction among the capped scan's configurations within the cluster-count
    limit (``CLUSTER_CAP_POLICY.max_clusters``) with a UMAP dimension of at least 3, from the full
    scan table preserved in the capped results archive (the counterpart of ``lowest_floor_noise``)."""
    from ai_arr.clustering.metrics import CLUSTER_CAP_POLICY

    name = f"{run.prefix}_umap_hdbscan_full_params.csv"
    with tarfile.open(_capped_results_archive(run), "r:gz") as archive:
        _capped_grid(run, archive)
        table = pd.read_csv(io.BytesIO(archive.extractfile(name).read()))
    considered = table[(table.umap_dim >= 3) & (table.n_clusters <= CLUSTER_CAP_POLICY.max_clusters)]
    return float(considered.n_noise.min()) / n_frames


def capped_robust_selection(run: Run) -> pd.Series | None:
    """The capped robust selection, preserved in the pre-rescan results archive."""
    name = f"{run.prefix}_umap_hdbscan_robust_best_params.csv"
    with tarfile.open(_capped_results_archive(run), "r:gz") as archive:
        if name not in archive.getnames():
            return None
        return pd.read_csv(io.BytesIO(archive.extractfile(name).read())).iloc[0]


def search_grid(run: Run) -> dict:
    """The run's current full-parameter grid document."""
    return json.loads(run.path("umap_hdbscan_full_params.json").read_text())


def floor_selection(run: Run) -> pd.Series | None:
    """The floor broad selection, or ``None`` when no configuration is eligible."""
    status = search_grid(run).get("_boundary_expansion", {}).get("status")
    best = run.path("umap_hdbscan_best_params.csv")
    if status == "no_eligible":
        if best.exists():
            raise ValueError(f"{run.prefix}: no_eligible run still has a best-parameter table")
        return None
    return pd.read_csv(best).iloc[0]


def lowest_floor_noise(run: Run, n_frames: int) -> float:
    """Smallest noise fraction among configurations ranking considers under the floors."""
    table = pd.read_csv(run.path("umap_hdbscan_full_params.csv"))
    floors = np.array([
        meets_resolution_floors(size, samples)
        for size, samples in zip(table.hdbscan_min_cluster_size, table.hdbscan_min_samples)
    ])
    considered = table[(table.umap_dim >= 3).to_numpy() & floors]
    return float(considered.n_noise.min()) / n_frames


def floor_robust_selection(run: Run) -> pd.Series | None:
    """The floor robust selection, or ``None`` when the run has none."""
    path = run.path("umap_hdbscan_robust_best_params.csv")
    return pd.read_csv(path).iloc[0] if path.exists() else None


def labels_and_ranks(run: Run, table: str = "umap_cluster_assignments.csv") -> tuple[np.ndarray, np.ndarray]:
    """HDBSCAN labels of an assignment table and their size ranks (0 for the
    largest cluster, -1 for noise), checked to correspond one to one."""
    return assignment_labels_and_ranks(run.path(table))


def assignment_labels_and_ranks(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """``labels_and_ranks`` of the assignment table at ``path``, for a run folder that is not
    registered (on Biowulf, ``analysis/temp_models/<prefix>/``)."""
    frame = pd.read_csv(path, usecols=["HDBSCAN", "HDBSCAN_rank"])
    labels, ranks = frame["HDBSCAN"].to_numpy(), frame["HDBSCAN_rank"].to_numpy()
    pairs = np.unique(np.column_stack([labels, ranks]), axis=0)
    if (len(np.unique(pairs[:, 0])) != len(pairs) or len(np.unique(pairs[:, 1])) != len(pairs)
            or ((pairs[:, 0] < 0) != (pairs[:, 1] < 0)).any()):
        raise ValueError(f"{Path(path).name}: HDBSCAN labels and ranks are not one-to-one")
    return labels, ranks


def robust_partition(run: Run) -> tuple[np.ndarray, np.ndarray]:
    """HDBSCAN labels of the floor robust selection's reported (representative) partition
    and their size ranks (0 for the largest cluster, -1 for noise)."""
    return labels_and_ranks(run, "umap_robust_cluster_assignments.csv")


def _stored_seed_labels(run: Run, candidate_id: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(run.path("umap_hdbscan_stability_labels.npz")) as stored:
        rows = stored["candidate_ids"] == candidate_id
        return stored["seeds"][rows].copy(), stored["labels"][rows].copy()


def robust_seed_partitions(run: Run) -> tuple[np.ndarray, np.ndarray]:
    """Labels of the floor robust-selected configuration's passing seeds: (seeds, labels)."""
    selected = floor_robust_selection(run)
    if selected is None:
        raise ValueError(f"{run.prefix}: no floor robust selection")
    seeds, labels = _stored_seed_labels(run, int(selected.candidate_id))
    if len(seeds) != int(selected.pass_count):
        raise ValueError(f"{run.prefix}: expected {int(selected.pass_count)} passing seeds, "
                         f"found {len(seeds)}")
    return seeds, labels


def configuration_seed_partitions(run: Run, configuration: pd.Series, required_passes: int,
                                  reference_seed: int, reference_labels: np.ndarray,
                                  ) -> tuple[np.ndarray, np.ndarray]:
    """Labels of every passing UMAP seed of one shortlisted configuration: (seeds, labels).

    The configuration's repeated-seed runs are stored with the robust-selection
    shortlist. It must be exactly one shortlisted candidate passing in
    ``required_passes`` seeds, and its ``reference_seed`` labels must equal
    ``reference_labels`` (the partition reported for that seed).
    """
    runs = pd.read_csv(run.path("umap_hdbscan_stability_runs.csv"))
    match = np.ones(len(runs), dtype=bool)
    for column in CONFIGURATION_COLUMNS:
        if runs[column].dtype.kind == "f":
            match &= np.isclose(runs[column], float(configuration[column]))
        else:
            match &= (runs[column] == configuration[column]).to_numpy()
    candidates = runs.loc[match, "candidate_id"].unique()
    if len(candidates) != 1:
        raise ValueError(f"{run.prefix}: the configuration is not one shortlisted candidate")
    passing = runs[match & (runs["passed"] == 1)]
    if len(passing) != required_passes:
        raise ValueError(f"{run.prefix}: the configuration passes in {len(passing)} seeds, "
                         f"expected {required_passes}")
    seeds, labels = _stored_seed_labels(run, int(candidates[0]))
    if sorted(seeds) != sorted(passing["seed"]):
        raise ValueError(f"{run.prefix}: stored labels do not match the passing seeds")
    reference = np.flatnonzero(seeds == reference_seed)
    if len(reference) != 1 or not np.array_equal(labels[reference[0]], reference_labels):
        raise ValueError(f"{run.prefix}: the seed-{reference_seed} labels are not the reported partition")
    return seeds, labels


def aligned_reference_ranks(run: Run, reference_assignments: Path) -> np.ndarray:
    """Cluster ranks (-1 for noise) of another partition's assignment table,
    checked to list the run's frames in the same order."""
    reference = pd.read_csv(reference_assignments, usecols=["HDBSCAN_rank", "traj", "frame"])
    frames = pd.read_csv(run.path("umap_cluster_assignments.csv"), usecols=["traj", "frame"])
    if (len(reference) != len(frames)
            or not (reference[["traj", "frame"]].to_numpy() == frames.to_numpy()).all()):
        raise ValueError(f"{run.prefix}: frames are not aligned with {reference_assignments.name}")
    return reference["HDBSCAN_rank"].to_numpy()


def best_match_jaccard(members: np.ndarray, labels: np.ndarray) -> float:
    """Best Jaccard index between the frame set ``members`` and any cluster of ``labels``."""
    hit = labels[members & (labels >= 0)]
    if hit.size == 0:
        return 0.0
    ids, overlap = np.unique(hit, return_counts=True)
    sizes = np.bincount(labels[labels >= 0])[ids]
    return float((overlap / (members.sum() + sizes - overlap)).max())
