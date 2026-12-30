"""Cluster statistics and overlap-table artifacts."""

import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# Downstream structural analysis examines the largest HDBSCAN clusters that
# together cover more than this share of clustered (non-noise) frames.
ANALYZED_CLUSTER_COVERAGE = 0.3
# The structural analyses (cluster DCDs, RMSD and key-distance figures) round
# the analyzed-cluster count up to a multiple of this; the stability report
# counts are not rounded.
ANALYZED_CLUSTER_ROUNDING = 5
# A reference cluster is reproduced when its best frame-set match reaches this Jaccard index.
REPRODUCED_JACCARD = 0.5
_REPLICA_SIZE_COLUMNS = r"^traj_\d+_size$"


def read_hdbscan_cluster_statistics(run_folder: Path) -> pd.DataFrame:
    """Read the run's HDBSCAN statistics CSV, indexed by cluster size rank."""
    folder = Path(run_folder) / "cluster_stats"
    paths = sorted(folder.glob("*_hdbscan_cluster_statistics.csv"))
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one HDBSCAN cluster statistics CSV in {folder}, found {len(paths)}")
    table = pd.read_csv(paths[0]).set_index("rank_id")
    if not table.index.is_unique:
        raise ValueError(f"Duplicate HDBSCAN cluster ranks in {paths[0]}")
    replica_sizes = table.filter(regex=_REPLICA_SIZE_COLUMNS)
    if "size" in table and not replica_sizes.empty:
        inconsistent = replica_sizes.sum(axis=1, skipna=False).ne(table["size"])
        if inconsistent.any():
            rank = inconsistent.index[inconsistent][0]
            raise ValueError(f"Cluster rank {rank} has inconsistent total and per-replica frame counts in {paths[0]}")
    return table


def replica_counts(run_folder: Path, cluster: int) -> dict[int, int]:
    """Read the frame counts by replica for one cluster size rank."""
    table = read_hdbscan_cluster_statistics(run_folder)
    if cluster not in table.index:
        raise ValueError(f"No HDBSCAN cluster rank {cluster} in {run_folder}/cluster_stats")
    row = table.loc[cluster].filter(regex=_REPLICA_SIZE_COLUMNS)
    return {int(column[5:-5]): int(count) for column, count in row.items()}


def calculate_cluster_statistics(labels_dict, metadata, method='HDBSCAN'):
    """
    Calculate detailed statistics for each cluster.
    Args:
        labels_dict: Dictionary containing cluster labels
        metadata: List of metadata dictionaries
        method: Clustering method ('HDBSCAN' or 'KMeans')
    Returns:
        List of dictionaries containing cluster statistics
    """
    if len(labels_dict[method]) != len(metadata):
        raise ValueError("Length mismatch between labels and metadata.")

    # Group frames by cluster and trajectory
    cluster_stats = defaultdict(lambda: defaultdict(int))
    trajs = [meta['traj'] for meta in metadata]
    total_frames = 0

    for idx, label in enumerate(labels_dict[method]):
        if method == 'HDBSCAN' and label == -1:  # Skip noise points
            continue
        traj = trajs[idx]
        cluster_stats[label]['size'] += 1
        cluster_stats[label][f'traj_{traj}'] += 1
        total_frames += 1

    # Convert to list of dicts with computed statistics
    result = []
    for label, stats in cluster_stats.items():
        cluster_dict = {
            'cluster_id': label,
            'size': stats['size'],  # Already an integer from defaultdict(int)
            'ratio': stats['size'] / total_frames
        }
        # Add per-trajectory statistics
        traj_keys = sorted([k for k in stats.keys() if k.startswith('traj_')])
        for traj_key in traj_keys:
            traj_count = stats[traj_key]  # Already an integer from defaultdict(int)
            cluster_dict[f'{traj_key}_size'] = traj_count
            cluster_dict[f'{traj_key}_ratio'] = traj_count / stats['size'] if stats['size'] > 0 else 0
        result.append(cluster_dict)

    # Sort by size descending, then by cluster_id ascending for stability
    return sorted(result, key=lambda x: (-x['size'], x['cluster_id']))


def analyzed_cluster_count(cluster_stats, coverage=ANALYZED_CLUSTER_COVERAGE, round_up_to=1):
    """Return how many of the largest clusters downstream analysis examines.

    ``cluster_stats`` must be ordered by descending size, as returned by
    ``calculate_cluster_statistics``. Clusters are included until their
    cumulative share of clustered frames exceeds ``coverage``; the count is
    then rounded up to a multiple of ``round_up_to`` (at most every cluster).
    """
    if not cluster_stats:
        raise ValueError("HDBSCAN produced no non-noise clusters to analyze")
    if not isinstance(round_up_to, int) or isinstance(round_up_to, bool) or round_up_to < 1:
        raise ValueError(f"round_up_to must be a positive integer; got {round_up_to!r}")
    cumulative_ratio = 0.0
    count = len(cluster_stats)
    for index, statistics in enumerate(cluster_stats, start=1):
        cumulative_ratio += float(statistics["ratio"])
        if cumulative_ratio > coverage:
            count = index
            break
    return min(-(-count // round_up_to) * round_up_to, len(cluster_stats))


def export_clusters_statistics(
        labels_dict,
        metadata,
        method,
        model_path_prefix,
        stats=None,
):
    """
    Export cluster statistics to CSV file.
    Args:
        labels_dict: Dictionary containing cluster labels
        metadata: List of metadata dictionaries
        method: Clustering method ('HDBSCAN' or 'KMeans')
        model_path_prefix: Path prefix for output file
        stats: Optional statistics previously returned by
            calculate_cluster_statistics. When omitted, statistics are
            calculated from labels and metadata.
    """
    if stats is None:
        stats = calculate_cluster_statistics(labels_dict, metadata, method)
    df = pd.DataFrame(stats)

    if not df.empty:
        # Add rank_id at the beginning, starting from 0
        df.insert(0, 'rank_id', range(len(df)))

        size_cols = [c for c in df.columns if c.endswith('_size')]
        ratio_cols = [c for c in df.columns if c.endswith('_ratio')]

        if 'size' in df.columns:
            size_cols.append('size')
        if 'ratio' in df.columns:
            ratio_cols.append('ratio')

        # integers for *_size (and size)
        if size_cols:
            df[size_cols] = df[size_cols].fillna(0).astype('int64')

        # exactly 4 decimals (as text) for *_ratio
        if ratio_cols:
            df[ratio_cols] = df[ratio_cols].fillna(0.0)
            for column in ratio_cols:
                df[column] = df[column].map(lambda x: f"{float(x):.4f}")

        if 'cluster_id' in df.columns:
            df['cluster_id'] = df['cluster_id'].astype('int64')

    out_csv = f"{model_path_prefix}_{method.lower()}_cluster_statistics.csv"
    df.to_csv(out_csv, index=False)
    logging.info(f"Exported {method} cluster statistics to {out_csv}")
    return stats


def _get_cluster_traj_mapping(labels_dict, metadata, method='HDBSCAN'):
    """
    Helper function to map cluster labels to sets of unique traj IDs.
    Args:
        labels_dict: Dictionary containing cluster labels and SessionGroups.
        metadata: List of metadata dictionaries.
        method: Clustering method ('HDBSCAN' or 'KMeans').
    Returns:
        One dictionary mapping clusters to traj IDs.
    """
    cluster_traj_mapping = defaultdict(set)
    cluster_session_mapping = defaultdict(set)
    trajs = [meta['traj'] for meta in metadata]

    if len(labels_dict[method]) != len(trajs):
        raise ValueError("Length mismatch between labels and metadata.")

    for idx, cluster_label in enumerate(labels_dict[method]):
        if method == 'HDBSCAN' and cluster_label == -1:  # Ignore noise points for HDBSCAN
            continue
        cluster_traj_mapping[cluster_label].add(trajs[idx])
    return cluster_traj_mapping


def calculate_cluster_overlap_matrix(
        labels_dict,
        metadata,
        top_n=10,
        normalize_by='HDBSCAN',
        stats_by_method=None,
):
    """
    Calculate an n by n matrix of the overlap between HDBSCAN (H) and KMeans (K) clusters.

    If normalize_by == 'HDBSCAN', each pixel (i, j) is |H_i ∩ K_j| / |H_i|.
    If normalize_by == 'KMeans', each pixel (i, j) is |H_i ∩ K_j| / |K_j|.

    Args:
        labels_dict: dict like {"HDBSCAN": np.ndarray(...), "KMeans": np.ndarray(...)}
        metadata: list of metadata dictionaries (needed for consistent cluster sorting)
        top_n: Number of largest clusters to compare for each method
        normalize_by: Method to normalize by ('HDBSCAN' or 'KMeans')
        stats_by_method: Optional mapping containing precomputed, sorted
            statistics for HDBSCAN and KMeans.

    Returns:
        overlap_matrix: np.ndarray
        h_rank_labels: list of str
        k_rank_labels: list of str
    """

    h_labels = np.asarray(labels_dict["HDBSCAN"])
    k_labels = np.asarray(labels_dict["KMeans"])

    if h_labels.shape != k_labels.shape:
        raise ValueError("HDBSCAN and KMeans label arrays must have the same shape.")

    # Get top n clusters using consistent sorting from calculate_cluster_statistics.
    if stats_by_method is None:
        stats_by_method = {
            method: calculate_cluster_statistics(labels_dict, metadata, method=method)
            for method in ('HDBSCAN', 'KMeans')
        }
    else:
        missing_methods = {
            method for method in ('HDBSCAN', 'KMeans')
            if method not in stats_by_method
        }
        if missing_methods:
            raise ValueError(
                "Precomputed statistics are missing methods: "
                + ", ".join(sorted(missing_methods))
            )

    h_stats = stats_by_method['HDBSCAN']
    h_top_labels = [row['cluster_id'] for row in h_stats[:min(top_n, len(h_stats))]]
    h_rank_labels = [f"H{lbl}|{i}" for i, lbl in enumerate(h_top_labels)]

    k_stats = stats_by_method['KMeans']
    k_top_labels = [row['cluster_id'] for row in k_stats[:min(top_n, len(k_stats))]]
    k_rank_labels = [f"K{lbl}|{i}" for i, lbl in enumerate(k_top_labels)]

    n_h = len(h_top_labels)
    n_k = len(k_top_labels)
    overlap_matrix = np.zeros((n_h, n_k))

    for i, h_lbl in enumerate(h_top_labels):
        h_mask = (h_labels == h_lbl)
        h_size = np.sum(h_mask)
        for j, k_lbl in enumerate(k_top_labels):
            k_mask = (k_labels == k_lbl)
            k_size = np.sum(k_mask)
            overlap = np.sum(h_mask & k_mask)

            if normalize_by == 'HDBSCAN':
                overlap_matrix[i, j] = overlap / h_size if h_size > 0 else 0
            elif normalize_by == 'KMeans':
                overlap_matrix[i, j] = overlap / k_size if k_size > 0 else 0
            else:
                raise ValueError("normalize_by must be either 'HDBSCAN' or 'KMeans'")

    return overlap_matrix, h_rank_labels, k_rank_labels


def export_cluster_overlap_matrix(
        labels_dict,
        metadata,
        model_path_prefix,
        top_n=10,
        normalize_by='HDBSCAN',
        stats_by_method=None,
):
    """
    Calculate an n by n matrix of the overlap between HDBSCAN (H) and KMeans (K) clusters
    and export to CSV.

    Args:
        labels_dict: dict like {"HDBSCAN": np.ndarray(...), "KMeans": np.ndarray(...)}
        metadata: list of metadata dictionaries (needed for consistent cluster sorting)
        model_path_prefix: Path prefix for output file
        top_n: Number of largest clusters to compare for each method
        normalize_by: Method to normalize by ('HDBSCAN' or 'KMeans')
        stats_by_method: Optional mapping containing precomputed, sorted
            statistics for HDBSCAN and KMeans.
    """
    overlap_matrix, h_rank_labels, k_rank_labels = calculate_cluster_overlap_matrix(
        labels_dict,
        metadata,
        top_n=top_n,
        normalize_by=normalize_by,
        stats_by_method=stats_by_method,
    )

    if normalize_by == 'HDBSCAN':
        suffix = "overlap_matrix_norm_h"
    else:
        suffix = "overlap_matrix_norm_k"

    # Export to CSV
    df_overlap = pd.DataFrame(overlap_matrix,
                              index=h_rank_labels,
                              columns=k_rank_labels)
    csv_path = f"{model_path_prefix}_{suffix}.csv"
    df_overlap.to_csv(csv_path, float_format='%.3f')
    logging.info(f"Saved cluster overlap matrix data to {csv_path}")
