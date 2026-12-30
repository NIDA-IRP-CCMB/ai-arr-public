"""Metrics and eligibility policy for embedding clustering."""

import logging
import time
from dataclasses import dataclass

from hdbscan.validity import validity_index
import numpy as np
from sklearn.metrics import silhouette_score

from ai_arr.clustering.timing import timing_record


min_silhouette = 0.45
min_modified_silhouette = 0.65
min_clusters = 5
max_noise_ratio = 0.15


@dataclass(frozen=True)
class SelectionPolicy:
    """How a clustering search fixes its resolution.

    Configurations outside the policy remain in the full-parameter table but
    are not selected, and boundary expansion never proposes HDBSCAN values below
    the policy's lower bounds.
    """

    name: str
    # Upper limit on the number of clusters; None means no limit.
    max_clusters: int | None
    # Lower bounds on the HDBSCAN resolution parameters.
    min_hdbscan_min_cluster_size: int
    min_hdbscan_min_samples: int


# Default. There is no upper limit on the number of clusters: validity indices
# keep rising toward finer partitions, so the clustering resolution is set by
# the HDBSCAN floors.
FLOORS_POLICY = SelectionPolicy(
    name="floors",
    max_clusters=None,
    min_hdbscan_min_cluster_size=30,
    min_hdbscan_min_samples=25,
)
# The policy used before the floors were adopted: at most 1,250 clusters, with
# boundary expansion allowed to lower min_cluster_size and min_samples to 5.
# Kept so that later models can be compared with the earlier capped searches.
CLUSTER_CAP_POLICY = SelectionPolicy(
    name="cluster-cap",
    max_clusters=1250,
    min_hdbscan_min_cluster_size=5,
    min_hdbscan_min_samples=5,
)
SELECTION_POLICIES = {policy.name: policy for policy in (FLOORS_POLICY, CLUSTER_CAP_POLICY)}
DEFAULT_SELECTION_POLICY = FLOORS_POLICY

_active_policy = DEFAULT_SELECTION_POLICY


def selection_policy(name):
    """Return the named selection policy."""
    try:
        return SELECTION_POLICIES[name]
    except KeyError as error:
        raise ValueError(
            f"Unknown clustering selection policy {name!r}; expected one of "
            f"{', '.join(SELECTION_POLICIES)}"
        ) from error


def activate_selection_policy(name):
    """Set the selection policy of this process and return it.

    Worker processes are spawned, so each pool initializer activates the
    parent's policy explicitly.
    """
    global _active_policy
    _active_policy = selection_policy(name)
    return _active_policy


def active_selection_policy():
    return _active_policy


def meets_resolution_floors(min_cluster_size, min_samples):
    """Return whether an HDBSCAN configuration may be selected.

    An unset ``min_samples`` (None or NaN) takes ``min_cluster_size``, as in
    HDBSCAN.
    """
    if min_samples is None or min_samples != min_samples:
        min_samples = min_cluster_size
    policy = active_selection_policy()
    return (
        min_cluster_size >= policy.min_hdbscan_min_cluster_size
        and min_samples >= policy.min_hdbscan_min_samples
    )


def within_cluster_limit(n_clusters):
    """Return whether a cluster count is within the active policy's limit."""
    max_clusters = active_selection_policy().max_clusters
    return max_clusters is None or n_clusters <= max_clusters


def get_label_gate_status(n_clusters, n_noise, n_points):
    """Return the first cheap selection gate that a labeling fails."""
    if n_clusters < min_clusters:
        return "too_few_clusters"
    if not within_cluster_limit(n_clusters):
        return "too_many_clusters"
    if n_noise >= int(max_noise_ratio * n_points):
        return "too_much_noise"
    return None


def score_hdbscan_labels(
        labels,
        umap_embeddings,
        verbose=False,
        sequential_gates=False,
        timing_task="",
):
    """Score labels, optionally stopping at each grid-search selection gate."""
    labels = np.asarray(labels)
    umap_embeddings = np.asarray(umap_embeddings)
    if len(labels) == 0:
        return {
            "silhouette": None,
            "modified_silhouette": float("nan"),
            "dbcv": None,
            "n_clusters": 0,
            "n_noise": 0,
            "noise_ratio": 0.0,
            "metric_status": "empty",
            "timing_records": [],
        }

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))
    noise_ratio = n_noise / len(labels)
    label_gate_status = get_label_gate_status(
        n_clusters,
        n_noise,
        len(labels),
    )
    metrics = {
        "silhouette": None,
        "modified_silhouette": None,
        "dbcv": None,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_ratio": noise_ratio,
        "metric_status": label_gate_status,
        "timing_records": [],
    }
    if sequential_gates and label_gate_status is not None:
        return metrics

    start = time.perf_counter()
    modified_silhouette = get_hdbscan_modified_silhouette_score(
        umap_embeddings,
        labels,
        verbose,
    )
    metrics["timing_records"].append(timing_record(
        "modified_silhouette",
        time.perf_counter() - start,
        task=timing_task,
    ))
    metrics["modified_silhouette"] = modified_silhouette
    modified_passes = (
        modified_silhouette is not None
        and np.isfinite(modified_silhouette)
        and modified_silhouette > min_modified_silhouette
    )
    if sequential_gates and not modified_passes:
        metrics["metric_status"] = "modified_silhouette"
        return metrics

    start = time.perf_counter()
    silhouette = get_hdbscan_silhouette_score(
        umap_embeddings,
        labels,
        verbose,
    )
    metrics["timing_records"].append(timing_record(
        "silhouette",
        time.perf_counter() - start,
        task=timing_task,
    ))
    metrics["silhouette"] = silhouette
    silhouette_passes = (
        silhouette is not None
        and np.isfinite(silhouette)
        and silhouette > min_silhouette
    )
    if sequential_gates and not silhouette_passes:
        metrics["metric_status"] = "silhouette"
        return metrics

    if label_gate_status is not None:
        metrics["metric_status"] = label_gate_status
        return metrics
    if not modified_passes:
        metrics["metric_status"] = "modified_silhouette"
        return metrics
    if not silhouette_passes:
        metrics["metric_status"] = "silhouette"
        return metrics

    start = time.perf_counter()
    dbcv = get_dbcv_score(umap_embeddings, labels, verbose)
    metrics["timing_records"].append(timing_record(
        "dbcv",
        time.perf_counter() - start,
        task=timing_task,
        status="ok" if np.isfinite(dbcv) else "failed",
    ))
    metrics["dbcv"] = dbcv
    metrics["metric_status"] = "complete" if np.isfinite(dbcv) else "dbcv_failed"
    return metrics


def get_metrics(labels, umap_embeddings, verbose=False):
    metrics = score_hdbscan_labels(labels, umap_embeddings, verbose=verbose)
    return (
        metrics["silhouette"],
        metrics["modified_silhouette"],
        metrics["dbcv"],
        metrics["n_clusters"],
        metrics["n_noise"],
        metrics["noise_ratio"],
    )


def get_hdbscan_silhouette_score(umap_embeddings, labels, verbose=False):
    labels = np.asarray(labels)
    umap_embeddings = np.asarray(umap_embeddings)
    score = None
    label_count = len(set(labels))
    if 1 < label_count < len(labels):
        score = silhouette_score(umap_embeddings, labels)
    cluster_counts = dict(zip(*np.unique(labels, return_counts=True)))
    if verbose:
        if score is not None:
            logging.info(f"HDBSCAN Silhouette Score: {score:.3f}")
        else:
            logging.info("HDBSCAN produced only one cluster; silhouette score is undefined.")
        logging.info(f"HDBSCAN {len(cluster_counts) - (1 if -1 in labels else 0)} clusters: {cluster_counts}")
    return score


def get_hdbscan_modified_silhouette_score(umap_embeddings, labels, verbose=False):
    labels = np.asarray(labels)
    umap_embeddings = np.asarray(umap_embeddings)
    non_outliers = labels != -1
    retained_labels = labels[non_outliers]
    label_count = len(set(retained_labels))
    if 1 < label_count < len(retained_labels):
        modified_silhouette = silhouette_score(umap_embeddings[non_outliers], retained_labels)
    else:
        modified_silhouette = float('nan')
    if verbose:
        logging.info(f"Modified Silhouette (excluding outliers): {modified_silhouette:.4f}")
    return modified_silhouette


def _get_duplicate_embedding_diagnostics(umap_embeddings, labels):
    """Count exact embedding collisions and groups spanning multiple labels."""
    _, inverse, counts = np.unique(
        umap_embeddings,
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    duplicate_group_indices = np.flatnonzero(counts > 1)
    conflicting_groups = sum(
        len(np.unique(labels[inverse == group_index])) > 1
        for group_index in duplicate_group_indices
    )
    return (
        int(np.sum(counts[duplicate_group_indices] - 1)),
        int(len(duplicate_group_indices)),
        int(conflicting_groups),
    )


def get_dbcv_score(umap_embeddings, labels, verbose=False):
    try:
        # HDBSCAN's validity implementation requires float64 coordinates.
        umap_embeddings_d64 = np.asarray(umap_embeddings, dtype=np.float64)
        labels = np.asarray(labels)
        if umap_embeddings_d64.ndim != 2:
            raise ValueError(
                "DBCV embeddings must be two-dimensional, got "
                f"{umap_embeddings_d64.shape}"
            )
        if labels.ndim != 1:
            raise ValueError(f"DBCV labels must be one-dimensional, got {labels.shape}")
        if len(umap_embeddings_d64) != len(labels):
            raise ValueError(
                "DBCV embeddings and labels must contain the same number of rows"
            )
        if not np.isfinite(umap_embeddings_d64).all():
            raise ValueError("DBCV embeddings contain nonfinite coordinates")

        # Check for at least two non-empty clusters
        cluster_labels = np.unique(labels[labels != -1])
        if len(cluster_labels) < 2:
            raise ValueError("Too few clusters for DBCV computation")

        # Inspect exact coordinate collisions without rejecting consistently
        # labeled duplicates introduced by the UMAP projection.
        duplicate_rows, duplicate_groups, conflicting_groups = (
            _get_duplicate_embedding_diagnostics(umap_embeddings_d64, labels)
        )
        if conflicting_groups:
            raise ValueError(
                "Exact duplicate UMAP coordinates span conflicting cluster labels: "
                f"duplicate_rows={duplicate_rows}, "
                f"duplicate_groups={duplicate_groups}, "
                f"conflicting_label_groups={conflicting_groups}"
            )
        if duplicate_rows:
            logging.warning(
                "Computing DBCV with exact duplicate UMAP coordinates assigned "
                "consistently: duplicate_rows=%d, duplicate_groups=%d",
                duplicate_rows,
                duplicate_groups,
            )

        dbcv_score = float(
            validity_index(umap_embeddings_d64, labels, metric='euclidean')
        )
        if not np.isfinite(dbcv_score):
            raise ValueError("DBCV computation returned a nonfinite score")
        if not -1.0 <= dbcv_score <= 1.0:
            raise ValueError(
                f"DBCV computation returned an out-of-range score: {dbcv_score}"
            )

    except Exception as e:
        logging.warning(
            "Skipping DBCV due to error: %s: %s",
            type(e).__name__,
            e,
        )
        dbcv_score = float('nan')
    if verbose:
        logging.info(f"DBCV Score: {dbcv_score:.4f}")

    return dbcv_score
