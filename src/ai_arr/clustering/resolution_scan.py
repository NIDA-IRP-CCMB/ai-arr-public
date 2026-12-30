"""Uncapped HDBSCAN resolution scans on one fixed UMAP embedding.

The production grid search stops scoring a configuration at its first failed
gate, so configurations above the cluster-count limit never receive
silhouette or DBCV values. A resolution scan scores every configuration with
the same metric functions regardless of the gates, and records separately what
the production gates would have decided. It is a diagnostic of how the
validity metrics change with clustering resolution; it does not select a
production clustering.
"""

from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np
import pandas as pd

from ai_arr.clustering.metrics import (
    get_dbcv_score,
    get_hdbscan_modified_silhouette_score,
    get_hdbscan_silhouette_score,
    get_label_gate_status,
    min_modified_silhouette,
    min_silhouette,
)
from ai_arr.clustering.search import _build_hdbscan, _fit_umap

_WORKER_COORDINATES = None


def production_gate_status(n_clusters, n_noise, n_points, silhouette, modified_silhouette):
    """Return the first production gate a scored configuration fails, or ``None``."""
    status = get_label_gate_status(n_clusters, n_noise, n_points)
    if status is not None:
        return status
    if modified_silhouette is None or not np.isfinite(modified_silhouette) \
            or modified_silhouette <= min_modified_silhouette:
        return "modified_silhouette"
    if silhouette is None or not np.isfinite(silhouette) or silhouette <= min_silhouette:
        return "silhouette"
    return None


def score_configuration(coordinates, min_cluster_size, min_samples, metric, *, return_labels=False):
    """Fit HDBSCAN and compute every validity metric without stopping at gates.

    With ``return_labels``, also return the configuration's HDBSCAN labels as
    ``(row, labels)``.
    """
    start = time.perf_counter()
    labels = _build_hdbscan(
        min_cluster_size=int(min_cluster_size),
        min_samples=int(min_samples),
        metric=metric,
    ).fit_predict(coordinates)
    n_clusters = len(set(labels.tolist()) - {-1})
    n_noise = int(np.count_nonzero(labels == -1))
    modified_silhouette = get_hdbscan_modified_silhouette_score(coordinates, labels)
    silhouette = get_hdbscan_silhouette_score(coordinates, labels)
    dbcv = get_dbcv_score(coordinates, labels) if n_clusters >= 2 else float("nan")
    row = {
        "hdbscan_min_cluster_size": int(min_cluster_size),
        "hdbscan_min_samples": int(min_samples),
        "hdbscan_metric": metric,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_ratio": n_noise / len(labels),
        "silhouette": silhouette,
        "m_silhouette": modified_silhouette,
        "dbcv": dbcv,
        "production_gate": production_gate_status(
            n_clusters, n_noise, len(labels), silhouette, modified_silhouette
        ) or "passed",
        "seconds": time.perf_counter() - start,
    }
    return (row, labels.astype(np.int32)) if return_labels else row


def _score_task(coordinates, task):
    configuration, return_labels = task
    return score_configuration(coordinates, *configuration, return_labels=return_labels)


def _initialize_worker(coordinates):
    global _WORKER_COORDINATES
    _WORKER_COORDINATES = coordinates


def _score_worker(task):
    configuration, return_labels = task
    return score_configuration(_WORKER_COORDINATES, *configuration, return_labels=return_labels)


def resolution_scan(
        embedding_array,
        umap_parameters,
        seed,
        min_cluster_sizes,
        min_samples_values,
        metrics,
        *,
        n_workers=1,
        return_labels=False,
):
    """Score an HDBSCAN grid on one UMAP embedding fitted with ``seed``.

    ``umap_parameters`` is ``(dimension, n_neighbors, min_dist, metric)``.
    Returns one row per HDBSCAN configuration, ordered by parameters. With
    ``return_labels``, returns ``(table, labels)``, where ``labels`` maps each
    ``(min_cluster_size, min_samples, metric)`` to that configuration's labels.
    """
    if n_workers < 1:
        raise ValueError("n_workers must be at least one")
    umap_dim, n_neighbors, min_dist, umap_metric = umap_parameters
    coordinates = _fit_umap(
        embedding_array, umap_dim, n_neighbors, min_dist, umap_metric, seed,
    )
    configurations = [
        (int(size), int(samples), metric)
        for size in min_cluster_sizes
        for samples in min_samples_values
        for metric in metrics
    ]
    if not configurations:
        raise ValueError("The HDBSCAN grid is empty")
    worker_count = min(n_workers, len(configurations))
    tasks = [(item, return_labels) for item in configurations]
    if worker_count == 1:
        results = [_score_task(coordinates, task) for task in tasks]
    else:
        context = mp.get_context("spawn")
        with context.Pool(
                processes=worker_count,
                initializer=_initialize_worker,
                initargs=(coordinates,),
        ) as pool:
            results = pool.map(_score_worker, tasks, chunksize=1)
    if return_labels:
        rows = [row for row, _labels in results]
        labels = {item: result[1] for item, result in zip(configurations, results)}
    else:
        rows = results
    table = pd.DataFrame(rows)
    table.insert(0, "seed", int(seed))
    for position, (column, value) in enumerate(zip(
            ("umap_dim", "umap_n_neighbors", "umap_min_dist", "umap_metric"),
            umap_parameters,
    ), start=1):
        table.insert(position, column, value)
    table = table.sort_values(
        ["hdbscan_metric", "hdbscan_min_cluster_size", "hdbscan_min_samples"],
        kind="stable",
    ).reset_index(drop=True)
    return (table, labels) if return_labels else table
