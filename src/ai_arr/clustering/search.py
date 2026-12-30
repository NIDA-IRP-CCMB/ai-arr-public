"""UMAP/HDBSCAN search, reconstruction, and KMeans comparison."""

import itertools as it
import json
import logging
import multiprocessing as mp
import os
import time
import warnings
from dataclasses import dataclass
from functools import partial

import hdbscan
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.utils import check_array, check_random_state
from umap import UMAP
from umap.umap_ import nearest_neighbors

from ai_arr.clustering.boundary_expansion import (
    MIN_UMAP_DIM,
    expansion_metadata,
    mark_boundary_expansion_complete,
    prepare_boundary_expansion,
    write_parameter_grid,
)
from ai_arr.clustering.metrics import (
    activate_selection_policy,
    active_selection_policy,
    get_label_gate_status,
    max_noise_ratio,
    min_clusters,
    meets_resolution_floors,
    min_modified_silhouette,
    min_silhouette,
    score_hdbscan_labels,
    within_cluster_limit,
)
from ai_arr.clustering.preprocessing import run_through_pca
from ai_arr.clustering.timing import (
    TimingAccumulator,
    log_timing_summary,
    timing_record,
)
from ai_arr.config import (
    clustering_grid_templates,
    clustering_workers as config_clustering_workers,
    seed as config_seed,
)


_CLUSTER_WORKER_EMBEDDING = None
_UMAP_APPROXIMATION_MIN_SAMPLES = 4096
_HDBSCAN_CORE_DIST_N_JOBS = 1
_ANGULAR_UMAP_METRICS = {
    "correlation",
    "cosine",
    "dice",
    "hellinger",
    "jaccard",
    "ll_dirichlet",
}
_RESULT_KEY_COLUMNS = [
    "umap_dim",
    "umap_n_neighbors",
    "umap_min_dist",
    "umap_metric",
    "hdbscan_min_cluster_size",
    "hdbscan_min_samples",
    "hdbscan_metric",
]
_PARAMETER_GRID_KEYS = [
    "umap_dims",
    "umap_n_neighbors",
    "umap_min_dist",
    "umap_metrics",
    "hdbscan_min_cluster_size",
    "hdbscan_min_samples",
    "hdbscan_metrics",
]
_PARAMS_CSV_FLOAT_COLUMNS = [
    "umap_min_dist",
    "noise_ratio",
    "silhouette",
    "m_silhouette",
    "dbcv",
]


@dataclass
class RetainedClusteringCandidate:
    key: tuple
    umap_embeddings: np.ndarray
    labels: np.ndarray
    silhouette: float
    modified_silhouette: float
    dbcv: float
    n_clusters: int
    result_dbcv: float


@dataclass
class UmapTaskResult:
    results: list
    log_lines: list
    timing_records: list
    timing_summary: dict
    candidate: RetainedClusteringCandidate | None


@dataclass
class HdbscanTaskResult:
    result: dict
    timing_records: list
    labels: np.ndarray | None


@dataclass
class GridSearchOutcome:
    results: pd.DataFrame
    retained_candidate: RetainedClusteringCandidate | None


def umap_clustering(embeddings, metadata,
                    model_path_prefix,
                    apply_pca=False, pca_threshold=0.90,
                    re_scan=False,
                    seed=config_seed,
                    clustering_workers=config_clustering_workers,
                    timing=None,
                    retained_candidate=None,
                    ):
    """
    Performs UMAP clustering combined with HDBSCAN and optionally KMeans algorithms for dimensionality
    reduction and clustering. Handles preprocessing, including NaN/Inf point checks and optional PCA
    dimensionality reduction. Cluster assignments and UMAP embeddings are saved to designated files.

    Note: HDBSCAN is generally preferred for irregular or noisy data, but KMeans can yield higher
    silhouette scores when clusters are compact and spherical. A higher KMeans score indicates
    tighter, well-separated groups, while HDBSCAN may reveal finer or variable-density structure
    with lower scores.

    Parameters
    ----------
    embeddings : numpy.ndarray
        The input high-dimensional data to be clustered. Should be a 2D array with shape (n_samples, n_features).
    metadata : list of dict
        Metadata corresponding to the input embeddings, containing trajectory and frame information.
    model_path_prefix : str
        Path prefix for saving model output files and intermediate results.
    apply_pca : bool, optional
        Whether to apply PCA before UMAP for initial dimensionality reduction. Default is False.
    pca_threshold : float, optional
        Variance threshold for PCA components selection, if PCA is applied. Default is 0.90.
    re_scan : bool, optional
        Whether to perform parameter re-scanning for better clustering results. Default is False.

    Returns
    -------
    tuple
        Contains:
        - hdb_labels (dict): Dictionary of clustering labels for  HDBSCAN
        - umap_embeddings (numpy.ndarray): The UMAP embeddings array
        - hdbscan_score (float): Silhouette score for HDBSCAN clustering
        - hdbscan_modified_silhouette (float): Modified silhouette score excluding noise points
        - hdbscan_dbcv (float): Density-Based Clustering Validation score

    Notes
    -----
    - The function performs extensive parameter search for optimal clustering
    - Results are cached unless re_scan=True is specified
    - HDBSCAN parameters are tuned based on dataset size
    """
    logging.info(f"using seed {seed} for umap_hdbscan clustering")
    hdb_labels, umap_embeddings, hdbscan_score, hdbscan_modified_silhouette, hdbscan_dbcv, n_clusters = get_best_umap_hdbscan(
        embeddings,
        model_path_prefix,
        apply_pca=apply_pca, pca_threshold=pca_threshold,
        re_scan=re_scan,
        seed=seed,
        clustering_workers=clustering_workers,
        timing=timing,
        retained_candidate=retained_candidate,
    )

    # sanity check
    nan_mask = np.any(np.isnan(umap_embeddings), axis=1) | np.any(np.isinf(umap_embeddings), axis=1)
    print(f"Invalid embedding points: {np.sum(nan_mask)}")
    if np.any(nan_mask):
        raise ValueError("UMAP embeddings contain NaN or Inf")

    return hdb_labels, umap_embeddings, hdbscan_score, hdbscan_modified_silhouette, hdbscan_dbcv, n_clusters


def fit_kmeans(umap_embeddings, n_clusters, random_state=config_seed):
    """Fit one KMeans configuration with the production estimator defaults."""
    return KMeans(n_clusters=n_clusters, random_state=random_state).fit_predict(
        umap_embeddings
    )


def _compute_kmeans_worker(args):
    k, random_state = args
    umap_embeddings = _resolve_cluster_embedding(None)
    start = time.perf_counter()
    labels = fit_kmeans(umap_embeddings, k, random_state=random_state)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    score = silhouette_score(umap_embeddings, labels)
    score_seconds = time.perf_counter() - start
    task = f"k={k}"
    return {
        "k": k,
        "labels": labels,
        "score": score,
        "fit_seconds": fit_seconds,
        "score_seconds": score_seconds,
        "timing_records": [
            timing_record("kmeans_fit", fit_seconds, task=task, k=k),
            timing_record("kmeans_silhouette", score_seconds, task=task, k=k),
        ],
    }


def compute_kmeans(
        umap_embeddings,
        n_clusters,
        random_state=config_seed,
        clustering_workers=config_clustering_workers,
        timing=None,
):
    umap_embeddings = np.asarray(umap_embeddings)
    if umap_embeddings.ndim != 2 or umap_embeddings.shape[0] < 3:
        raise ValueError("KMeans silhouette search requires at least three 2D samples")
    if not np.all(np.isfinite(umap_embeddings)):
        raise ValueError("KMeans input contains NaN or infinite values")
    if not isinstance(n_clusters, (int, np.integer)) or n_clusters < 2:
        raise ValueError("n_clusters must be an integer of at least 2")

    search_scope = 20
    min_k = max(2, n_clusters - search_scope)  # Ensure minimum of 2 clusters
    max_k = min(n_clusters + search_scope, umap_embeddings.shape[0] - 1)
    if min_k > max_k:
        raise ValueError(
            f"Cannot search around n_clusters={n_clusters} with only "
            f"{umap_embeddings.shape[0]} samples"
        )

    # Prepare worker arguments
    k_range = range(min_k, max_k + 1)
    worker_args = [(k, random_state) for k in k_range]

    worker_count = _effective_worker_count(clustering_workers, len(worker_args))
    logging.info("Running KMeans search with %d workers", worker_count)
    ctx = mp.get_context("spawn")
    with ctx.Pool(
            processes=worker_count,
            initializer=_initialize_cluster_worker,
            initargs=(umap_embeddings, active_selection_policy().name),
    ) as pool:
        results = []
        stage_timing = TimingAccumulator()
        for result in pool.imap_unordered(
                _compute_kmeans_worker,
                worker_args,
                chunksize=1,
        ):
            results.append(result)
            stage_timing.add_many(result["timing_records"])
            if timing is not None:
                timing.add_many(result["timing_records"])
            logging.info(
                "KMeans task k=%d complete: fit=%.2fs silhouette=%.2fs total=%.2fs",
                result["k"],
                result["fit_seconds"],
                result["score_seconds"],
                result["fit_seconds"] + result["score_seconds"],
            )

    stage_timing.log_summary("KMeans")

    # Find best result
    best_result = max(results, key=lambda item: (item["score"], -item["k"]))
    best_k = best_result["k"]
    best_labels = best_result["labels"]
    best_score = best_result["score"]

    cluster_counts = dict(zip(*np.unique(best_labels, return_counts=True)))
    largest_cluster_size = max(cluster_counts.values())
    smallest_cluster_size = min(cluster_counts.values())
    logging.info(
        f"Best KMeans Silhouette Score: {best_score:.3f} with {best_k} clusters, largest: {largest_cluster_size}, smallest: {smallest_cluster_size}")
    logging.info(f"KMeans clusters: {cluster_counts}")
    return best_labels, best_score


def get_best_umap_hdbscan(
        embeddings, model_path_prefix,
        apply_pca=False, pca_threshold=0.90,
        re_scan=False,
        seed=config_seed,
        clustering_workers=config_clustering_workers,
        timing=None,
        retained_candidate=None,
):
    best_param_file = f"{model_path_prefix}_umap_hdbscan_best_params.csv"

    full_result_file = f"{model_path_prefix}_umap_hdbscan_full_params.csv"
    grid_file = os.path.splitext(full_result_file)[0] + ".json"
    boundary_metadata = (
        expansion_metadata(grid_file) if os.path.exists(grid_file) else None
    )
    completed_result_needs_expansion = (
        os.path.exists(best_param_file)
        and os.path.exists(full_result_file)
        and os.path.exists(grid_file)
        and (
            boundary_metadata is None
            or boundary_metadata.get("status") not in ("exhausted", "capped")
        )
    )

    if (
            os.path.exists(best_param_file)
            and not re_scan
            and not completed_result_needs_expansion
    ):
        df = pd.read_csv(best_param_file)
        best_row = df.iloc[0]
        best_hdbscan_params, best_umap_params = extract_best_parameters(best_row)
    else:
        (
            top_results,
            best_umap_params,
            best_hdbscan_params,
            _n_clusters,
            retained_candidate,
        ) = extract_best_umap_hdbscan_config(
            embeddings,
            model_path_prefix,
            re_scan=re_scan,
            clustering_workers=clustering_workers,
            timing=timing,
        )

        if top_results is None:
            raise RuntimeError("No suitable UMAP+HDBSCAN configuration found.")

        _atomic_write_dataframe(top_results, best_param_file)
        best_row = top_results.iloc[0]

    best_key = _row_parameter_key(best_row)
    if (
            retained_candidate is not None
            and retained_candidate.key == best_key
            and not apply_pca
    ):
        logging.info("Reusing selected UMAP/HDBSCAN result from the active scan")
        _validate_reconstructed_counts(best_row, retained_candidate.labels)
        umap_embeddings = retained_candidate.umap_embeddings
        hdb_labels = retained_candidate.labels
        hdbscan_score = retained_candidate.silhouette
        hdbscan_modified_silhouette = retained_candidate.modified_silhouette
        hdbscan_dbcv = retained_candidate.dbcv
        n_clusters = retained_candidate.n_clusters
    else:
        if retained_candidate is not None and retained_candidate.key != best_key:
            logging.info(
                "Selected configuration came from the persisted cache; reconstructing arrays"
            )
        (
            umap_embeddings,
            hdb_labels,
            hdbscan_score,
            hdbscan_modified_silhouette,
            hdbscan_dbcv,
            n_clusters,
        ) = compute_best_umap_hdbscan(
            embeddings,
            best_umap_params=best_umap_params,
            best_hdbscan_params=best_hdbscan_params,
            apply_pca=apply_pca,
            pca_threshold=pca_threshold,
            seed=seed,
            timing=timing,
        )
        _validate_reconstructed_counts(best_row, hdb_labels)

    return hdb_labels, umap_embeddings, hdbscan_score, hdbscan_modified_silhouette, hdbscan_dbcv, n_clusters


def extract_best_parameters(best_row):
    best_umap_params = {
        'n_components': int(best_row['umap_dim']),
        'n_neighbors': int(best_row['umap_n_neighbors']),
        'min_dist': float(best_row['umap_min_dist']),
        'metric': best_row['umap_metric']
    }
    min_samples_val = best_row['hdbscan_min_samples']
    best_hdbscan_params = {
        'min_cluster_size': int(best_row['hdbscan_min_cluster_size']),
        'min_samples': int(min_samples_val) if pd.notnull(min_samples_val) else None,
        'metric': best_row['hdbscan_metric']
    }
    return best_hdbscan_params, best_umap_params


def _row_parameter_key(row):
    return tuple(
        _normalize_parameter_value(row[column])
        for column in _RESULT_KEY_COLUMNS
    )


def _normalize_parameter_value(value):
    if pd.isna(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def _parameter_sort_key(key):
    return tuple(
        (value is None, 0 if value is None else value)
        for value in key
    )


def _build_hdbscan(**params):
    """Construct HDBSCAN consistently across scan and reconstruction paths."""
    return hdbscan.HDBSCAN(
        **params,
        core_dist_n_jobs=_HDBSCAN_CORE_DIST_N_JOBS,
    )


def _validate_reconstructed_counts(best_row, labels):
    """Require reconstructed labels to reproduce the selected scan counts."""
    expected_clusters = int(best_row["n_clusters"])
    expected_noise = int(best_row["n_noise"])
    unique_labels = np.unique(labels)
    actual_clusters = len(unique_labels) - int(-1 in unique_labels)
    actual_noise = int(np.count_nonzero(labels == -1))
    if (actual_clusters, actual_noise) != (expected_clusters, expected_noise):
        raise RuntimeError(
            "Selected HDBSCAN reconstruction does not match the scan result: "
            f"expected {expected_clusters} clusters and {expected_noise} noise "
            f"points, got {actual_clusters} clusters and {actual_noise} noise "
            "points"
        )


def compute_best_umap_hdbscan(embeddings, best_umap_params, best_hdbscan_params,
                              apply_pca=False, pca_threshold=0.90,
                              seed=config_seed, timing=None):
    start_time = time.perf_counter()
    timing_records = []

    # Step 1: Optional PCA preprocessing
    if apply_pca:
        start = time.perf_counter()
        embeddings = run_through_pca(embeddings, pca_threshold, seed)
        timing_records.append(timing_record(
            "selected_pca",
            time.perf_counter() - start,
            task="selected",
        ))

    # Step 2: UMAP
    start = time.perf_counter()
    umap_embeddings = _fit_umap(
        embeddings,
        best_umap_params["n_components"],
        best_umap_params["n_neighbors"],
        best_umap_params["min_dist"],
        best_umap_params["metric"],
        seed,
    )
    timing_records.append(timing_record(
        "selected_umap",
        time.perf_counter() - start,
        task="selected",
    ))

    # Step 3: HDBSCAN
    start = time.perf_counter()
    clusterer = _build_hdbscan(**best_hdbscan_params)
    labels = clusterer.fit_predict(umap_embeddings)
    timing_records.append(timing_record(
        "selected_hdbscan",
        time.perf_counter() - start,
        task="selected",
    ))

    # Step 4: get metrics
    metrics = score_hdbscan_labels(
        labels,
        umap_embeddings,
        verbose=True,
        timing_task="selected",
    )
    timing_records.extend(metrics["timing_records"])
    silhouette = metrics["silhouette"]
    modified_silhouette = metrics["modified_silhouette"]
    dbcv = metrics["dbcv"]
    n_clusters = metrics["n_clusters"]
    n_noise = metrics["n_noise"]
    noise_ratio = metrics["noise_ratio"]

    elapsed = time.perf_counter() - start_time
    if timing is not None:
        timing.add_many(timing_records)
    log_timing_summary("Selected UMAP/HDBSCAN reconstruction", timing_records)
    # Combine the values
    all_values = list(best_umap_params.values()) + list(best_hdbscan_params.values())
    # Calculate largest cluster size
    non_noise_labels = labels[labels != -1]
    largest_cluster_size = np.max(np.bincount(non_noise_labels)) if len(non_noise_labels) > 0 else 0
    smallest_cluster_size = np.min(np.bincount(non_noise_labels)) if len(non_noise_labels) > 0 else 0
    all_values.extend([
        n_clusters,
        n_noise,
        round(noise_ratio, 3),
        round(silhouette, 4) if silhouette is not None else None,
        round(modified_silhouette, 4) if modified_silhouette is not None else None,
        round(dbcv, 4) if dbcv is not None else None
    ])
    if apply_pca:
        all_values.append(f"t{int(pca_threshold * 100)}|{len(umap_embeddings)}")
    else:
        all_values.append(f'f{len(umap_embeddings)}')
    # Convert to strings, strip quotes if value is a string, so to be copy/paste to "best" csv
    formatted_values = [v if not isinstance(v, str) else v.strip("'\'") for v in all_values]
    logging.info(','.join(str(v) for v in formatted_values))
    logging.info(f"Time: {elapsed:.2f} sec, largest: {largest_cluster_size}, smallest: {smallest_cluster_size}")

    return umap_embeddings, labels, silhouette, modified_silhouette, dbcv, n_clusters


def extract_best_umap_hdbscan_config(
        embedding_array,
        model_path_prefix,
        re_scan=False,
        top_k=150,
        seed=config_seed,
        clustering_workers=config_clustering_workers,
        timing=None,
):
    if embedding_array is None:
        raise ValueError("embedding_array must be provided to compute max_noise dynamically.")
    full_result_path = f"{model_path_prefix}_umap_hdbscan_full_params.csv"

    if re_scan and os.path.exists(full_result_path):
        os.remove(full_result_path)
        logging.info(f"Removed existing file {full_result_path}")

    outcome = umap_hdbscan_nested_grid_search(
        full_result_path=full_result_path,
        embedding_array=embedding_array,
        seed=seed,
        n_workers=clustering_workers,
        timing=timing,
        return_outcome=True,
    )
    if isinstance(outcome, GridSearchOutcome):
        results_df = outcome.results
        retained_candidate = outcome.retained_candidate
    else:
        # Preserve compatibility with callers that replace the search helper
        # and return only its historical DataFrame result.
        results_df = outcome
        retained_candidate = None

    if results_df is None:
        raise ValueError("No results dataframe available to extract best config.")

    ranked = rank_umap_hdbscan_results(
        results_df,
        n_points=embedding_array.shape[0],
        top_k=top_k,
    )

    if ranked.empty:
        print("No configurations met the filtering criteria.")
        return None, None, None, None, None

    grid_path = os.path.splitext(full_result_path)[0] + ".json"
    if os.path.exists(grid_path):
        while True:
            params = _load_parameter_grid(grid_path)
            metadata = expansion_metadata(grid_path) or {}
            selected_round = metadata.get("selected_round")
            if selected_round is None:
                selected_round = int(metadata.get("completed_rounds", 0))
            prior_keys = {
                _row_parameter_key(row)
                for _, row in results_df.iterrows()
            }
            _expanded_params, changes, round_index = prepare_boundary_expansion(
                params,
                ranked.iloc[0],
                grid_path,
                selected_round=selected_round,
                evaluated=results_df,
            )
            if round_index is None:
                break
            logging.info(
                "Running boundary-expansion round %d: %s",
                round_index,
                changes,
            )
            prior_results = results_df
            expanded_outcome = umap_hdbscan_nested_grid_search(
                full_result_path=full_result_path,
                embedding_array=embedding_array,
                seed=seed,
                n_workers=clustering_workers,
                timing=timing,
                return_outcome=True,
            )
            if isinstance(expanded_outcome, GridSearchOutcome):
                results_df = expanded_outcome.results
                expanded_candidate = expanded_outcome.retained_candidate
            else:
                results_df = expanded_outcome
                expanded_candidate = None
            results_df = _sort_results(pd.concat(
                [results_df, prior_results],
                ignore_index=True,
            ).drop_duplicates(subset=_RESULT_KEY_COLUMNS, keep="last"))
            _atomic_write_dataframe(results_df, full_result_path)
            ranked = rank_umap_hdbscan_results(
                results_df,
                n_points=embedding_array.shape[0],
                top_k=top_k,
            )
            if ranked.empty:
                print("No configurations met the filtering criteria.")
                return None, None, None, None, None
            if _row_parameter_key(ranked.iloc[0]) not in prior_keys:
                selected_round = round_index
            mark_boundary_expansion_complete(
                grid_path,
                round_index=round_index,
                selected_round=selected_round,
            )
            if _candidate_is_better(expanded_candidate, retained_candidate):
                retained_candidate = expanded_candidate

    best_row = ranked.iloc[0]
    best_hdbscan_params, best_umap_params = extract_best_parameters(best_row)

    if (
            retained_candidate is not None
            and retained_candidate.key != _row_parameter_key(best_row)
    ):
        retained_candidate = None

    return (
        ranked,
        best_umap_params,
        best_hdbscan_params,
        best_row['n_clusters'],
        retained_candidate,
    )


def rank_umap_hdbscan_results(results_df, n_points, top_k=150):
    """Apply the production gates and deterministic DBCV ranking.

    Rows outside the active selection policy (below its HDBSCAN resolution
    floors, or above its cluster-count limit) stay in the full table but are
    never selected.
    """
    max_noise = int(max_noise_ratio * n_points)
    above_floors = pd.Series(
        [
            meets_resolution_floors(min_cluster_size, min_samples)
            for min_cluster_size, min_samples in zip(
                results_df['hdbscan_min_cluster_size'],
                results_df['hdbscan_min_samples'],
            )
        ],
        index=results_df.index,
        dtype=bool,
    )
    filtered = results_df[
        (results_df['umap_dim'] >= MIN_UMAP_DIM) &
        above_floors &
        (results_df['silhouette'].notnull()) &
        (results_df['m_silhouette'].notnull()) &
        (results_df['dbcv'].notnull()) &
        (results_df['m_silhouette'] > min_modified_silhouette) &
        (results_df['silhouette'] > min_silhouette) &
        (results_df['n_clusters'] >= min_clusters) &
        results_df['n_clusters'].map(within_cluster_limit).astype(bool) &
        (results_df['n_noise'] < max_noise)
        ]

    # Priority guide:
    # - For HDBSCAN: prioritize DBCV (density-sensitive, method-consistent)
    # - For KMeans or general comparison: prioritize (modified) silhouette
    # - Use both: DBCV validates density structure; silhouette shows overall separability
    return filtered.sort_values(
        by='dbcv',
        ascending=False,
        kind='stable',
    ).head(top_k)


def selection_population_summary(results_df, n_points):
    """Describe the rows ranking considers, for a search that selects none.

    The population is every row that meets the UMAP-dimension requirement and
    the HDBSCAN resolution floors, before the quality and noise gates.
    """
    above_floors = pd.Series(
        [
            meets_resolution_floors(min_cluster_size, min_samples)
            for min_cluster_size, min_samples in zip(
                results_df['hdbscan_min_cluster_size'],
                results_df['hdbscan_min_samples'],
            )
        ],
        index=results_df.index,
        dtype=bool,
    )
    considered = results_df[(results_df['umap_dim'] >= MIN_UMAP_DIM) & above_floors]
    noise = considered['n_noise'].dropna()
    status_counts = (
        considered['metric_status']
        .fillna('unrecorded')
        .value_counts()
        .sort_index()
    )
    return {
        'result_rows': int(len(results_df)),
        'considered_rows': int(len(considered)),
        'metric_status_counts': {
            str(status): int(count) for status, count in status_counts.items()
        },
        'min_noise_frames': None if noise.empty else int(noise.min()),
        'min_noise_ratio': None if noise.empty else float(noise.min()) / n_points,
        'max_noise_frames_exclusive': int(max_noise_ratio * n_points),
        'n_points': int(n_points),
    }


def _compute_umap_knn_worker(args):
    """Build one reusable neighbor graph and preserve UMAP's RNG position."""
    n_neighbors, metric, seed = args
    embedding_array = _resolve_cluster_embedding(None)
    checked = check_array(
        embedding_array,
        dtype=np.float32,
        accept_sparse="csr",
        order="C",
        ensure_all_finite=True,
    )
    random_state = check_random_state(seed)
    start = time.perf_counter()
    indices, distances, _search_index = nearest_neighbors(
        checked,
        n_neighbors,
        metric,
        {},
        metric in _ANGULAR_UMAP_METRICS,
        random_state,
        low_memory=True,
        use_pynndescent=True,
        n_jobs=1,
        verbose=False,
    )
    elapsed = time.perf_counter() - start
    task = f"n_neighbors={n_neighbors},metric={metric}"
    return (
        (n_neighbors, metric),
        (indices, distances, random_state.get_state()),
        timing_record(
            "umap_nearest_neighbors",
            elapsed,
            task=task,
            n_neighbors=n_neighbors,
            metric=metric,
        ),
    )


def _fit_umap(
        embedding_array,
        umap_dim,
        n_neighbors,
        min_dist,
        metric,
        seed,
        precomputed_knn=None,
        **umap_kwargs,
):
    """Fit UMAP, optionally resuming from its exact post-neighbor RNG state."""
    kwargs = {}
    random_state = seed
    if precomputed_knn is not None:
        indices, distances, random_state_state = precomputed_knn
        random_state = np.random.RandomState()
        random_state.set_state(random_state_state)
        # UMAP may alter the arrays it receives while validating the graph.
        kwargs["precomputed_knn"] = (indices.copy(), distances.copy())

    reducer = UMAP(
        n_components=umap_dim,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state,
        n_jobs=1,
        **umap_kwargs,
        **kwargs,
    )
    with warnings.catch_warnings():
        if precomputed_knn is not None:
            warnings.filterwarnings(
                "ignore",
                message="precomputed_knn[\\s\\S]*transform will be unavailable.*",
                category=UserWarning,
            )
        return reducer.fit_transform(embedding_array)


def _candidate_is_better(candidate, incumbent):
    """Compare retained candidates in final-table ranking order."""
    if candidate is None:
        return False
    if incumbent is None:
        return True
    if candidate.result_dbcv != incumbent.result_dbcv:
        return candidate.result_dbcv > incumbent.result_dbcv
    return _parameter_sort_key(candidate.key) < _parameter_sort_key(incumbent.key)


def _summarize_umap_task(records, elapsed, results):
    operation_totals = {}
    for record in records:
        operation = record["operation"]
        operation_totals[operation] = (
            operation_totals.get(operation, 0.0) + record["duration_seconds"]
        )
    gate_counts = {}
    for result in results:
        status = result.get("metric_status", "unknown")
        gate_counts[status] = gate_counts.get(status, 0) + 1
    return {
        "total_seconds": elapsed,
        "umap_seconds": operation_totals.get("umap_fit_transform", 0.0),
        "hdbscan_seconds": operation_totals.get("hdbscan_fit", 0.0),
        "metric_seconds": sum(
            operation_totals.get(operation, 0.0)
            for operation in ("modified_silhouette", "silhouette", "dbcv")
        ),
        "combination_count": len(results),
        "gate_counts": gate_counts,
    }


def process_umap(work_item, params, seed, skip_set, embedding_array=None):
    """Evaluate one complete UMAP configuration and its HDBSCAN grid."""
    if (
            len(work_item) == 2
            and isinstance(work_item[0], (tuple, list))
            and len(work_item[0]) == 4
    ):
        combo, precomputed_knn = work_item
    else:
        combo = work_item
        precomputed_knn = None

    umap_dim, n_neighbors, min_dist, umap_metric = combo
    embedding_array = _resolve_cluster_embedding(embedding_array)
    results = []
    log_lines = []
    timing_records = []
    start_time = time.perf_counter()

    candidate = hdbscan_search(
        embedding_array,
        umap_dim,
        n_neighbors,
        min_dist,
        params,
        log_lines,
        results,
        seed,
        skip_set,
        umap_metric=umap_metric,
        timing_records=timing_records,
        precomputed_knn=precomputed_knn,
    )

    elapsed = time.perf_counter() - start_time
    return UmapTaskResult(
        results=results,
        log_lines=log_lines,
        timing_records=timing_records,
        timing_summary=_summarize_umap_task(timing_records, elapsed, results),
        candidate=candidate,
    )


def _evaluate_hdbscan_configuration(
        combo_key,
        umap_embeddings,
        *,
        retain_labels=False,
):
    (
        umap_dim,
        n_neighbors,
        min_dist,
        umap_metric,
        min_cluster_size,
        min_samples,
        hdb_metric,
    ) = combo_key
    task = ",".join(str(value) for value in combo_key)
    base_result = {
        'umap_dim': umap_dim,
        'umap_n_neighbors': n_neighbors,
        'umap_min_dist': min_dist,
        'umap_metric': umap_metric,
        'hdbscan_min_cluster_size': min_cluster_size,
        'hdbscan_min_samples': min_samples,
        'hdbscan_metric': hdb_metric,
    }
    timing_records = []
    fit_start = time.perf_counter()
    fit_timed = False
    labels = None
    try:
        clusterer = _build_hdbscan(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=hdb_metric,
        )
        computed_labels = clusterer.fit_predict(umap_embeddings)
        timing_records.append(timing_record(
            "hdbscan_fit",
            time.perf_counter() - fit_start,
            task=task,
        ))
        fit_timed = True
        metrics = score_hdbscan_labels(
            computed_labels,
            umap_embeddings,
            sequential_gates=True,
            timing_task=task,
        )
        timing_records.extend(metrics["timing_records"])
        result = {
            **base_result,
            'n_clusters': metrics["n_clusters"],
            'n_noise': metrics["n_noise"],
            'noise_ratio': metrics["noise_ratio"],
            'silhouette': metrics["silhouette"],
            'm_silhouette': metrics["modified_silhouette"],
            'dbcv': metrics["dbcv"],
            'metric_status': metrics["metric_status"],
            'error': None,
        }
        # Only a selectable configuration can become a retained candidate.
        if (
                retain_labels
                and metrics["metric_status"] == "complete"
                and meets_resolution_floors(min_cluster_size, min_samples)
        ):
            labels = computed_labels.copy()
    except Exception as error:
        if not fit_timed:
            timing_records.append(timing_record(
                "hdbscan_fit",
                time.perf_counter() - fit_start,
                task=task,
                status="failed",
            ))
        result = {
            **base_result,
            'n_clusters': None,
            'n_noise': None,
            'noise_ratio': None,
            'silhouette': None,
            'm_silhouette': None,
            'dbcv': None,
            'metric_status': "error",
            'error': f"{type(error).__name__}: {error}",
        }
    return HdbscanTaskResult(
        result=result,
        timing_records=timing_records,
        labels=labels,
    )


def _evaluate_hdbscan_worker(combo_key):
    return _evaluate_hdbscan_configuration(
        combo_key,
        _resolve_cluster_embedding(None),
        retain_labels=True,
    )


def process_umap_parallel_hdbscan(
        combo,
        params,
        seed,
        skip_set,
        n_workers,
        embedding_array,
        result_callback=None,
        timing_callback=None,
        allowed_keys=None,
):
    """Evaluate one UMAP group with independent HDBSCAN workers.

    This is the Biowulf task boundary. The UMAP coordinates are computed once
    in the task process, then shared once with each spawned worker. Completed
    HDBSCAN rows can be checkpointed by the parent through ``result_callback``.
    """
    umap_dim, n_neighbors, min_dist, umap_metric = combo
    all_keys = sorted(
        _umap_group_keys(combo, params) if allowed_keys is None else allowed_keys,
        key=_parameter_sort_key,
    )
    pending_keys = [key for key in all_keys if key not in skip_set]
    if not pending_keys:
        return UmapTaskResult(
            results=[],
            log_lines=[
                "SKIP all combos for "
                f"UMAP({umap_dim},{n_neighbors},{min_dist},{umap_metric}) "
                "- already computed"
            ],
            timing_records=[],
            timing_summary=_summarize_umap_task([], 0.0, []),
            candidate=None,
        )

    timing_records = []
    results = []
    retained_candidate = None
    start_time = time.perf_counter()
    umap_task = (
        f"dim={umap_dim},n_neighbors={n_neighbors},min_dist={min_dist},"
        f"metric={umap_metric}"
    )
    start = time.perf_counter()
    umap_embeddings = _fit_umap(
        embedding_array,
        umap_dim,
        n_neighbors,
        min_dist,
        umap_metric,
        seed,
    )
    umap_record = timing_record(
        "umap_fit_transform",
        time.perf_counter() - start,
        task=umap_task,
        reused_neighbors=False,
    )
    timing_records.append(umap_record)
    if timing_callback is not None:
        timing_callback([umap_record])

    worker_count = _effective_worker_count(n_workers, len(pending_keys))
    logging.info(
        "Running %d HDBSCAN combinations with %d workers for %s",
        len(pending_keys),
        worker_count,
        umap_task,
    )
    ctx = mp.get_context("spawn")
    with ctx.Pool(
            processes=worker_count,
            initializer=_initialize_cluster_worker,
            initargs=(umap_embeddings, active_selection_policy().name),
    ) as pool:
        completed = pool.imap_unordered(
            _evaluate_hdbscan_worker,
            pending_keys,
            chunksize=1,
        )
        for task_result in completed:
            results.append(task_result.result)
            timing_records.extend(task_result.timing_records)
            if timing_callback is not None:
                timing_callback(task_result.timing_records)
            if result_callback is not None:
                result_callback(task_result.result)
            if task_result.labels is not None:
                result = task_result.result
                candidate = RetainedClusteringCandidate(
                    key=tuple(result[column] for column in _RESULT_KEY_COLUMNS),
                    umap_embeddings=umap_embeddings,
                    labels=task_result.labels,
                    silhouette=result["silhouette"],
                    modified_silhouette=result["m_silhouette"],
                    dbcv=result["dbcv"],
                    n_clusters=result["n_clusters"],
                    result_dbcv=result["dbcv"],
                )
                if _candidate_is_better(candidate, retained_candidate):
                    retained_candidate = candidate

    elapsed = time.perf_counter() - start_time
    return UmapTaskResult(
        results=results,
        log_lines=[],
        timing_records=timing_records,
        timing_summary=_summarize_umap_task(timing_records, elapsed, results),
        candidate=retained_candidate,
    )


def hdbscan_search(
        embedding_array,
        umap_dim,
        n_neighbors,
        min_dist,
        params,
        log_lines,
        results,
        seed,
        skip_set,
        umap_metric=None,
        timing_records=None,
        precomputed_knn=None,
):
    """Run the HDBSCAN grid for one UMAP embedding and retain its best result."""
    if timing_records is None:
        timing_records = []
    retained_candidate = None
    umap_metrics = params['umap_metrics'] if umap_metric is None else [umap_metric]
    for current_umap_metric in umap_metrics:
        all_hdbscan_keys = []
        for min_cluster_size in params['hdbscan_min_cluster_size']:
            for min_samples in params['hdbscan_min_samples']:
                for hdb_metric in params['hdbscan_metrics']:
                    key = (
                        umap_dim,
                        n_neighbors,
                        min_dist,
                        current_umap_metric,
                        min_cluster_size,
                        min_samples,
                        hdb_metric,
                    )
                    all_hdbscan_keys.append(key)
        if all(key in skip_set for key in all_hdbscan_keys):
            log_lines.append(
                "SKIP all combos for "
                f"UMAP({umap_dim},{n_neighbors},{min_dist},{current_umap_metric}) "
                "- already computed"
            )
            continue

        umap_task = (
            f"dim={umap_dim},n_neighbors={n_neighbors},min_dist={min_dist},"
            f"metric={current_umap_metric}"
        )
        start = time.perf_counter()
        umap_embeddings = _fit_umap(
            embedding_array,
            umap_dim,
            n_neighbors,
            min_dist,
            current_umap_metric,
            seed,
            precomputed_knn=precomputed_knn,
        )
        timing_records.append(timing_record(
            "umap_fit_transform",
            time.perf_counter() - start,
            task=umap_task,
            reused_neighbors=precomputed_knn is not None,
        ))

        for min_cluster_size in params['hdbscan_min_cluster_size']:
            for min_samples in params['hdbscan_min_samples']:
                for hdb_metric in params['hdbscan_metrics']:
                    combo_key = (
                        umap_dim,
                        n_neighbors,
                        min_dist,
                        current_umap_metric,
                        min_cluster_size,
                        min_samples,
                        hdb_metric,
                    )
                    if combo_key in skip_set:
                        continue

                    task_result = _evaluate_hdbscan_configuration(
                        combo_key,
                        umap_embeddings,
                        retain_labels=True,
                    )
                    timing_records.extend(task_result.timing_records)
                    result = task_result.result
                    if task_result.labels is not None:
                        candidate = RetainedClusteringCandidate(
                            key=combo_key,
                            umap_embeddings=umap_embeddings,
                            labels=task_result.labels,
                            silhouette=result["silhouette"],
                            modified_silhouette=result["m_silhouette"],
                            dbcv=result["dbcv"],
                            n_clusters=result["n_clusters"],
                            result_dbcv=result["dbcv"],
                        )
                        if _candidate_is_better(candidate, retained_candidate):
                            retained_candidate = candidate
                    results.append(result)

    return retained_candidate


def default_grid_template():
    """Return the grid template of the active selection policy."""
    return clustering_grid_templates[active_selection_policy().name]


def _initialize_cluster_worker(embedding_array, policy_name=None):
    """Store the read-only embedding and the parent's policy once per worker."""
    global _CLUSTER_WORKER_EMBEDDING
    _CLUSTER_WORKER_EMBEDDING = embedding_array
    if policy_name is not None:
        activate_selection_policy(policy_name)


def _resolve_cluster_embedding(embedding_array):
    if embedding_array is not None:
        return embedding_array
    if _CLUSTER_WORKER_EMBEDDING is None:
        raise RuntimeError("Clustering worker embedding was not initialized")
    return _CLUSTER_WORKER_EMBEDDING


def _effective_worker_count(requested_workers, task_count):
    if requested_workers < 1:
        raise ValueError("clustering_workers must be at least 1")
    return min(requested_workers, max(1, task_count))


def _umap_group_keys(combo, params):
    umap_dim, n_neighbors, min_dist, umap_metric = combo
    return {
        (
            umap_dim,
            n_neighbors,
            min_dist,
            umap_metric,
            min_cluster_size,
            min_samples,
            hdb_metric,
        )
        for min_cluster_size in params['hdbscan_min_cluster_size']
        for min_samples in params['hdbscan_min_samples']
        for hdb_metric in params['hdbscan_metrics']
    }


def _finite_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _cached_clustering_result_is_complete(row, n_points=None):
    """Return whether a cached row is complete under sequential metric gates."""
    metric_status = row.get('metric_status')
    n_clusters = _finite_float(row.get('n_clusters'))
    n_noise = _finite_float(row.get('n_noise'))
    if n_clusters is None or n_noise is None:
        return False

    if n_points is not None:
        label_gate_status = get_label_gate_status(n_clusters, n_noise, n_points)
    else:
        noise_ratio = _finite_float(row.get('noise_ratio'))
        if noise_ratio is None:
            return False
        label_gate_status = None
        if n_clusters < min_clusters:
            label_gate_status = "too_few_clusters"
        elif not within_cluster_limit(n_clusters):
            label_gate_status = "too_many_clusters"
        elif noise_ratio >= max_noise_ratio:
            label_gate_status = "too_much_noise"
    if label_gate_status is not None:
        return True

    modified_silhouette = _finite_float(row.get('m_silhouette'))
    if modified_silhouette is None:
        return (
            'm_silhouette' in row
            and metric_status == "modified_silhouette"
        )
    if modified_silhouette <= min_modified_silhouette:
        return True

    silhouette = _finite_float(row.get('silhouette'))
    if silhouette is None:
        return 'silhouette' in row and metric_status == "silhouette"
    if silhouette <= min_silhouette:
        return True

    dbcv = _finite_float(row.get('dbcv'))
    return dbcv is not None and -1.0 <= dbcv <= 1.0


def _merge_results(existing, new_results):
    frames = []
    if existing is not None and not existing.empty:
        frames.append(existing)
    if new_results:
        frames.append(pd.DataFrame(new_results))
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    return merged.drop_duplicates(subset=_RESULT_KEY_COLUMNS, keep='last')


def _sort_results(results_df):
    if results_df.empty:
        return results_df
    return results_df.sort_values(_RESULT_KEY_COLUMNS, kind="stable").reset_index(
        drop=True
    )


def _params_csv_view(results_df):
    """Format human-facing parameter CSV values without changing search scores."""
    exported = results_df.copy()
    float_columns = [
        column for column in _PARAMS_CSV_FLOAT_COLUMNS
        if column in exported.columns
    ]
    for column in float_columns:
        numeric_values = pd.to_numeric(exported[column], errors="raise")
        exported[column] = [
            "" if pd.isna(value) else f"{value:.3f}"
            for value in numeric_values
        ]
    return exported


def _atomic_write_dataframe(results_df, path, extra_float_decimals=None):
    """Atomically write a human-facing table with bounded float precision.

    ``extra_float_decimals`` maps float columns to their decimal places; it
    also overrides the standard three decimals of the parameter-table columns.
    """
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    temporary_path = f"{path}.tmp"
    exported = _params_csv_view(results_df)
    for column, decimals in (extra_float_decimals or {}).items():
        if column in exported.columns:
            # Format from the unrounded values so explicit decimals take
            # precedence over the standard three for the same column.
            numeric_values = pd.to_numeric(results_df[column], errors="raise")
            exported[column] = [
                "" if pd.isna(value) else f"{value:.{decimals}f}"
                for value in numeric_values
            ]
    exported.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


def _atomic_write_full_precision_dataframe(results_df, path):
    """Atomically checkpoint internal results without summary-value rounding."""
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    temporary_path = f"{path}.tmp"
    results_df.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


def _atomic_write_json(value, path):
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    temporary_path = f"{path}.tmp"
    with open(temporary_path, 'w', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    os.replace(temporary_path, path)


def _load_parameter_grid(path):
    """Load and validate one complete UMAP/HDBSCAN parameter grid."""
    path = os.fspath(path)
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            loaded = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not load clustering parameter grid {path}: {error}"
        ) from error

    if not isinstance(loaded, dict):
        raise ValueError(
            f"Clustering parameter grid {path} must contain a JSON object"
        )

    params = {}
    for key in _PARAMETER_GRID_KEYS:
        value = loaded.get(key)
        if not isinstance(value, list) or not value:
            raise ValueError(
                f"Clustering parameter grid {path} must define '{key}' as a "
                "non-empty list"
            )
        params[key] = [
            item.item() if isinstance(item, np.generic) else item
            for item in value
        ]
    return params


def umap_hdbscan_nested_grid_search(
        full_result_path,
        embedding_array,
        seed=config_seed,
        n_workers=config_clustering_workers,
        timing=None,
        return_outcome=False,
        template_params_path=None,
):
    """
    Runs nested grid search: for each UMAP configuration, run multiple HDBSCAN configs,
    and collect clustering metrics (silhouette score, #clusters, noise points).

    Each completed UMAP group is merged into an atomic checkpoint before the
    next worker result is consumed. A caller requesting ``return_outcome`` also
    receives the best active-scan arrays, when one qualified.
    """
    if full_result_path is None:
        raise ValueError("full_result_path must be a nonempty path")
    full_result_path = os.fspath(full_result_path)
    if not full_result_path:
        raise ValueError("full_result_path must be a nonempty path")

    params_dir = os.path.dirname(full_result_path) or '.'
    base = os.path.splitext(os.path.basename(full_result_path))[0]
    params_json_path = os.path.join(params_dir, f"{base}.json")

    new_search = not os.path.exists(params_json_path)
    if not new_search:
        parameter_source = params_json_path
        source_description = "run-specific parameter grid"
    else:
        if template_params_path is None:
            template_params_path = default_grid_template()
        parameter_source = os.fspath(template_params_path)
        source_description = "parameter-grid template"
        if not os.path.isfile(parameter_source):
            raise FileNotFoundError(
                "No run-specific clustering parameter grid exists at "
                f"{params_json_path}, and the template is missing at "
                f"{parameter_source}"
            )

    # HDBSCAN grid values scale with the dataset. min_cluster_size is an
    # absolute count (historically about 0.5-2% of samples), while min_samples
    # controls how conservatively points are labeled as noise (historically
    # about 1-5% of min_cluster_size). Very large datasets may require smaller
    # relative values. The version-tracked template owns the actual defaults.
    params = _load_parameter_grid(parameter_source)
    logging.info("Loaded %s from: %s", source_description, parameter_source)

    # Snapshot the selected grid before starting workers so future resumes are
    # independent of later template changes.
    write_parameter_grid(
        params,
        params_json_path,
        policy_name=active_selection_policy().name if new_search else None,
    )
    all_start_time = time.perf_counter()
    stage_timing = TimingAccumulator()

    # Try to load previous results; if not found or fails, continue with empty
    prev_df = None
    skip_set = set()
    if full_result_path:
        try:
            if os.path.exists(full_result_path):
                prev_df = pd.read_csv(full_result_path)
                # Build a set of combination keys to skip
                required_cols = [
                    'umap_dim', 'umap_n_neighbors', 'umap_min_dist', 'umap_metric',
                    'hdbscan_min_cluster_size', 'hdbscan_min_samples', 'hdbscan_metric'
                ]
                if all(col in prev_df.columns for col in required_cols):
                    skip_set = set(
                        _row_parameter_key(row)
                        for _, row in prev_df.iterrows()
                        if _cached_clustering_result_is_complete(
                            row,
                            n_points=len(embedding_array),
                        )
                    )
                    retry_count = len(prev_df) - len(skip_set)
                    logging.info(
                        "Loaded existing results: %d rows; skipping %d completed "
                        "combos and retrying %d incomplete combos",
                        len(prev_df),
                        len(skip_set),
                        retry_count,
                    )
                else:
                    logging.warning("Existing results CSV missing expected columns; proceeding without skipping.")
            else:
                logging.info("No existing results file found; starting fresh grid search.")
        except Exception as e:
            logging.warning(f"Failed to load existing results from {full_result_path}: {e}. Proceeding fresh.")

    combos = list(it.product(
        params['umap_dims'],
        params['umap_n_neighbors'],
        params['umap_min_dist'],
        params['umap_metrics'],
    ))
    pending_combos = [
        combo for combo in combos
        if not _umap_group_keys(combo, params).issubset(skip_set)
    ]
    skipped_groups = len(combos) - len(pending_combos)
    if skipped_groups:
        logging.info("Skipping %d fully cached UMAP groups", skipped_groups)

    results_df = prev_df if prev_df is not None else pd.DataFrame()
    retained_candidate = None
    if pending_combos:
        worker_count = _effective_worker_count(n_workers, len(pending_combos))
        logging.info(
            "Running %d UMAP groups with %d workers",
            len(pending_combos),
            worker_count,
        )
        ctx = mp.get_context("spawn")
        neighbor_graphs = {}
        if len(embedding_array) >= _UMAP_APPROXIMATION_MIN_SAMPLES:
            neighbor_keys = sorted({
                (combo[1], combo[3])
                for combo in pending_combos
            })
            neighbor_worker_count = _effective_worker_count(
                n_workers,
                len(neighbor_keys),
            )
            neighbor_args = [
                (n_neighbors, metric, seed)
                for n_neighbors, metric in neighbor_keys
            ]
            logging.info(
                "Building %d reusable UMAP neighbor graphs with %d workers",
                len(neighbor_args),
                neighbor_worker_count,
            )
            with ctx.Pool(
                    processes=neighbor_worker_count,
                    initializer=_initialize_cluster_worker,
                    initargs=(embedding_array, active_selection_policy().name),
            ) as pool:
                completed_graphs = pool.imap_unordered(
                    _compute_umap_knn_worker,
                    neighbor_args,
                    chunksize=1,
                )
                for completed_count, (key, graph, record) in enumerate(
                        completed_graphs,
                        start=1,
                ):
                    neighbor_graphs[key] = graph
                    stage_timing.add(record)
                    if timing is not None:
                        timing.add(record)
                    logging.info(
                        "UMAP neighbor graph %d/%d complete "
                        "(n_neighbors=%s metric=%s): %.2fs",
                        completed_count,
                        len(neighbor_args),
                        key[0],
                        key[1],
                        record["duration_seconds"],
                    )

        work_items = [
            (combo, neighbor_graphs.get((combo[1], combo[3])))
            for combo in pending_combos
        ]
        worker = partial(process_umap, params=params, seed=seed, skip_set=skip_set)
        with ctx.Pool(
                processes=worker_count,
                initializer=_initialize_cluster_worker,
                initargs=(embedding_array, active_selection_policy().name),
        ) as pool:
            completed_groups = pool.imap_unordered(
                worker,
                work_items,
                chunksize=1,
            )
            total_groups = len(pending_combos)
            for completed_count, group_result in enumerate(completed_groups, start=1):
                results_df = _sort_results(_merge_results(
                    results_df,
                    group_result.results,
                ))
                _atomic_write_dataframe(results_df, full_result_path)
                stage_timing.add_many(group_result.timing_records)
                if timing is not None:
                    timing.add_many(group_result.timing_records)
                if _candidate_is_better(
                        group_result.candidate,
                        retained_candidate,
                ):
                    retained_candidate = group_result.candidate

                summary = group_result.timing_summary
                gate_summary = ",".join(
                    f"{status}:{count}"
                    for status, count in sorted(summary["gate_counts"].items())
                ) or "none"
                logging.info(
                    "UMAP/HDBSCAN group %d/%d complete: total=%.2fs "
                    "UMAP=%.2fs HDBSCAN=%.2fs metrics=%.2fs combos=%d gates=%s",
                    completed_count,
                    total_groups,
                    summary["total_seconds"],
                    summary["umap_seconds"],
                    summary["hdbscan_seconds"],
                    summary["metric_seconds"],
                    summary["combination_count"],
                    gate_summary,
                )
                for line in group_result.log_lines:
                    logging.info(line)
    else:
        logging.info("No pending UMAP groups")

    results_df = _sort_results(results_df)
    _atomic_write_dataframe(results_df, full_result_path)
    write_parameter_grid(params, params_json_path)

    all_elapsed = time.perf_counter() - all_start_time
    wall_record = timing_record(
        "umap_hdbscan_grid",
        all_elapsed,
        task="grid",
        worker_count=n_workers,
        pending_groups=len(pending_combos),
    )
    if timing is not None:
        timing.add(wall_record)
    logging.info(
        "UMAP/HDBSCAN grid complete: groups=%d wall=%.2fs workers=%d",
        len(pending_combos),
        all_elapsed,
        _effective_worker_count(n_workers, len(pending_combos))
        if pending_combos else 0,
    )
    stage_timing.log_summary("UMAP/HDBSCAN grid")

    outcome = GridSearchOutcome(results_df, retained_candidate)
    return outcome if return_outcome else results_df
