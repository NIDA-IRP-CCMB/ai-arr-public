"""Analyze cluster assignments and export the frames of every HDBSCAN cluster.

Exports one DCD per HDBSCAN cluster and replica (every replica of the
clustering, every cluster) in the layout of ``ai_arr.clustering.dcd_layout``
(``dcd/hdbscan/cluster<NNNN>/rep<N>.dcd``), one process per replica; KMeans
clusters are not exported. ``--analyzed_clusters`` sets the number of largest
clusters in the overlap tables.
"""

import logging
import multiprocessing
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor

import ai_arr.config as config
from ai_arr.clustering.analysis import (
    export_replica_cluster_dcds,
    extract_traj_frames_from_largest_clusters,
    replace_output_directory,
)
from ai_arr.clustering.artifacts import load_cluster_assignments
from ai_arr.clustering.statistics import (
    ANALYZED_CLUSTER_COVERAGE,
    ANALYZED_CLUSTER_ROUNDING,
    analyzed_cluster_count,
    calculate_cluster_statistics,
    export_cluster_overlap_matrix,
    export_clusters_statistics,
)
from ai_arr.config import dynamic_config
from ai_arr.utils.utils_io import ensure_output_dirs, parse_common_args, set_path
from ai_arr.utils.utils_logging import setup_logging
from ai_arr.utils.cpus import available_cpus


def add_analyzed_clusters_argument(parser):
    parser.add_argument(
        "--analyzed_clusters", type=int, default=None,
        help="number of largest HDBSCAN clusters in the overlap tables (default: the 30%% coverage "
             "count rounded up to a multiple of 5); every cluster is exported as DCDs")


def main():
    job_name = "analyze_frame_clusters"
    args = parse_common_args(job_name, configure_parser=add_analyzed_clusters_argument)
    model_path_prefix = set_path(args)
    model_prefix = os.path.basename(model_path_prefix)

    dcd_dir = os.path.join(config.plot_dir, 'dcd')
    cluster_stats_dir = os.path.join(config.plot_dir, 'cluster_stats')

    log_path = os.path.join(config.plot_dir, f"{config.model_prefix}_{job_name}.log")
    setup_logging(log_path)

    dynamic_config.real_target = args.target
    umap_embeddings, labels_dict, metadata = load_cluster_assignments(
        model_path_prefix
    )
    logging.info(
        "Loaded %s frame umap embeddings in %s dimensions.",
        len(metadata),
        umap_embeddings.shape[1],
    )
    methods = ['HDBSCAN', 'KMeans']
    for method in methods:
        if method not in labels_dict:
            raise ValueError(f"Cluster assignments do not contain {method} labels")

    pdb_path = dynamic_config.pdb_path
    # every replica of the clustering (the training replicas), each from its sorted trajectory
    replicas = sorted({int(row["traj"]) for row in metadata})
    source_dcds = {target_traj: dynamic_config.dcd_path(current_rep=target_traj) for target_traj in replicas}
    missing_sources = [
        path for path in [pdb_path, *source_dcds.values()] if not os.path.isfile(path)
    ]
    if missing_sources:
        raise FileNotFoundError(
            "Required structural input files are missing: " + ", ".join(missing_sources)
        )

    ensure_output_dirs(cluster_stats_dir)
    cluster_stats_prefix = os.path.join(cluster_stats_dir, model_prefix)

    stats_by_method = {
        method: calculate_cluster_statistics(labels_dict, metadata, method)
        for method in methods
    }

    for method in methods:
        export_clusters_statistics(
            labels_dict,
            metadata,
            method,
            cluster_stats_prefix,
            stats=stats_by_method[method],
        )

    # Get the number of clusters to write to DCD files. Include enough clusters
    # to cover more than the threshold of HDBSCAN's non-noise frames.
    threshold = ANALYZED_CLUSTER_COVERAGE
    hdbscan_stats = stats_by_method.get('HDBSCAN', [])
    k_hdbscan = analyzed_cluster_count(hdbscan_stats, threshold, round_up_to=ANALYZED_CLUSTER_ROUNDING)
    if args.analyzed_clusters is not None:
        if not k_hdbscan <= args.analyzed_clusters <= len(hdbscan_stats):
            raise ValueError(f"--analyzed_clusters {args.analyzed_clusters} must lie between the coverage "
                             f"count {k_hdbscan} and the number of clusters {len(hdbscan_stats)}")
        logging.info("Analyzing %s clusters instead of the coverage count %s", args.analyzed_clusters, k_hdbscan)
        k_hdbscan = args.analyzed_clusters
    cumulative_ratio = sum(float(stats['ratio']) for stats in hdbscan_stats[:k_hdbscan])

    logging.info(
        "Threshold set to %s. Cumulative ratio: %.4f. "
        "k_hdbscan (number of clusters for cumulative ratio > threshold): %s",
        threshold,
        cumulative_ratio,
        k_hdbscan,
    )

    for normalize_by in methods:
        export_cluster_overlap_matrix(
            labels_dict,
            metadata,
            cluster_stats_prefix,
            top_n=k_hdbscan,
            normalize_by=normalize_by,
            stats_by_method=stats_by_method,
        )

    staged_dcd_dir = tempfile.mkdtemp(
        prefix=".dcd.",
        suffix=".tmp",
        dir=config.plot_dir,
    )
    try:
        tasks = []
        for target_traj, source_dcd in source_dcds.items():
            result = extract_traj_frames_from_largest_clusters(
                labels_dict,
                metadata,
                method="HDBSCAN",
                top_k=len(hdbscan_stats),
                target_traj=target_traj,
                stats=hdbscan_stats,
            )
            clusters = [(rank, cluster["frames"]) for rank, cluster in enumerate(result["clusters"])]
            tasks.append((source_dcd, pdb_path, staged_dcd_dir, target_traj, clusters))
        logging.info("Exporting %s HDBSCAN clusters from replicas %s with %s processes",
                     len(hdbscan_stats), replicas, len(tasks))
        # VMD in forked workers crashes on Linux (Biowulf); spawn, as on macOS. Affinity gives the
        # allocation's CPUs where the platform reports it.
        cpus = available_cpus()
        with ProcessPoolExecutor(max_workers=min(len(tasks), cpus),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            for task, written in zip(tasks, pool.map(export_replica_cluster_dcds, tasks)):
                expected = {rank: len(frames) for rank, frames in task[4]}
                for rank, n in written:
                    if n != expected[rank]:
                        raise RuntimeError(f"replica {task[3]} cluster {rank}: wrote {n} of {expected[rank]} frames")
                logging.info("Replica %s: exported %s cluster DCDs (%s frames)", task[3],
                             sum(1 for _, n in written if n), sum(n for _, n in written))
        replace_output_directory(staged_dcd_dir, dcd_dir)
    finally:
        if os.path.exists(staged_dcd_dir):
            shutil.rmtree(staged_dcd_dir)


if __name__ == "__main__":
    main()
