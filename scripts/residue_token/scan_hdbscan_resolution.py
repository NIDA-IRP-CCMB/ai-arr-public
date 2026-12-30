"""Score an uncapped HDBSCAN resolution grid on one fixed UMAP embedding.

By default the embedding uses the UMAP settings of the model's robust
selection. Every configuration receives silhouette, modified silhouette, and
DBCV regardless of the production gates; the gate that production would have
applied is recorded in ``production_gate``. Output:
``<run>/clustering_resolution/<model>_hdbscan_resolution_<tag>.csv``, where the
tag names the seed and, for a single configuration (one Slurm array task),
also that configuration.
"""

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

import ai_arr.config as config
from ai_arr.clustering.preprocessing import normalize_frame_embeddings
from ai_arr.clustering.resolution_scan import resolution_scan
from ai_arr.clustering.search import _atomic_write_dataframe
from ai_arr.clustering.stability import _best_output_path
from ai_arr.config import seed as config_seed
from ai_arr.utils.utils_io import parse_common_args, set_path
from ai_arr.utils.utils_logging import setup_logging
from ai_arr.utils.utils_tae import load_embeddings_from_csv

RESOLUTION_DIRECTORY_NAME = "clustering_resolution"
_DECIMALS = {"noise_ratio": 3, "silhouette": 4, "m_silhouette": 4, "dbcv": 4, "seconds": 1}


def configure_parser(parser):
    parser.add_argument("--seed", type=int, default=config_seed, help="UMAP random seed")
    parser.add_argument(
        "--min-cluster-sizes", type=int, nargs="+", default=[10, 12, 15, 20, 25, 30],
    )
    parser.add_argument("--min-samples", type=int, nargs="+", default=[10, 15, 20, 25])
    parser.add_argument("--hdbscan-metrics", nargs="+", default=["euclidean"])
    parser.add_argument(
        "--umap",
        nargs=4,
        metavar=("DIM", "NEIGHBORS", "MIN_DIST", "METRIC"),
        help="UMAP settings; default: the robust selection's settings",
    )
    parser.add_argument("--resolution-workers", type=int, default=1)
    parser.add_argument(
        "--save-labels",
        action="store_true",
        help="Also write each configuration's HDBSCAN labels with traj and frame",
    )


def _umap_parameters(args, model_path_prefix):
    if args.umap:
        dim, neighbors, min_dist, metric = args.umap
        return int(dim), int(neighbors), float(min_dist), metric
    best_path = _best_output_path(model_path_prefix)
    if not best_path.is_file():
        raise FileNotFoundError(
            f"{best_path.name} is missing; pass --umap or complete robust selection"
        )
    best = pd.read_csv(best_path).iloc[0]
    return (
        int(best["umap_dim"]),
        int(best["umap_n_neighbors"]),
        float(best["umap_min_dist"]),
        str(best["umap_metric"]),
    )


def output_tag(args):
    """Name one scan's outputs by seed and, if it is a single configuration, by it."""
    tag = f"seed_{args.seed}"
    if len(args.min_cluster_sizes) == len(args.min_samples) == len(args.hdbscan_metrics) == 1:
        tag += (
            f"_mcs_{args.min_cluster_sizes[0]}_ms_{args.min_samples[0]}"
            f"_{args.hdbscan_metrics[0]}"
        )
    return tag


def labels_key(min_cluster_size, min_samples, metric):
    """Name one configuration's labels inside the labels archive."""
    return f"mcs_{min_cluster_size}_ms_{min_samples}_{metric}"


def write_labels(path, labels, metadata, umap_parameters, seed):
    """Write each configuration's labels with the frame identities they label."""
    arrays = {labels_key(*key): value for key, value in labels.items()}
    arrays["traj"] = np.asarray([item["traj"] for item in metadata], dtype=np.int64)
    arrays["frame"] = np.asarray([item["frame"] for item in metadata], dtype=np.int64)
    arrays["seed"] = np.asarray(seed, dtype=np.int64)
    arrays["umap"] = np.asarray([str(value) for value in umap_parameters])
    if any(len(value) != len(metadata) for key, value in labels.items()):
        raise ValueError("Labels and frame metadata have different lengths")
    temporary = path.with_name(f".{path.name}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def main():
    job_name = "scan_hdbscan_resolution"
    args = parse_common_args(job_name, configure_parser=configure_parser)
    model_path_prefix = Path(set_path(args))
    output_dir = Path(config.plot_dir) / RESOLUTION_DIRECTORY_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = output_tag(args)
    setup_logging(os.fspath(output_dir / f"{model_path_prefix.name}_{job_name}_{tag}.log"))

    umap_parameters = _umap_parameters(args, model_path_prefix)
    embeddings, metadata = load_embeddings_from_csv(f"{model_path_prefix}_frame_embeddings.csv.gz")
    embeddings = normalize_frame_embeddings(embeddings, metadata)
    logging.info(
        "Resolution scan: UMAP %s, seed %d, min_cluster_size %s, min_samples %s, metrics %s",
        umap_parameters, args.seed, args.min_cluster_sizes, args.min_samples,
        args.hdbscan_metrics,
    )
    result = resolution_scan(
        embeddings,
        umap_parameters,
        args.seed,
        args.min_cluster_sizes,
        args.min_samples,
        args.hdbscan_metrics,
        n_workers=args.resolution_workers,
        return_labels=args.save_labels,
    )
    table, labels = result if args.save_labels else (result, None)
    output = output_dir / f"{model_path_prefix.name}_hdbscan_resolution_{tag}.csv"
    _atomic_write_dataframe(table, output, extra_float_decimals=_DECIMALS)
    logging.info("Wrote %s (%d configurations)", output, len(table))
    if labels is not None:
        labels_output = output.with_name(f"{output.stem}_labels.npz")
        write_labels(labels_output, labels, metadata, umap_parameters, args.seed)
        logging.info("Wrote %s", labels_output)


if __name__ == "__main__":
    main()
