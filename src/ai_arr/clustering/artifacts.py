"""Validated cluster-assignment artifact I/O."""

import logging
import os

import numpy as np
import pandas as pd

from ai_arr.clustering.statistics import calculate_cluster_statistics
from ai_arr.config import sorted_history_directory


def unsorted_trajectories(target: str, trajs, frames, history_dir=None) -> list[int]:
    """Unsorted trajectory (replica-exchange walker) of every sorted frame, from column 1 of the
    sorted histories (``<target>_rep<N>.sort.history``, one line per
    trajectory frame). A missing history or a frame beyond its end is an error, so a history
    shorter than the trajectory cannot leave frames unmapped."""
    history_dir = history_dir or sorted_history_directory(target)
    walkers = {}
    for t in sorted(set(int(t) for t in trajs)):
        path = os.path.join(history_dir, f"{target}_rep{t}.sort.history")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"sorted history not found: {path}")
        walkers[t] = pd.read_csv(path, sep=r"\s+", header=None, usecols=[1])[1].to_numpy()
    out = []
    for t, f in zip(trajs, frames):
        column = walkers[int(t)]
        if not 0 <= int(f) < len(column):
            raise ValueError(f"frame {f} of sorted replica {t} is beyond its history ({len(column)} lines)")
        out.append(int(column[int(f)]))
    return out


def save_cluster_assignments(
        umap_embeddings, labels_dict, metadata,
        model_path_prefix, target, output_path=None,
        *, map_walkers=True,
):
    """Write frame assignments, leaving walker IDs blank when mapping is disabled."""
    trajs = [m["traj"] for m in metadata]
    frames = [m["frame"] for m in metadata]

    if target and map_walkers:
        unsorted_trajs = unsorted_trajectories(target, trajs, frames)
    else:
        if map_walkers:
            logging.warning(f"Could not determine target from {model_path_prefix}. Cannot map to unsorted trajs.")
        else:
            logging.info("Skipping exchange histories. The unsorted_traj column will be empty.")
        unsorted_trajs = [None] * len(trajs)

    # Dynamically build UMAP columns
    umap_cols = {f"UMAP-{i + 1}": umap_embeddings[:, i] for i in range(umap_embeddings.shape[1])}

    # Calculate ranks for all clusters for ranking columns
    # Ranks match calculate_cluster_statistics sorting
    h_stats = calculate_cluster_statistics(labels_dict, metadata, method='HDBSCAN')
    h_rank_map = {row['cluster_id']: i for i, row in enumerate(h_stats)}
    h_labels = labels_dict['HDBSCAN']
    h_ranks = [h_rank_map.get(l, -1) for l in h_labels]  # -1 for noise

    k_stats = calculate_cluster_statistics(labels_dict, metadata, method='KMeans')
    k_rank_map = {row['cluster_id']: i for i, row in enumerate(k_stats)}
    k_labels = labels_dict['KMeans']
    k_ranks = [k_rank_map.get(l, -1) for l in k_labels]

    label_meta_dict = {
        "HDBSCAN": h_labels,
        "HDBSCAN_rank": h_ranks,
        "KMeans": k_labels,
        "KMeans_rank": k_ranks,
        "traj": trajs,
        "frame": frames,
        "unsorted_traj": unsorted_trajs,
    }

    # Add any extra labels from labels_dict if they are not HDBSCAN or KMeans
    for k in labels_dict:
        if k not in ["HDBSCAN", "KMeans"]:
            label_meta_dict[k] = labels_dict[k]

    df = pd.DataFrame({**umap_cols, **label_meta_dict})

    # Save CSV
    out_csv = (
        f"{model_path_prefix}_umap_cluster_assignments.csv"
        if output_path is None
        else os.fspath(output_path)
    )
    df.to_csv(out_csv, index=False)
    logging.info(f"Cluster assignments saved to {out_csv}.")

    return out_csv


def load_cluster_assignments(model_path_prefix):
    """
    Load UMAP embeddings, labels_dict, and metadata from saved cluster assignments CSV.

    Returns:
        umap_embeddings (np.ndarray): Loaded UMAP embedding array.
        labels_dict (dict): Dictionary of label arrays (excluding metadata).
        metadata (list): List of dicts with 'trajs' and 'frames'.
    """
    # Load the saved CSV
    in_csv = f"{model_path_prefix}_umap_cluster_assignments.csv"
    df = pd.read_csv(in_csv)
    if df.empty:
        raise ValueError(f"Cluster-assignment artifact is empty: {in_csv}")

    # Extract UMAP embeddings
    umap_cols = [col for col in df.columns if col.startswith("UMAP-")]
    required_columns = {"traj", "frame", "HDBSCAN", "KMeans"}
    missing = sorted(required_columns - set(df.columns))
    if missing:
        raise ValueError(
            f"Cluster-assignment artifact is missing required columns {missing}: {in_csv}"
        )
    if not umap_cols:
        raise ValueError(f"Cluster-assignment artifact has no UMAP columns: {in_csv}")
    try:
        umap_embeddings = df[umap_cols].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"UMAP columns must be numeric: {in_csv}") from exc
    if not np.all(np.isfinite(umap_embeddings)):
        raise ValueError(f"UMAP columns contain NaN or infinite values: {in_csv}")

    # Identify known metadata fields
    metadata_keys = {"traj", "frame", "unsorted_traj", "HDBSCAN_rank", "KMeans_rank"}

    # Extract metadata as list of dicts
    metadata = []
    frame_keys = set()
    for row_index, row in df.iterrows():
        try:
            traj_value = float(row["traj"])
            frame_value = float(row["frame"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Invalid trajectory/frame metadata at row {row_index}: {in_csv}"
            ) from exc
        if (
            not np.isfinite(traj_value)
            or not traj_value.is_integer()
            or not np.isfinite(frame_value)
            or not frame_value.is_integer()
        ):
            raise ValueError(
                f"Non-integer trajectory/frame metadata at row {row_index}: {in_csv}"
            )
        traj = int(traj_value)
        frame = int(frame_value)
        if frame < 0:
            raise ValueError(f"Negative frame index at row {row_index}: {in_csv}")
        frame_key = (traj, frame)
        if frame_key in frame_keys:
            raise ValueError(f"Duplicate trajectory/frame metadata {frame_key}: {in_csv}")
        frame_keys.add(frame_key)
        meta = {
            "traj": traj,
            "frame": frame,
        }
        if "unsorted_traj" in df.columns and pd.notnull(row["unsorted_traj"]):
            unsorted_traj = float(row["unsorted_traj"])
            if not np.isfinite(unsorted_traj) or not unsorted_traj.is_integer():
                raise ValueError(
                    f"Non-integer unsorted trajectory at row {row_index}: {in_csv}"
                )
            meta["unsorted_traj"] = int(unsorted_traj)
        metadata.append(meta)

    # Extract labels_dict (everything else except UMAP and metadata columns)
    label_cols = [
        col for col in df.columns
        if col not in umap_cols and col not in metadata_keys
    ]
    try:
        label_values = df[label_cols].to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Cluster-label columns must contain integers: {in_csv}") from exc
    if not np.all(np.isfinite(label_values)) or not np.all(
        label_values == np.rint(label_values)
    ):
        raise ValueError(f"Cluster-label columns must contain integers: {in_csv}")
    labels_dict = {
        column: label_values[:, index].astype(int)
        for index, column in enumerate(label_cols)
    }

    return umap_embeddings, labels_dict, metadata
