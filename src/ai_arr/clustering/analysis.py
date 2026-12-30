"""Reusable cluster-analysis and trajectory-export operations."""

import os
import shutil
import uuid
from pathlib import Path

import numpy as np
from vmd import molecule


def extract_traj_frames_from_largest_clusters(
        labels_dict,
        metadata,
        method="HDBSCAN",
        top_k=3,
        target_traj=None,
        stats=None,
):
    """
    Find the largest N clusters and extract (indices, trajs, frames) for each.

    Args:
        labels_dict: dict like {"HDBSCAN": np.ndarray(...), "KMeans": np.ndarray(...)}
        metadata: list[dict], each with keys {"traj": int, "frame": int}
        method: "HDBSCAN" or "KMeans"
        top_k: number of largest clusters to return
        target_traj: if int, keep only rows from this traj inside each cluster

    Returns:
        result: dict with keys:
            - "method": method name (uppercased)
            - "cluster_labels": list of chosen cluster labels (largest → smaller)
            - "clusters": list of dicts (one per cluster) with:
                * "label": cluster label
                * "total_size": total size of this cluster (all trajs)
                * "filtered_size": size after optional traj filter
                * "indices": indices of selected rows (filtered if target_traj is set)
                * "trajs": traj ids for those rows (parallel to indices)
                * "frames": frame ids for those rows (parallel to indices)
    """
    if method not in labels_dict:
        raise ValueError(f"Unknown method '{method}'. Available: {list(labels_dict.keys())}")

    labels = np.asarray(labels_dict[method])
    if labels.ndim != 1:
        raise ValueError("labels array must be 1D")

    # Vectorize metadata columns for fast filtering
    traj_arr = np.array([int(m["traj"]) for m in metadata], dtype=int)
    frame_arr = np.array([int(m["frame"]) for m in metadata], dtype=int)
    if traj_arr.shape[0] != labels.shape[0]:
        raise ValueError("metadata length must match labels length")

    # Determine top cluster labels: prefer provided stats (already sorted),
    # otherwise compute by counting labels here.
    if stats is not None and len(stats) > 0:
        # stats from calculate_cluster_statistics already excludes HDBSCAN noise (-1) and sorted by size desc
        top_labels = [int(row['cluster_id']) for row in stats[:min(top_k, len(stats))]]
    else:
        # For HDBSCAN: ignore noise (-1) when ranking; for KMeans: use all labels
        if method == "HDBSCAN":
            mask_rank = labels != -1
            if not np.any(mask_rank):
                raise ValueError("No clustered points (all noise) for HDBSCAN.")
            rank_labels = labels[mask_rank]
        else:
            rank_labels = labels

        uniq, counts = np.unique(rank_labels, return_counts=True)
        # Sort by counts descending, then by labels ascending for stability
        order = np.lexsort((uniq, -counts))
        top_labels = [int(uniq[i]) for i in order[:min(top_k, len(uniq))]]

    clusters = []
    for lbl in top_labels:
        idx_all = np.where(labels == lbl)[0]  # all members of this cluster
        total_size = int(idx_all.size)

        # Optional: filter to a specific trajectory inside the cluster
        if target_traj is not None:
            keep = traj_arr[idx_all] == int(target_traj)
            idx = idx_all[keep]
        else:
            idx = idx_all

        clusters.append({
            "label": int(lbl),
            "total_size": total_size,
            "filtered_size": int(idx.size),
            "indices": idx.tolist(),
            "trajs": traj_arr[idx].tolist(),
            "frames": frame_arr[idx].tolist(),
        })

    return {
        "method": method,
        "cluster_labels": top_labels,
        "clusters": clusters,
    }


def export_cluster_dcd(dcd_file, export_dcd_file, indices, pdb_file, verbose=False):
    if len(indices) <= 0:
        return 0
    for source_path, label in ((dcd_file, "DCD"), (pdb_file, "PDB")):
        if not os.path.isfile(source_path):
            raise FileNotFoundError(f"Source {label} file not found: {source_path}")
    frame_indices = [int(index) for index in indices]
    if any(index < 0 for index in frame_indices):
        raise ValueError("DCD frame indices must be nonnegative")

    top_pdb = None
    try:
        top_pdb = molecule.load('pdb', pdb_file)
        if verbose:
            print(f'load into molecule {top_pdb} {len(frame_indices)} frames')
        for index in frame_indices:
            molecule.read(
                top_pdb, "dcd", dcd_file,
                first=index, last=index, stride=1, waitfor=-1,
            )

        loaded_frames = molecule.numframes(top_pdb) - 1
        if loaded_frames != len(frame_indices):
            raise RuntimeError(
                f"Requested {len(frame_indices)} frames from {dcd_file}, "
                f"but VMD loaded {loaded_frames}"
            )
        molecule.write(top_pdb, "dcd", export_dcd_file, first=1, stride=1)
    finally:
        if top_pdb is not None:
            molecule.delete(top_pdb)
    return len(frame_indices)


def export_replica_cluster_dcds(task) -> list[tuple[int, int]]:
    """Export the frames of every cluster in one replica (``rep``) to the cluster DCD layout under
    ``staged_dir`` (``ai_arr.clustering.dcd_layout``). ``task`` is ``(source_dcd, pdb_file,
    staged_dir, rep, [(cluster rank, frames), ...])``; a cluster without frames in the replica gets
    no file. Runs in a worker process; returns ``(cluster, frames written)`` per cluster."""
    from ai_arr.clustering.dcd_layout import cluster_dcd_path

    source_dcd, pdb_file, staged_dir, rep, clusters = task
    written = []
    for cluster, frames in clusters:
        if not frames:
            written.append((cluster, 0))
            continue
        path = cluster_dcd_path(staged_dir, cluster, rep)
        path.parent.mkdir(parents=True, exist_ok=True)
        written.append((cluster, export_cluster_dcd(source_dcd, str(path), frames, pdb_file)))
    return written


def replace_output_directory(staged_dir: str, destination_dir: str) -> None:
    staged = Path(staged_dir)
    destination = Path(destination_dir)
    backup = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.backup")
    had_destination = destination.exists()
    if had_destination:
        os.replace(destination, backup)
    try:
        os.replace(staged, destination)
    except Exception:
        if had_destination and backup.exists():
            os.replace(backup, destination)
        raise
    if backup.exists():
        shutil.rmtree(backup)
