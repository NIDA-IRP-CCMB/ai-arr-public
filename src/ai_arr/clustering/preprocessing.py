"""Preprocessing for frame-embedding clustering."""

import logging
from typing import Any

import numpy as np
from sklearn.decomposition import PCA


def run_through_pca(embeddings, pca_threshold: float, seed: int) -> Any:
    pca = PCA(random_state=seed)
    pca.fit(embeddings)
    explained = np.cumsum(pca.explained_variance_ratio_)
    n_components = np.where(explained >= pca_threshold)[0][0] + 1
    embeddings = pca.transform(embeddings)[:, :n_components]
    logging.info(f"PCA applied: retained {n_components} components for {pca_threshold:.0%} variance")
    return embeddings


def normalize_frame_embeddings(frame_embeddings, metadata):
    embeddings = np.asarray(frame_embeddings, dtype=float)
    if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        raise ValueError("Frame embeddings must be a nonempty 2D numeric array")
    if len(metadata) != embeddings.shape[0]:
        raise ValueError(
            "Frame-embedding metadata length must match the number of embedding rows"
        )
    frame_keys = set()
    for row_index, row in enumerate(metadata):
        try:
            traj = float(row["traj"])
            frame = float(row["frame"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Invalid trajectory/frame metadata at embedding row {row_index}"
            ) from exc
        if (
            not np.isfinite(traj)
            or not traj.is_integer()
            or not np.isfinite(frame)
            or not frame.is_integer()
            or frame < 0
        ):
            raise ValueError(
                f"Invalid trajectory/frame metadata at embedding row {row_index}"
            )
        frame_key = (int(traj), int(frame))
        if frame_key in frame_keys:
            raise ValueError(f"Duplicate trajectory/frame metadata: {frame_key}")
        frame_keys.add(frame_key)
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("Frame embeddings contain NaN or infinite values")

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    zero_rows = np.flatnonzero(norms[:, 0] == 0)
    if zero_rows.size:
        preview = ", ".join(str(index) for index in zero_rows[:10])
        raise ValueError(f"Frame embeddings contain zero-norm rows at indices: {preview}")
    return embeddings / norms
