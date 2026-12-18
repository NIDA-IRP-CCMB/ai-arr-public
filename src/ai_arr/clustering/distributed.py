"""Validated array-job orchestration for the UMAP/HDBSCAN parameter scan."""

from __future__ import annotations

import hashlib
import itertools as it
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ai_arr.clustering.boundary_expansion import (
    NO_ELIGIBLE_STATUS,
    expansion_metadata,
    mark_boundary_expansion_complete,
    mark_boundary_expansion_no_eligible,
    prepare_boundary_expansion,
    write_parameter_grid,
)
from ai_arr.clustering.search import (
    _RESULT_KEY_COLUMNS,
    _atomic_write_dataframe,
    _atomic_write_full_precision_dataframe,
    _atomic_write_json,
    _cached_clustering_result_is_complete,
    _load_parameter_grid,
    _row_parameter_key,
    _sort_results,
    process_umap_parallel_hdbscan,
    rank_umap_hdbscan_results,
    RetainedClusteringCandidate,
    selection_population_summary,
)
from ai_arr.clustering.metrics import DEFAULT_SELECTION_POLICY, active_selection_policy
from ai_arr.clustering.timing import get_runtime_environment
from ai_arr.config import clustering_grid_template, clustering_grid_templates


ARRAY_SCHEMA_VERSION = 2
ARRAY_DIRECTORY_NAME = "clustering_array"
MANIFEST_NAME = "manifest.json"
PRIOR_ROUND_RESULTS_NAME = "prior_round_results.csv"
CANDIDATE_NAME = "selected_candidate.npz"
RECOVERY_DIRECTORY_NAME = "clustering_recovery"


class NoEligibleConfigurationError(RuntimeError):
    """No scanned row passes the production selection gates.

    ``summary`` describes the rows ranking considered, from
    ``selection_population_summary``.
    """

    def __init__(self, summary):
        super().__init__("No suitable UMAP+HDBSCAN configuration found.")
        self.summary = summary


def _require_eligible(results, ranked, n_points):
    if ranked.empty:
        raise NoEligibleConfigurationError(
            selection_population_summary(results, n_points)
        )


@dataclass(frozen=True)
class BoundaryExpansionPlan:
    """Next action for a resumable distributed boundary search."""

    action: str
    round_index: int
    manifest: dict | None = None
    hdbscan_combinations: int | None = None
    shard_indices: tuple[int, ...] = ()


def _native(value):
    return value.item() if isinstance(value, np.generic) else value


def _full_result_path(model_path_prefix):
    return Path(f"{model_path_prefix}_umap_hdbscan_full_params.csv")


def _grid_path(model_path_prefix):
    return _full_result_path(model_path_prefix).with_suffix(".json")


def _best_result_path(model_path_prefix):
    return Path(f"{model_path_prefix}_umap_hdbscan_best_params.csv")


def _array_directory(model_path_prefix, round_index=0):
    suffix = "" if round_index == 0 else f"_round_{round_index}"
    return Path(model_path_prefix).parent / f"{ARRAY_DIRECTORY_NAME}{suffix}"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def umap_groups(params):
    """Return deterministic complete UMAP configurations from a validated grid."""
    return sorted(it.product(
        params["umap_dims"],
        params["umap_n_neighbors"],
        params["umap_min_dist"],
        params["umap_metrics"],
    ))


def _policy_grid_template():
    """Return the grid template of the active selection policy."""
    name = active_selection_policy().name
    if name == DEFAULT_SELECTION_POLICY.name:
        return Path(clustering_grid_template)
    return Path(clustering_grid_templates[name])


def _parameter_source(model_path_prefix, *, refresh_from_template=False):
    run_grid = _grid_path(model_path_prefix)
    if refresh_from_template or not run_grid.is_file():
        return _policy_grid_template()
    return run_grid


def distributed_scan_plan(model_path_prefix, *, re_scan=False, extend_grid=False):
    """Return task counts and the run directory without modifying scan state."""
    params = _load_parameter_grid(_parameter_source(
        model_path_prefix,
        refresh_from_template=re_scan or extend_grid,
    ))
    hdbscan_combinations = (
        len(params["hdbscan_min_cluster_size"])
        * len(params["hdbscan_min_samples"])
        * len(params["hdbscan_metrics"])
    )
    return (
        len(umap_groups(params)),
        Path(model_path_prefix).parent,
        hdbscan_combinations,
    )


def _expected_keys(params, group):
    umap_dim, n_neighbors, min_dist, umap_metric = group
    return {
        (
            umap_dim,
            n_neighbors,
            min_dist,
            umap_metric,
            min_cluster_size,
            min_samples,
            hdbscan_metric,
        )
        for min_cluster_size, min_samples, hdbscan_metric in it.product(
            params["hdbscan_min_cluster_size"],
            params["hdbscan_min_samples"],
            params["hdbscan_metrics"],
        )
    }


def _manifest_path(model_path_prefix, round_index=0):
    return _array_directory(model_path_prefix, round_index) / MANIFEST_NAME


def _manifest_round_indices(model_path_prefix):
    indices = []
    if _manifest_path(model_path_prefix, 0).is_file():
        indices.append(0)
    parent = Path(model_path_prefix).parent
    for path in parent.glob(f"{ARRAY_DIRECTORY_NAME}_round_*/{MANIFEST_NAME}"):
        try:
            indices.append(int(path.parent.name.rsplit("_", 1)[1]))
        except ValueError:
            continue
    return sorted(set(indices))


def _read_manifest(model_path_prefix, round_index=0):
    path = _manifest_path(model_path_prefix, round_index)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load clustering array manifest {path}: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("schema_version") != ARRAY_SCHEMA_VERSION:
        raise ValueError(f"Unsupported or invalid clustering array manifest: {path}")
    return manifest


def _validate_manifest(
        model_path_prefix,
        manifest,
        embedding_path=None,
        n_points=None,
        round_index=0,
        allow_grid_metadata_change=False,
):
    if manifest.get("model_prefix") != Path(model_path_prefix).name:
        raise ValueError("Clustering array manifest belongs to a different model prefix")
    if manifest.get("round_index", 0) != round_index:
        raise ValueError("Clustering array manifest belongs to a different search round")
    grid_path = _grid_path(model_path_prefix)
    if not grid_path.is_file():
        raise ValueError("Clustering parameter grid is missing")
    if (
            not allow_grid_metadata_change
            and manifest.get("grid_sha256") != _sha256(grid_path)
    ):
        raise ValueError("Clustering parameter grid changed after the array was prepared")
    if n_points is not None and manifest.get("n_points") != n_points:
        raise ValueError(
            f"Embedding row count changed after preparation: expected "
            f"{manifest.get('n_points')}, found {n_points}"
        )
    if embedding_path is not None:
        path = Path(embedding_path)
        if manifest.get("embedding_file") != path.name:
            raise ValueError("Clustering array manifest references a different embedding file")
        if manifest.get("embedding_size") != path.stat().st_size:
            raise ValueError("Embedding file size changed after the array was prepared")


def _shard_path(model_path_prefix, index, round_index=0):
    return (
        _array_directory(model_path_prefix, round_index)
        / f"shard_{index:03d}"
        / "results.csv"
    )


def _candidate_path(model_path_prefix, index, round_index=0):
    return _shard_path(model_path_prefix, index, round_index).with_name(
        CANDIDATE_NAME
    )


def _recovery_candidate_path(model_path_prefix, group):
    umap_dim, n_neighbors, min_dist, metric = group
    distance = format(float(min_dist), ".12g").replace("-", "m").replace(".", "p")
    filename = (
        f"dim_{int(umap_dim)}_neighbors_{int(n_neighbors)}_"
        f"dist_{distance}_metric_{metric}_{CANDIDATE_NAME}"
    )
    return Path(model_path_prefix).parent / RECOVERY_DIRECTORY_NAME / filename


def _write_candidate(candidate, path):
    """Atomically persist exact arrays needed to finalize a scanned result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "key": [_native(value) for value in candidate.key],
        "silhouette": _native(candidate.silhouette),
        "modified_silhouette": _native(candidate.modified_silhouette),
        "dbcv": _native(candidate.dbcv),
        "n_clusters": _native(candidate.n_clusters),
        "result_dbcv": _native(candidate.result_dbcv),
    }
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            np.savez_compressed(
                handle,
                metadata=np.asarray(json.dumps(metadata)),
                umap_embeddings=candidate.umap_embeddings,
                labels=candidate.labels,
            )
        os.replace(temporary_path, path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def _load_candidate(path, *, n_points):
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(str(stored["metadata"].item()))
            umap_embeddings = stored["umap_embeddings"].copy()
            labels = stored["labels"].copy()
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load clustering candidate {path}: {error}") from error
    if umap_embeddings.ndim != 2 or len(umap_embeddings) != n_points:
        raise ValueError(
            f"Clustering candidate {path} has invalid UMAP shape "
            f"{umap_embeddings.shape}; expected {n_points} rows"
        )
    if labels.ndim != 1 or len(labels) != n_points:
        raise ValueError(
            f"Clustering candidate {path} has invalid label shape "
            f"{labels.shape}; expected {n_points} labels"
        )
    if not np.isfinite(umap_embeddings).all():
        raise ValueError(f"Clustering candidate {path} contains nonfinite coordinates")
    return RetainedClusteringCandidate(
        key=tuple(metadata["key"]),
        umap_embeddings=umap_embeddings,
        labels=labels,
        silhouette=metadata["silhouette"],
        modified_silhouette=metadata["modified_silhouette"],
        dbcv=metadata["dbcv"],
        n_clusters=metadata["n_clusters"],
        result_dbcv=metadata["result_dbcv"],
    )


def _candidate_matches_row(candidate, row):
    return candidate.key == _row_parameter_key(row)


def load_distributed_candidate(model_path_prefix, best_row, *, n_points):
    """Load the exact retained arrays for a selected distributed-scan row."""
    group = _row_parameter_key(best_row)[:4]
    recovery_path = _recovery_candidate_path(model_path_prefix, group)
    if recovery_path.is_file():
        candidate = _load_candidate(recovery_path, n_points=n_points)
        if _candidate_matches_row(candidate, best_row):
            return candidate

    for round_index in reversed(_manifest_round_indices(model_path_prefix)):
        manifest_path = _manifest_path(model_path_prefix, round_index)
        if not manifest_path.is_file():
            continue
        manifest = _read_manifest(model_path_prefix, round_index)
        for shard in manifest["shards"]:
            shard_group = (
                shard["umap_dim"],
                shard["n_neighbors"],
                shard["min_dist"],
                shard["umap_metric"],
            )
            if shard_group != group:
                continue
            path = _candidate_path(
                model_path_prefix,
                shard["index"],
                round_index,
            )
            if path.is_file():
                candidate = _load_candidate(path, n_points=n_points)
                if _candidate_matches_row(candidate, best_row):
                    return candidate
    return None


def carried_into_grid_extension(model_path_prefix, row, *, n_points):
    """Whether ``row`` is a complete row that a grid extension carried over
    from the scan before it. Its shard reused the row without recomputing it,
    so no retained arrays exist for it in the extension."""
    if not _manifest_path(model_path_prefix, 0).is_file():
        return False
    if "grid_extension" not in _read_manifest(model_path_prefix, 0):
        return False
    prior = pd.read_csv(_array_directory(model_path_prefix, 0) / PRIOR_ROUND_RESULTS_NAME)
    key = _row_parameter_key(row)
    return any(
        _row_parameter_key(prior_row) == key
        and _cached_clustering_result_is_complete(prior_row, n_points=n_points)
        for _, prior_row in prior.iterrows()
    )


def prune_distributed_candidates(
        model_path_prefix,
        *,
        best_row=None,
        n_points=None,
):
    """Remove temporary candidates, optionally retaining the selected one."""
    candidate_paths = []
    for round_index in _manifest_round_indices(model_path_prefix):
        array_dir = _array_directory(model_path_prefix, round_index)
        if array_dir.is_dir():
            candidate_paths.extend(array_dir.glob(f"shard_*/{CANDIDATE_NAME}"))
    recovery_dir = Path(model_path_prefix).parent / RECOVERY_DIRECTORY_NAME
    if recovery_dir.is_dir():
        candidate_paths.extend(recovery_dir.glob(f"*{CANDIDATE_NAME}"))

    retained = None
    if best_row is not None:
        if n_points is None:
            raise ValueError("n_points is required when retaining a candidate")
        for path in candidate_paths:
            candidate = _load_candidate(path, n_points=n_points)
            if retained is None and _candidate_matches_row(candidate, best_row):
                retained = path
                continue
            path.unlink()
    else:
        for path in candidate_paths:
            path.unlink()
    return retained


def _build_manifest(
        model_path_prefix,
        embedding_path,
        n_points,
        params,
        runtime_environment,
        round_index,
):
    grid_path = _grid_path(model_path_prefix)
    embedding_path = Path(embedding_path)
    groups = umap_groups(params)
    return {
        "schema_version": ARRAY_SCHEMA_VERSION,
        "round_index": round_index,
        "model_prefix": Path(model_path_prefix).name,
        "n_points": int(n_points),
        "embedding_file": embedding_path.name,
        "embedding_size": embedding_path.stat().st_size,
        "embedding_sha256": _sha256(embedding_path),
        "grid_file": grid_path.name,
        "grid_sha256": _sha256(grid_path),
        "runtime_environment": runtime_environment,
        "shards": [
            {
                "index": index,
                "umap_dim": group[0],
                "n_neighbors": group[1],
                "min_dist": group[2],
                "umap_metric": group[3],
                "expected_rows": len(_expected_keys(params, group)),
                "result_file": str(
                    _shard_path(model_path_prefix, index, round_index).relative_to(
                        _array_directory(model_path_prefix, round_index)
                    )
                ),
            }
            for index, group in enumerate(groups)
        ],
    }


def _prepare_grid_extension(model_path_prefix):
    """Start a round-0 search over the current template on top of kept results.

    Every row of the existing full-results table is snapshotted and merged back
    when the round is finalized, so rows outside the new grid are never lost.
    Returns the extension record stored in the round-0 manifest.
    """
    full_path = _full_result_path(model_path_prefix)
    grid_path = _grid_path(model_path_prefix)
    parent = Path(model_path_prefix).parent
    if not full_path.is_file():
        raise FileNotFoundError(
            f"Grid extension needs existing results at {full_path}; run an "
            "ordinary scan instead"
        )
    manifest_path = _manifest_path(model_path_prefix, 0)
    previous = _read_manifest(model_path_prefix, 0) if manifest_path.is_file() else None
    expansion_dirs = sorted(parent.glob(f"{ARRAY_DIRECTORY_NAME}_round_*"))
    if expansion_dirs or (previous is not None and "grid_extension" not in previous):
        raise FileExistsError(
            "Clustering array directories from an earlier search are present in "
            f"{parent}. Archive a completed scan stage with "
            "--clustering-array-stage archive before extending its grid, or "
            "resume an in-progress search without --extend-clustering-grid."
        )
    if previous is not None:
        # Resuming the preparation of this extension.
        return previous["grid_extension"]

    array_dir = _array_directory(model_path_prefix, 0)
    array_dir.mkdir(parents=True, exist_ok=True)
    prior_results = pd.read_csv(full_path)
    _atomic_write_full_precision_dataframe(
        prior_results,
        array_dir / PRIOR_ROUND_RESULTS_NAME,
    )
    previous_grid = (
        json.loads(grid_path.read_text(encoding="utf-8"))
        if grid_path.is_file()
        else None
    )
    _best_result_path(model_path_prefix).unlink(missing_ok=True)
    return {
        "previous_grid": previous_grid,
        "prior_result_rows": int(len(prior_results)),
    }


def prepare_distributed_scan(
        model_path_prefix,
        embedding_path,
        n_points,
        *,
        re_scan=False,
        extend_grid=False,
        round_index=0,
):
    """Snapshot the grid and isolate any resumable rows into array shards.

    ``re_scan`` discards earlier results and starts from the template.
    ``extend_grid`` also starts a new search from the template, but keeps every
    existing result: completed rows are reused, incomplete rows in the new grid
    are rescored, and rows outside it stay in the full-results table.
    """
    full_path = _full_result_path(model_path_prefix)
    best_path = _best_result_path(model_path_prefix)
    array_dir = _array_directory(model_path_prefix, round_index)
    grid_path = _grid_path(model_path_prefix)

    grid_extension = None
    if extend_grid:
        if re_scan:
            raise ValueError("--re_scan and --extend-clustering-grid are mutually exclusive")
        if round_index != 0:
            raise ValueError(
                "--extend-clustering-grid is valid only for the initial clustering round"
            )
        grid_extension = _prepare_grid_extension(model_path_prefix)
    elif re_scan:
        if round_index != 0:
            raise ValueError("--re_scan is valid only for the initial clustering round")
        full_path.unlink(missing_ok=True)
        best_path.unlink(missing_ok=True)
        old_array_dirs = [
            _array_directory(model_path_prefix, 0),
            *Path(model_path_prefix).parent.glob(
                f"{ARRAY_DIRECTORY_NAME}_round_*"
            ),
        ]
        for old_array_dir in old_array_dirs:
            if old_array_dir.exists():
                shutil.rmtree(old_array_dir)
    elif round_index == 0 and best_path.exists():
        raise FileExistsError(
            f"A completed clustering result already exists at {best_path}; "
            "use --re_scan to replace it"
        )

    new_search = re_scan or extend_grid or not grid_path.is_file()
    params = _load_parameter_grid(_parameter_source(
        model_path_prefix,
        refresh_from_template=re_scan or extend_grid,
    ))
    # A new search starts without the boundary-expansion state of the old grid
    # and records its selection policy.
    write_parameter_grid(
        params,
        grid_path,
        preserve_metadata=not (re_scan or extend_grid),
        policy_name=active_selection_policy().name if new_search else None,
    )
    manifest_path = _manifest_path(model_path_prefix, round_index)
    previous = None
    if manifest_path.exists():
        previous = _read_manifest(model_path_prefix, round_index)
    runtime_environment = (
        previous.get("runtime_environment")
        if previous and previous.get("runtime_environment")
        else get_runtime_environment()
    )
    manifest = _build_manifest(
        model_path_prefix,
        embedding_path,
        n_points,
        params,
        runtime_environment,
        round_index,
    )
    if grid_extension is not None:
        manifest["grid_extension"] = grid_extension
    if previous is not None:
        immutable_fields = (
            "model_prefix",
            "n_points",
            "embedding_file",
            "embedding_size",
            "embedding_sha256",
            "grid_sha256",
            "round_index",
            "shards",
        )
        mismatched_fields = [
            field
            for field in immutable_fields
            if previous.get(field) != manifest.get(field)
        ]
        if mismatched_fields:
            raise ValueError(
                "Existing clustering array state does not match the current grid or "
                f"embedding (mismatched fields: {', '.join(mismatched_fields)}); "
                "use --re_scan to start a replacement scan"
            )
    else:
        logging.info(
            "Clustering runtime environment: %s",
            json.dumps(runtime_environment, sort_keys=True),
        )

    array_dir.mkdir(parents=True, exist_ok=True)
    existing = pd.read_csv(full_path) if full_path.is_file() else pd.DataFrame()
    for shard in manifest["shards"]:
        shard_path = _shard_path(model_path_prefix, shard["index"], round_index)
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        if shard_path.exists() or existing.empty:
            continue
        group_rows = existing[
            (existing["umap_dim"] == shard["umap_dim"])
            & (existing["umap_n_neighbors"] == shard["n_neighbors"])
            & (existing["umap_min_dist"] == shard["min_dist"])
            & (existing["umap_metric"] == shard["umap_metric"])
        ]
        expected_keys = _expected_keys(params, (
            shard["umap_dim"],
            shard["n_neighbors"],
            shard["min_dist"],
            shard["umap_metric"],
        ))
        group_rows = group_rows[
            group_rows.apply(
                lambda row: _row_parameter_key(row) in expected_keys,
                axis=1,
            )
        ]
        if not group_rows.empty:
            _atomic_write_full_precision_dataframe(group_rows, shard_path)

    _atomic_write_json(manifest, manifest_path)
    return manifest


def _validate_partial_shard_frame(frame, params, group, path):
    missing_columns = [column for column in _RESULT_KEY_COLUMNS if column not in frame]
    if missing_columns:
        raise ValueError(f"Shard {path} is missing columns: {missing_columns}")
    keys = [_row_parameter_key(row) for _, row in frame.iterrows()]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Shard {path} contains duplicate parameter combinations")
    expected = _expected_keys(params, group)
    actual = set(keys)
    if not actual.issubset(expected):
        raise ValueError(
            f"Shard {path} contains {len(actual - expected)} unexpected combinations"
        )
    return keys


def _validate_shard_frame(frame, params, group, n_points, path):
    keys = _validate_partial_shard_frame(frame, params, group, path)
    expected = _expected_keys(params, group)
    actual = set(keys)
    if actual != expected:
        raise ValueError(
            f"Shard {path} is incomplete: missing {len(expected - actual)}, "
            f"unexpected {len(actual - expected)} combinations"
        )
    incomplete = [
        key
        for key, (_, row) in zip(keys, frame.iterrows())
        if not _cached_clustering_result_is_complete(row, n_points=n_points)
    ]
    if incomplete:
        raise ValueError(f"Shard {path} has {len(incomplete)} retryable combinations")


def _pending_shard_indices(
        model_path_prefix,
        manifest,
        n_points,
        round_index,
):
    """Return absent or retryable shards while rejecting corrupt shard state."""
    params = _load_parameter_grid(_grid_path(model_path_prefix))
    pending = []
    for shard in manifest["shards"]:
        shard_path = _shard_path(model_path_prefix, shard["index"], round_index)
        if not shard_path.is_file():
            pending.append(shard["index"])
            continue
        try:
            frame = pd.read_csv(shard_path)
        except (OSError, UnicodeError, pd.errors.ParserError) as error:
            raise ValueError(
                f"Could not load clustering shard {shard_path}: {error}"
            ) from error
        group = (
            shard["umap_dim"],
            shard["n_neighbors"],
            shard["min_dist"],
            shard["umap_metric"],
        )
        keys = _validate_partial_shard_frame(frame, params, group, shard_path)
        expected = _expected_keys(params, group)
        complete_keys = {
            key
            for key, (_, row) in zip(keys, frame.iterrows())
            if _cached_clustering_result_is_complete(row, n_points=n_points)
        }
        if complete_keys != expected:
            pending.append(shard["index"])
    return tuple(pending)


def run_distributed_shard(
        model_path_prefix,
        embedding_path,
        embedding_array,
        shard_index,
        *,
        seed,
        n_workers,
        timing=None,
        round_index=0,
):
    """Run and validate one independent UMAP-group shard."""
    manifest = _read_manifest(model_path_prefix, round_index)
    _validate_manifest(
        model_path_prefix,
        manifest,
        embedding_path=embedding_path,
        n_points=len(embedding_array),
        round_index=round_index,
    )
    shards = manifest.get("shards", [])
    if not isinstance(shard_index, int) or isinstance(shard_index, bool):
        raise ValueError("shard_index must be an integer")
    if shard_index < 0 or shard_index >= len(shards):
        raise ValueError(f"shard_index must be between 0 and {len(shards) - 1}")

    shard = shards[shard_index]
    group = (
        shard["umap_dim"],
        shard["n_neighbors"],
        shard["min_dist"],
        shard["umap_metric"],
    )
    shard_path = _shard_path(model_path_prefix, shard_index, round_index)
    params = _load_parameter_grid(_grid_path(model_path_prefix))
    if shard_path.is_file():
        try:
            frame = pd.read_csv(shard_path)
        except (OSError, UnicodeError, pd.errors.ParserError) as error:
            raise ValueError(
                f"Could not load clustering shard {shard_path}: {error}"
            ) from error
        _validate_partial_shard_frame(frame, params, group, shard_path)
    else:
        frame = pd.DataFrame()

    skip_set = {
        _row_parameter_key(row)
        for _, row in frame.iterrows()
        if _cached_clustering_result_is_complete(row, n_points=len(embedding_array))
    }

    def checkpoint(result):
        nonlocal frame
        frame = _sort_results(pd.concat(
            [frame, pd.DataFrame([result])],
            ignore_index=True,
        ).drop_duplicates(subset=_RESULT_KEY_COLUMNS, keep="last"))
        _atomic_write_full_precision_dataframe(frame, shard_path)

    group_result = process_umap_parallel_hdbscan(
        group,
        params,
        seed=seed,
        skip_set=skip_set,
        n_workers=n_workers,
        embedding_array=embedding_array,
        result_callback=checkpoint,
        timing_callback=timing.add_many if timing is not None else None,
    )
    if group_result.results:
        frame = _sort_results(pd.concat(
            [frame, pd.DataFrame(group_result.results)],
            ignore_index=True,
        ).drop_duplicates(subset=_RESULT_KEY_COLUMNS, keep="last"))
    _atomic_write_full_precision_dataframe(frame, shard_path)
    if group_result.candidate is not None:
        _write_candidate(
            group_result.candidate,
            _candidate_path(model_path_prefix, shard_index, round_index),
        )
    summary = group_result.timing_summary
    gate_summary = ",".join(
        f"{status}:{count}"
        for status, count in sorted(summary["gate_counts"].items())
    ) or "none"
    logging.info(
        "Distributed UMAP/HDBSCAN group complete: total=%.2fs UMAP=%.2fs "
        "HDBSCAN=%.2fs metrics=%.2fs combos=%d gates=%s",
        summary["total_seconds"],
        summary["umap_seconds"],
        summary["hdbscan_seconds"],
        summary["metric_seconds"],
        summary["combination_count"],
        gate_summary,
    )
    for line in group_result.log_lines:
        logging.info(line)
    _validate_shard_frame(frame, params, group, len(embedding_array), shard_path)
    return frame


def _read_validated_round_frames(
        model_path_prefix,
        embedding_path,
        n_points,
        round_index,
        allow_grid_metadata_change=False,
):
    manifest = _read_manifest(model_path_prefix, round_index)
    _validate_manifest(
        model_path_prefix,
        manifest,
        embedding_path=embedding_path,
        n_points=n_points,
        round_index=round_index,
        allow_grid_metadata_change=allow_grid_metadata_change,
    )
    if manifest.get("embedding_sha256") != _sha256(embedding_path):
        raise ValueError("Embedding contents changed after the array was prepared")

    params = _load_parameter_grid(_grid_path(model_path_prefix))
    if allow_grid_metadata_change:
        manifest_groups = [
            (
                shard["umap_dim"],
                shard["n_neighbors"],
                shard["min_dist"],
                shard["umap_metric"],
            )
            for shard in manifest["shards"]
        ]
        if manifest_groups != umap_groups(params):
            raise ValueError(
                "Current clustering grid parameters do not match the persisted "
                "array manifest"
            )
    frames = []
    for shard in manifest["shards"]:
        shard_path = _shard_path(model_path_prefix, shard["index"], round_index)
        try:
            frame = pd.read_csv(shard_path)
        except (OSError, UnicodeError, pd.errors.ParserError) as error:
            raise ValueError(f"Could not load clustering shard {shard_path}: {error}") from error
        group = (
            shard["umap_dim"],
            shard["n_neighbors"],
            shard["min_dist"],
            shard["umap_metric"],
        )
        _validate_shard_frame(frame, params, group, n_points, shard_path)
        frames.append(frame)

    merged = _sort_results(pd.concat(frames, ignore_index=True))
    expected_total = sum(shard["expected_rows"] for shard in manifest["shards"])
    if len(merged) != expected_total:
        raise ValueError(
            f"Merged clustering scan has {len(merged)} rows; expected {expected_total}"
        )
    return merged


def _merge_prior_results(merged, original, n_points):
    """Carry earlier rows into a round's results without losing rescored rows.

    For a combination in both tables, a complete prior row is preferred: it may
    carry full precision, whereas the round's copy was seeded from the
    three-decimal summary. An incomplete prior row is replaced by the round's
    rescored row. Prior rows outside the round's grid are always kept.
    """
    if original.empty:
        return merged
    round_keys = {_row_parameter_key(row) for _, row in merged.iterrows()}
    keep = [
        _row_parameter_key(row) not in round_keys
        or _cached_clustering_result_is_complete(row, n_points=n_points)
        for _, row in original.iterrows()
    ]
    return _sort_results(pd.concat(
        [merged, original[keep]],
        ignore_index=True,
    ).drop_duplicates(subset=_RESULT_KEY_COLUMNS, keep="last"))


def finalize_distributed_scan(
        model_path_prefix,
        embedding_path,
        n_points,
        *,
        round_index=0,
        write_best=True,
        allow_grid_metadata_change=False,
):
    """Validate all shards, merge them, and persist the ordinary result files.

    The merged full-results table is written even when no row is eligible, so
    a search without a winner still records every scored row.
    """
    merged = _read_validated_round_frames(
        model_path_prefix,
        embedding_path,
        n_points,
        round_index,
        allow_grid_metadata_change=allow_grid_metadata_change,
    )
    prior_path = _array_directory(model_path_prefix, round_index) / PRIOR_ROUND_RESULTS_NAME
    # Expansion rounds, and a round 0 that extends a grid, carry earlier rows.
    if round_index > 0 or prior_path.is_file():
        full_path = _full_result_path(model_path_prefix)
        original = (
            pd.read_csv(prior_path)
            if prior_path.is_file()
            else pd.read_csv(full_path) if full_path.is_file() else pd.DataFrame()
        )
        merged = _merge_prior_results(merged, original, n_points)

    ranked = rank_umap_hdbscan_results(merged, n_points=n_points)
    _atomic_write_dataframe(merged, _full_result_path(model_path_prefix))
    if ranked.empty:
        _best_result_path(model_path_prefix).unlink(missing_ok=True)
    _require_eligible(merged, ranked, n_points)
    if write_best:
        _atomic_write_dataframe(ranked, _best_result_path(model_path_prefix))
    return merged, ranked


def restore_distributed_scan_results(
        model_path_prefix,
        embedding_path,
        n_points,
):
    """Rebuild completed result tables from immutable array-shard outputs."""
    rounds = _manifest_round_indices(model_path_prefix)
    if not rounds:
        raise FileNotFoundError("No distributed clustering manifests are available")
    round_index = rounds[-1]
    return finalize_distributed_scan(
        model_path_prefix,
        embedding_path,
        n_points,
        round_index=round_index,
        allow_grid_metadata_change=True,
    )


def _require_restorable_scan(model_path_prefix):
    """Explain how to restore archived shards before a legacy recovery."""
    if not _manifest_round_indices(model_path_prefix):
        raise FileNotFoundError(
            "Legacy clustering recovery needs the distributed scan shards, but no "
            f"{ARRAY_DIRECTORY_NAME}*/{MANIFEST_NAME} is present. If the scan was "
            f"archived, extract {ARRAY_DIRECTORY_NAME}*/ from "
            f"{Path(model_path_prefix).name}_clustering_scan.tar.gz into "
            f"{Path(model_path_prefix).parent} first."
        )


def recover_distributed_candidate(
        model_path_prefix,
        embedding_path,
        embedding_array,
        *,
        seed,
        n_workers,
        timing=None,
):
    """Recover an exact winner from a legacy scan after restoring its shards,
    or a winner carried into a grid extension (``carried_into_grid_extension``).

    The persisted combined tables are rebuilt before any reevaluation so a
    retry never incorporates rows written by an earlier recovery attempt.
    """
    _require_restorable_scan(model_path_prefix)
    recovery_dir = Path(model_path_prefix).parent / RECOVERY_DIRECTORY_NAME
    results, _ranked = restore_distributed_scan_results(
        model_path_prefix,
        embedding_path,
        len(embedding_array),
    )
    if recovery_dir.exists():
        shutil.rmtree(recovery_dir)
    prune_distributed_candidates(model_path_prefix)

    seen_groups = set()
    umap_group_count = len(results[_RESULT_KEY_COLUMNS[:4]].drop_duplicates())
    for _attempt in range(umap_group_count):
        ranked = rank_umap_hdbscan_results(results, n_points=len(embedding_array))
        _require_eligible(results, ranked, len(embedding_array))
        best_row = ranked.iloc[0]
        candidate = load_distributed_candidate(
            model_path_prefix,
            best_row,
            n_points=len(embedding_array),
        )
        if candidate is not None:
            _atomic_write_dataframe(results, _full_result_path(model_path_prefix))
            _atomic_write_dataframe(ranked, _best_result_path(model_path_prefix))
            return candidate

        group = _row_parameter_key(best_row)[:4]
        if group in seen_groups:
            raise RuntimeError(
                "Clustering candidate recovery revisited a UMAP group without "
                "producing the selected artifact"
            )
        seen_groups.add(group)
        group_mask = pd.Series(True, index=results.index)
        for column, value in zip(_RESULT_KEY_COLUMNS[:4], group):
            group_mask &= results[column] == value
        allowed_keys = {
            _row_parameter_key(row)
            for _, row in results[group_mask].iterrows()
        }
        logging.info(
            "Recovering exact selected arrays by reevaluating %d combinations "
            "for UMAP%s",
            len(allowed_keys),
            group,
        )
        group_result = process_umap_parallel_hdbscan(
            group,
            params={},
            seed=seed,
            skip_set=set(),
            n_workers=n_workers,
            embedding_array=embedding_array,
            timing_callback=timing.add_many if timing is not None else None,
            allowed_keys=allowed_keys,
        )
        if group_result.candidate is None:
            raise RuntimeError(
                f"Reevaluated UMAP group {group} produced no accepted candidate"
            )
        _write_candidate(
            group_result.candidate,
            _recovery_candidate_path(model_path_prefix, group),
        )
        results = _sort_results(pd.concat(
            [results[~group_mask], pd.DataFrame(group_result.results)],
            ignore_index=True,
        ))

    raise RuntimeError(
        "Could not stabilize a selected clustering candidate after reevaluating "
        f"{umap_group_count} UMAP groups"
    )


def boundary_expansion_state(model_path_prefix):
    """Describe whether a completed model can continue boundary expansion."""
    metadata = expansion_metadata(_grid_path(model_path_prefix))
    if metadata is not None:
        status = metadata.get("status", "prepared")
        if status in ("exhausted", "capped"):
            # A terminal search whose final clustering has not run yet still
            # needs its coordinator, which hands it to the finalize stage.
            if metadata.get("finalized_selected_round") != metadata.get("selected_round"):
                return "needed"
            return "complete"
        if status == "complete":
            return "needed"
        return status
    if (
            _full_result_path(model_path_prefix).is_file()
            and _best_result_path(model_path_prefix).is_file()
            and _grid_path(model_path_prefix).is_file()
    ):
        return "needed"
    if _manifest_path(model_path_prefix, 0).is_file() and _grid_path(model_path_prefix).is_file():
        manifest = _read_manifest(model_path_prefix, 0)
        if not _pending_shard_indices(model_path_prefix, manifest, manifest["n_points"], 0):
            # A completed initial scan whose coordinator has not finished.
            return "needed"
    return "unavailable"


def prepare_distributed_boundary_expansion(
        model_path_prefix,
        embedding_path,
        n_points,
):
    """Complete any pending round and prepare the next resumable array.

    An initial search in which no row passes the selection gates is recorded
    as terminal, with a summary of the rows ranking considered, instead of
    failing.
    """
    grid_path = _grid_path(model_path_prefix)
    metadata = expansion_metadata(grid_path)
    if metadata is not None and metadata.get("status") == NO_ELIGIBLE_STATUS:
        return BoundaryExpansionPlan(NO_ELIGIBLE_STATUS, 0)
    current_results = None
    if metadata is not None and metadata.get("status") == "prepared":
        round_index = metadata["rounds"][-1]["round_index"]
        manifest = prepare_distributed_scan(
            model_path_prefix,
            embedding_path,
            n_points,
            round_index=round_index,
        )
        pending_indices = _pending_shard_indices(
            model_path_prefix,
            manifest,
            n_points,
            round_index,
        )
        if pending_indices:
            params = _load_parameter_grid(grid_path)
            hdbscan_combinations = (
                len(params["hdbscan_min_cluster_size"])
                * len(params["hdbscan_min_samples"])
                * len(params["hdbscan_metrics"])
            )
            return BoundaryExpansionPlan(
                "scan",
                round_index,
                manifest,
                hdbscan_combinations,
                pending_indices,
            )

        prior_path = _array_directory(
            model_path_prefix,
            round_index,
        ) / PRIOR_ROUND_RESULTS_NAME
        prior_results = pd.read_csv(prior_path)
        current_results, ranked = finalize_distributed_scan(
            model_path_prefix,
            embedding_path,
            n_points,
            round_index=round_index,
        )
        best_row = ranked.iloc[0]
        prior_keys = {
            _row_parameter_key(row)
            for _, row in prior_results.iterrows()
        }
        selected_round = metadata.get("selected_round")
        if _row_parameter_key(best_row) not in prior_keys:
            selected_round = round_index
        if selected_round is None:
            selected_round = 0
        mark_boundary_expansion_complete(
            grid_path,
            round_index=round_index,
            selected_round=selected_round,
        )
        metadata = expansion_metadata(grid_path)
    if metadata is None:
        try:
            if _manifest_path(model_path_prefix, 0).is_file():
                initial_results, ranked = finalize_distributed_scan(
                    model_path_prefix,
                    embedding_path,
                    n_points,
                    round_index=0,
                    write_best=False,
                )
            else:
                full_path = _full_result_path(model_path_prefix)
                if not full_path.is_file():
                    raise FileNotFoundError(
                        f"Initial clustering results are missing: {full_path}"
                    )
                initial_results = pd.read_csv(full_path)
                ranked = rank_umap_hdbscan_results(
                    initial_results,
                    n_points=n_points,
                )
                _require_eligible(initial_results, ranked, n_points)
        except NoEligibleConfigurationError as error:
            mark_boundary_expansion_no_eligible(grid_path, error.summary)
            logging.warning(
                "No configuration passes the selection gates: %s",
                json.dumps(error.summary, sort_keys=True),
            )
            return BoundaryExpansionPlan(NO_ELIGIBLE_STATUS, 0)
        selected_round = 0
        finalized_selected_round = None
        current_results = initial_results
    else:
        if current_results is None:
            if _manifest_round_indices(model_path_prefix):
                current_results, ranked = restore_distributed_scan_results(
                    model_path_prefix,
                    embedding_path,
                    n_points,
                )
            else:
                current_results = pd.read_csv(_full_result_path(model_path_prefix))
                ranked = rank_umap_hdbscan_results(
                    current_results,
                    n_points=n_points,
                )
                _require_eligible(current_results, ranked, n_points)
        selected_round = metadata.get("selected_round")
        if selected_round is None:
            prior_path = _array_directory(
                model_path_prefix,
                1,
            ) / PRIOR_ROUND_RESULTS_NAME
            if prior_path.is_file():
                prior = pd.read_csv(prior_path)
                prior_keys = {
                    _row_parameter_key(row)
                    for _, row in prior.iterrows()
                }
                selected_round = (
                    0 if _row_parameter_key(ranked.iloc[0]) in prior_keys else 1
                )
            else:
                selected_round = int(metadata.get("completed_rounds", 0))
        finalized_selected_round = metadata.get("finalized_selected_round")
        if (
                finalized_selected_round is None
                and metadata.get("migrated_from_schema_version") == 1
        ):
            if metadata.get("migrated_from_status") == "complete":
                finalized_selected_round = selected_round
            elif metadata.get("migrated_from_status") == "prepared":
                finalized_selected_round = 0

    best_row = ranked.iloc[0]
    prune_distributed_candidates(
        model_path_prefix,
        best_row=best_row,
        n_points=n_points,
    )
    params = _load_parameter_grid(grid_path)
    _expanded, _changes, next_round = prepare_boundary_expansion(
        params,
        best_row,
        grid_path,
        selected_round=selected_round,
        finalized_selected_round=finalized_selected_round,
        evaluated=current_results,
    )
    metadata = expansion_metadata(grid_path)
    if next_round is None:
        # The finalize stage of a terminal search reads the persisted ranking;
        # a round 0 that ends without expansion has not written it yet.
        _atomic_write_dataframe(ranked, _best_result_path(model_path_prefix))
        action = (
            "finalize"
            if metadata.get("selected_round")
            != metadata.get("finalized_selected_round")
            else "complete"
        )
        return BoundaryExpansionPlan(
            action,
            int(metadata.get("completed_rounds", 0)),
        )

    round_dir = _array_directory(model_path_prefix, next_round)
    round_dir.mkdir(parents=True, exist_ok=True)
    prior_path = round_dir / PRIOR_ROUND_RESULTS_NAME
    if not prior_path.is_file():
        _atomic_write_full_precision_dataframe(current_results, prior_path)
    _best_result_path(model_path_prefix).unlink(missing_ok=True)

    manifest = prepare_distributed_scan(
        model_path_prefix,
        embedding_path,
        n_points,
        round_index=next_round,
    )
    params = _load_parameter_grid(grid_path)
    hdbscan_combinations = (
        len(params["hdbscan_min_cluster_size"])
        * len(params["hdbscan_min_samples"])
        * len(params["hdbscan_metrics"])
    )
    pending_indices = _pending_shard_indices(
        model_path_prefix,
        manifest,
        n_points,
        next_round,
    )
    if not pending_indices:
        raise RuntimeError(
            f"Boundary-expansion round {next_round} introduced no pending shards"
        )
    return BoundaryExpansionPlan(
        "scan",
        next_round,
        manifest,
        hdbscan_combinations,
        pending_indices,
    )
