"""Repeated-seed robustness selection built on a completed UMAP/HDBSCAN scan.

The stage reads the completed broad-scan artifacts and never writes them. Its
resumable work state lives in ``clustering_stability/`` beside the model
outputs, and its final products use distinct ``*_stability_*`` and
``*_robust_*`` names so the broad selection and its assignments stay intact.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import multiprocessing as mp
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from ai_arr.clustering.artifacts import save_cluster_assignments
from ai_arr.clustering.boundary_expansion import (
    MAX_EXPANSION_ROUNDS,
    expand_parameter_grid,
    expansion_metadata,
)
from ai_arr.clustering.distributed import (
    _load_candidate,
    _sha256,
    _write_candidate,
)
from ai_arr.clustering.search import (
    _RESULT_KEY_COLUMNS,
    _atomic_write_dataframe,
    _atomic_write_full_precision_dataframe,
    _atomic_write_json,
    _evaluate_hdbscan_configuration,
    _evaluate_hdbscan_worker,
    _fit_umap,
    _initialize_cluster_worker,
    _load_parameter_grid,
    _parameter_sort_key,
    _row_parameter_key,
    RetainedClusteringCandidate,
    compute_kmeans,
    rank_umap_hdbscan_results,
)
from ai_arr.clustering.metrics import (
    DEFAULT_SELECTION_POLICY,
    activate_selection_policy,
    active_selection_policy,
)
from ai_arr.clustering.timing import timing_record
from ai_arr.config import seed as config_seed


STABILITY_SCHEMA_VERSION = 2
STABILITY_DIRECTORY_NAME = "clustering_stability"
STABILITY_MANIFEST_NAME = "manifest.json"
DEFAULT_STABILITY_SEEDS = tuple(range(42, 52))
DEFAULT_UMAP_GROUP_COUNT = 5
DEFAULT_HDBSCAN_CONFIGS_PER_GROUP = 3
DEFAULT_REQUIRED_PASSES = 8

_UMAP_GROUP_COLUMNS = _RESULT_KEY_COLUMNS[:4]
_RANKING_COLUMNS = ["median_dbcv", "lower_quartile_dbcv", "mean_clustered_ari"]
# Stability statistics are rounded to this many decimals before they are
# compared or stored; smaller differences are not meaningful and count as ties.
STABILITY_METRIC_DECIMALS = 4
# Decimal places of the human-facing summary tables: compared statistics keep
# their comparison precision, the others the three decimals of the broad tables.
_SUMMARY_FLOAT_DECIMALS = {
    "broad_dbcv": 3,
    "pass_rate": 3,
    "median_dbcv": STABILITY_METRIC_DECIMALS,
    "lower_quartile_dbcv": STABILITY_METRIC_DECIMALS,
    "mean_clustered_ari": STABILITY_METRIC_DECIMALS,
    "mean_clustered_fraction": 3,
    "mean_noise_jaccard": 3,
    "representative_mean_clustered_ari": STABILITY_METRIC_DECIMALS,
    "representative_dbcv": 3,
    "representative_noise_ratio": 3,
}
_STABILITY_WORKER_EMBEDDING = None
_STABILITY_WORKER_PREFIX = None
_STABILITY_WORKER_MANIFEST = None


@dataclass(frozen=True)
class StabilityPlan:
    """Resumable work required for one robustness-selection run."""

    shard_count: int
    run_directory: Path
    pending_indices: tuple[int, ...]
    max_shard_configurations: int


def _full_results_path(model_path_prefix):
    return Path(f"{model_path_prefix}_umap_hdbscan_full_params.csv")


def _grid_path(model_path_prefix):
    return Path(f"{model_path_prefix}_umap_hdbscan_full_params.json")


def _broad_best_path(model_path_prefix):
    return Path(f"{model_path_prefix}_umap_hdbscan_best_params.csv")


def _broad_assignments_path(model_path_prefix):
    return Path(f"{model_path_prefix}_umap_cluster_assignments.csv")


def _stability_directory(model_path_prefix):
    return Path(model_path_prefix).parent / STABILITY_DIRECTORY_NAME


def _manifest_path(model_path_prefix):
    return _stability_directory(model_path_prefix) / STABILITY_MANIFEST_NAME


def _shortlist_path(model_path_prefix):
    return _stability_directory(model_path_prefix) / "shortlist.csv"


def _shard_directory(model_path_prefix, shard_index):
    return _stability_directory(model_path_prefix) / f"shard_{shard_index:03d}"


def _shard_runs_path(model_path_prefix, shard_index):
    return _shard_directory(model_path_prefix, shard_index) / "runs.csv"


def _shard_labels_path(model_path_prefix, shard_index):
    return _shard_directory(model_path_prefix, shard_index) / "labels.npz"


def _runs_output_path(model_path_prefix):
    return Path(f"{model_path_prefix}_umap_hdbscan_stability_runs.csv")


def _summary_output_path(model_path_prefix):
    return Path(f"{model_path_prefix}_umap_hdbscan_stability_summary.csv")


def _labels_output_path(model_path_prefix):
    return Path(f"{model_path_prefix}_umap_hdbscan_stability_labels.npz")


def _best_output_path(model_path_prefix):
    return Path(f"{model_path_prefix}_umap_hdbscan_robust_best_params.csv")


def _candidate_output_path(model_path_prefix):
    return Path(f"{model_path_prefix}_umap_hdbscan_robust_candidate.npz")


def robust_assignments_path(model_path_prefix):
    """Return the robust-selection assignment table beside the broad one."""
    return Path(f"{model_path_prefix}_umap_robust_cluster_assignments.csv")


def require_consistent_walker_mapping(model_path_prefix, *, map_walkers):
    """Protect existing walker IDs and keep both assignment tables in the same mode."""
    for path in (_broad_assignments_path(model_path_prefix), robust_assignments_path(model_path_prefix)):
        if not path.exists():
            continue
        walkers = pd.read_csv(path, usecols=["unsorted_traj"], keep_default_na=False)["unsorted_traj"]
        if walkers.empty or (walkers.ne("") != map_walkers).any():
            raise ValueError(
                f"Walker IDs in {path} conflict with the requested assignment export. "
                "Use the same --no-exchange-history setting for all stages of a run "
                "or choose a different run prefix."
            )


def _stability_output_paths(model_path_prefix):
    return (
        _runs_output_path(model_path_prefix),
        _summary_output_path(model_path_prefix),
        _labels_output_path(model_path_prefix),
        _best_output_path(model_path_prefix),
        _candidate_output_path(model_path_prefix),
        robust_assignments_path(model_path_prefix),
    )


def stability_selection_outputs_exist(model_path_prefix):
    """Return whether every robust-selection output has been written."""
    return all(path.is_file() for path in _stability_output_paths(model_path_prefix))


def reset_stability_selection(model_path_prefix):
    """Remove stability state derived from a scan that is being replaced."""
    stability_dir = _stability_directory(model_path_prefix)
    if stability_dir.exists():
        shutil.rmtree(stability_dir)
    for path in _stability_output_paths(model_path_prefix):
        path.unlink(missing_ok=True)


_SHORTLIST_KEY_COLUMNS = ("candidate_id", "umap_group_index", "umap_dim", "umap_n_neighbors", "umap_min_dist",
                          "umap_metric", "hdbscan_min_cluster_size", "hdbscan_min_samples", "hdbscan_metric")


def _shortlist_keys(table):
    return [
        tuple(round(float(value), 6) if column == "umap_min_dist" else
              (value if isinstance(value, str) else int(value)) for column, value in zip(_SHORTLIST_KEY_COLUMNS, row))
        for row in table[list(_SHORTLIST_KEY_COLUMNS)].itertuples(index=False, name=None)
    ]


def stability_outputs_follow_scan(model_path_prefix, *, n_points):
    """Whether the robust-selection outputs still describe the broad scan: the shortlist their summary
    records is the one ``select_stability_shortlist`` draws from the current full-parameter table.
    ``None`` when there are no robust-selection outputs. A grid extension that adds no configuration
    to the shortlist leaves them valid; one that does makes them stale."""
    if not stability_selection_outputs_exist(model_path_prefix):
        return None
    summary = pd.read_csv(_summary_output_path(model_path_prefix))
    results = pd.read_csv(_full_results_path(model_path_prefix))
    return _shortlist_keys(summary) == _shortlist_keys(select_stability_shortlist(results, n_points=n_points))


def _atomic_write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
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
            np.savez_compressed(handle, **arrays)
        os.replace(temporary_path, path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def _grid_parameters_sha256(grid_path):
    """Hash grid values only, so workflow metadata updates do not invalidate state."""
    params = _load_parameter_grid(grid_path)
    encoded = json.dumps(params, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def require_completed_broad_scan(model_path_prefix):
    """Validate the completed broad scan that stability selection builds on.

    Returns the broad winner's parameter key. Boundary expansion must be at its
    stopping condition: recorded as exhausted or capped, or recorded as complete
    with a winner for which the expansion rule proposes no further grid change.
    The check only reads the broad-scan artifacts.
    """
    model_path_prefix = Path(model_path_prefix)
    required = (
        _full_results_path(model_path_prefix),
        _grid_path(model_path_prefix),
        _broad_best_path(model_path_prefix),
        _broad_assignments_path(model_path_prefix),
    )
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Stability selection requires a completed broad clustering run; "
            f"missing: {', '.join(missing)}"
        )

    grid_path = _grid_path(model_path_prefix)
    params = _load_parameter_grid(grid_path)
    best_row = pd.read_csv(_broad_best_path(model_path_prefix)).iloc[0]
    metadata = expansion_metadata(grid_path)
    status = None if metadata is None else metadata.get("status")
    if status == "complete":
        completed_rounds = int(metadata.get("completed_rounds", 0))
        full_results = _full_results_path(model_path_prefix)
        evaluated = pd.read_csv(full_results) if full_results.is_file() else None
        _expanded, changes = expand_parameter_grid(params, best_row, evaluated)
        if changes and completed_rounds < MAX_EXPANSION_ROUNDS:
            raise RuntimeError(
                "Boundary expansion has not reached its stopping condition; "
                f"the next round would change {sorted(changes)}. Complete the "
                "broad clustering workflow before stability selection."
            )
    elif status not in ("exhausted", "capped"):
        raise RuntimeError(
            "Stability selection requires completed boundary expansion; "
            f"found status {status!r}"
        )
    selected = metadata.get("selected_round")
    finalized = metadata.get("finalized_selected_round")
    if selected != finalized:
        raise RuntimeError(
            "Broad assignments do not reflect the selected expansion round "
            f"({selected!r} != {finalized!r}); finalize the broad scan first"
        )
    return _row_parameter_key(best_row)


def select_stability_shortlist(
        results,
        *,
        n_points,
        umap_group_count=DEFAULT_UMAP_GROUP_COUNT,
        hdbscan_configs_per_group=DEFAULT_HDBSCAN_CONFIGS_PER_GROUP,
):
    """Select qualified HDBSCAN rows from the strongest distinct UMAP groups.

    Groups are ordered by their best qualified DBCV under the production
    ranking, and rows within each group keep that ranking order. The group and
    per-group counts are upper bounds: a scan with fewer qualified groups, or a
    group with fewer qualified configurations, contributes what it has.
    """
    if umap_group_count < 1 or hdbscan_configs_per_group < 1:
        raise ValueError("Stability shortlist dimensions must be positive")
    ranked = rank_umap_hdbscan_results(
        results,
        n_points=n_points,
        top_k=len(results),
    )
    if ranked.empty:
        raise RuntimeError("No qualified clustering rows are available for stability selection")

    group_order = list(dict.fromkeys(
        ranked[_UMAP_GROUP_COLUMNS].itertuples(index=False, name=None)
    ))

    selected = []
    for group_index, group in enumerate(group_order[:umap_group_count]):
        mask = pd.Series(True, index=ranked.index)
        for column, value in zip(_UMAP_GROUP_COLUMNS, group):
            mask &= ranked[column] == value
        group_rows = ranked[mask].head(hdbscan_configs_per_group)
        for _, row in group_rows.iterrows():
            record = row.to_dict()
            record["candidate_id"] = len(selected)
            record["umap_group_index"] = group_index
            selected.append(record)

    columns = ["candidate_id", "umap_group_index", *ranked.columns]
    return pd.DataFrame(selected)[columns].reset_index(drop=True)


def _manifest_shards(shortlist, seeds):
    shards = []
    for seed in seeds:
        for group_index, group_rows in shortlist.groupby(
                "umap_group_index",
                sort=True,
        ):
            first = group_rows.iloc[0]
            shards.append({
                "index": len(shards),
                "seed": int(seed),
                "umap_group_index": int(group_index),
                "umap_dim": int(first["umap_dim"]),
                "n_neighbors": int(first["umap_n_neighbors"]),
                "min_dist": float(first["umap_min_dist"]),
                "umap_metric": str(first["umap_metric"]),
                "candidate_ids": [
                    int(value) for value in group_rows["candidate_id"].tolist()
                ],
            })
    return shards


def _source_identity(model_path_prefix, embedding_path, n_points, broad_winner):
    return {
        "model_prefix": Path(model_path_prefix).name,
        "n_points": int(n_points),
        "embedding_file": Path(embedding_path).name,
        "embedding_sha256": _sha256(embedding_path),
        "full_results_sha256": _sha256(_full_results_path(model_path_prefix)),
        "grid_parameters_sha256": _grid_parameters_sha256(_grid_path(model_path_prefix)),
        "broad_winner": [
            value.item() if isinstance(value, np.generic) else value
            for value in broad_winner
        ],
    }


def _read_manifest(model_path_prefix):
    path = _manifest_path(model_path_prefix)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load stability manifest {path}: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("schema_version") != STABILITY_SCHEMA_VERSION:
        raise ValueError(f"Unsupported stability manifest schema: {path}")
    return manifest


def _validate_manifest(model_path_prefix, manifest, embedding_path, n_points):
    expected = _source_identity(
        model_path_prefix,
        embedding_path,
        n_points,
        require_completed_broad_scan(model_path_prefix),
    )
    mismatched = [key for key, value in expected.items() if manifest.get(key) != value]
    if mismatched:
        raise ValueError(
            "Stability state does not match the completed broad scan or embeddings "
            f"(mismatched fields: {', '.join(mismatched)}). Remove "
            f"{_stability_directory(model_path_prefix)} only if the broad scan "
            "was intentionally replaced."
        )
    if len(manifest.get("shards", [])) != (
            len(manifest["seeds"]) * manifest["shortlist_group_count"]
    ):
        raise ValueError("Stability manifest has an inconsistent shard inventory")


def _load_shortlist(model_path_prefix, manifest):
    path = _shortlist_path(model_path_prefix)
    try:
        shortlist = pd.read_csv(path)
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        raise ValueError(f"Could not load stability shortlist {path}: {error}") from error
    if _sha256(path) != manifest["shortlist_sha256"]:
        raise ValueError(f"Stability shortlist checksum changed: {path}")
    expected_count = manifest["shortlist_candidate_count"]
    if len(shortlist) != expected_count:
        raise ValueError(
            f"Stability shortlist has {len(shortlist)} rows; expected {expected_count}"
        )
    if shortlist["candidate_id"].tolist() != list(range(expected_count)):
        raise ValueError("Stability shortlist candidate IDs are not contiguous")
    group_sizes = shortlist["umap_group_index"].value_counts().sort_index()
    if (
            group_sizes.index.tolist() != list(range(manifest["shortlist_group_count"]))
            or manifest["shortlist_group_count"] > manifest["umap_group_count"]
            or group_sizes.max() > manifest["hdbscan_configs_per_group"]
    ):
        raise ValueError(
            "Stability shortlist groups do not match its manifest limits: "
            f"{path}"
        )
    return shortlist


def _load_shard_labels(path, *, n_points):
    try:
        with np.load(path, allow_pickle=False) as stored:
            candidate_ids = stored["candidate_ids"].astype(int, copy=True)
            labels = stored["labels"].astype(np.int32, copy=True)
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(f"Could not load stability labels {path}: {error}") from error
    if candidate_ids.ndim != 1:
        raise ValueError(f"Stability candidate IDs must be one-dimensional: {path}")
    if labels.shape != (len(candidate_ids), n_points):
        raise ValueError(
            f"Stability labels in {path} have shape {labels.shape}; expected "
            f"({len(candidate_ids)}, {n_points})"
        )
    return candidate_ids, labels


def _validate_shard(model_path_prefix, shard, n_points):
    """Return a completed shard's rows and labels, or ``None`` when absent."""
    runs_path = _shard_runs_path(model_path_prefix, shard["index"])
    labels_path = _shard_labels_path(model_path_prefix, shard["index"])
    if not runs_path.is_file() or not labels_path.is_file():
        return None
    try:
        runs = pd.read_csv(runs_path)
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        raise ValueError(f"Could not load stability shard {runs_path}: {error}") from error
    if runs["candidate_id"].astype(int).tolist() != shard["candidate_ids"]:
        raise ValueError(f"Stability shard candidate IDs do not match its manifest: {runs_path}")
    if set(runs["seed"].astype(int)) != {shard["seed"]}:
        raise ValueError(f"Stability shard seed does not match its manifest: {runs_path}")
    label_ids, labels = _load_shard_labels(labels_path, n_points=n_points)
    passed_ids = runs.loc[runs["passed"].astype(int) == 1, "candidate_id"].astype(int).tolist()
    if label_ids.tolist() != passed_ids:
        raise ValueError(f"Stability labels do not match passing rows: {labels_path}")
    return runs, label_ids, labels


def prepare_stability_selection(
        model_path_prefix,
        embedding_path,
        n_points,
        *,
        seeds=DEFAULT_STABILITY_SEEDS,
        umap_group_count=DEFAULT_UMAP_GROUP_COUNT,
        hdbscan_configs_per_group=DEFAULT_HDBSCAN_CONFIGS_PER_GROUP,
        required_passes=DEFAULT_REQUIRED_PASSES,
):
    """Create or validate the stability shortlist and resumable shard manifest."""
    model_path_prefix = Path(model_path_prefix)
    embedding_path = Path(embedding_path)
    if not embedding_path.is_file():
        raise FileNotFoundError(f"Frame embeddings are missing: {embedding_path}")
    broad_winner = require_completed_broad_scan(model_path_prefix)

    seeds = tuple(int(seed) for seed in seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Stability seeds must be a nonempty unique sequence")
    if required_passes < 1 or required_passes > len(seeds):
        raise ValueError("required_passes must be between one and the seed count")
    policy = {
        "seeds": list(seeds),
        "umap_group_count": int(umap_group_count),
        "hdbscan_configs_per_group": int(hdbscan_configs_per_group),
        "required_passes": int(required_passes),
    }
    # The selection policy is recorded only when it is not the default, so that
    # manifests written before the policy existed remain valid.
    policy_name = active_selection_policy().name
    policy_record = (
        {} if policy_name == DEFAULT_SELECTION_POLICY.name
        else {"selection_policy": policy_name}
    )

    manifest_path = _manifest_path(model_path_prefix)
    if manifest_path.is_file():
        manifest = _read_manifest(model_path_prefix)
        _validate_manifest(model_path_prefix, manifest, embedding_path, n_points)
        changed = [key for key, value in policy.items() if manifest.get(key) != value]
        if manifest.get("selection_policy", DEFAULT_SELECTION_POLICY.name) != policy_name:
            changed.append("selection_policy")
        if changed:
            raise ValueError(
                "Existing stability state uses different policy fields: "
                + ", ".join(changed)
            )
        _load_shortlist(model_path_prefix, manifest)
    else:
        results = pd.read_csv(_full_results_path(model_path_prefix))
        shortlist = select_stability_shortlist(
            results,
            n_points=n_points,
            umap_group_count=umap_group_count,
            hdbscan_configs_per_group=hdbscan_configs_per_group,
        )
        shortlist_keys = {
            _row_parameter_key(row) for _, row in shortlist.iterrows()
        }
        group_sizes = shortlist.groupby("umap_group_index", sort=True).size()
        logging.info(
            "Stability shortlist: %d candidates from %d UMAP groups "
            "(limits %d groups x %d configurations; group sizes %s)",
            len(shortlist),
            len(group_sizes),
            umap_group_count,
            hdbscan_configs_per_group,
            group_sizes.tolist(),
        )
        if broad_winner not in shortlist_keys:
            logging.warning(
                "The broad-scan winner %s is not in the stability shortlist",
                broad_winner,
            )
        _atomic_write_full_precision_dataframe(shortlist, _shortlist_path(model_path_prefix))
        manifest = {
            "schema_version": STABILITY_SCHEMA_VERSION,
            **_source_identity(model_path_prefix, embedding_path, n_points, broad_winner),
            "broad_winner_in_shortlist": broad_winner in shortlist_keys,
            "shortlist_sha256": _sha256(_shortlist_path(model_path_prefix)),
            "shortlist_group_count": int(len(group_sizes)),
            "shortlist_candidate_count": int(len(shortlist)),
            **policy,
            **policy_record,
            "shards": _manifest_shards(shortlist, seeds),
        }
        _atomic_write_json(manifest, manifest_path)

    pending = tuple(
        shard["index"]
        for shard in manifest["shards"]
        if _validate_shard(model_path_prefix, shard, n_points) is None
    )
    return StabilityPlan(
        shard_count=len(manifest["shards"]),
        run_directory=_stability_directory(model_path_prefix),
        pending_indices=pending,
        max_shard_configurations=max(
            len(shard["candidate_ids"]) for shard in manifest["shards"]
        ),
    )


def _evaluate_shard_configurations(keys, umap_embeddings, n_workers):
    """Evaluate HDBSCAN configurations on one shard's shared UMAP coordinates.

    Several workers use the scan's spawned HDBSCAN pool, which shares the
    coordinates once per worker. Results keep the order of ``keys``.
    """
    worker_count = min(n_workers, len(keys))
    if worker_count <= 1:
        return [
            _evaluate_hdbscan_configuration(key, umap_embeddings, retain_labels=True)
            for key in keys
        ]
    context = mp.get_context("spawn")
    with context.Pool(
            processes=worker_count,
            initializer=_initialize_cluster_worker,
            initargs=(umap_embeddings, active_selection_policy().name),
    ) as pool:
        return pool.map(_evaluate_hdbscan_worker, keys, chunksize=1)


def _evaluate_stability_shard(
        model_path_prefix,
        manifest,
        embedding_array,
        shard_index,
        hdbscan_workers=1,
):
    shards = manifest["shards"]
    if not isinstance(shard_index, int) or isinstance(shard_index, bool):
        raise ValueError("stability shard index must be an integer")
    if shard_index < 0 or shard_index >= len(shards):
        raise ValueError(f"stability shard index must be between 0 and {len(shards) - 1}")
    shard = shards[shard_index]
    shortlist = _load_shortlist(model_path_prefix, manifest).set_index("candidate_id")
    task = f"shard={shard_index},seed={shard['seed']},group={shard['umap_group_index']}"
    start = time.perf_counter()
    umap_embeddings = _fit_umap(
        embedding_array,
        shard["umap_dim"],
        shard["n_neighbors"],
        shard["min_dist"],
        shard["umap_metric"],
        shard["seed"],
    )
    timing_records = [timing_record(
        "stability_umap_fit_transform",
        time.perf_counter() - start,
        task=task,
        seed=shard["seed"],
        umap_group_index=shard["umap_group_index"],
    )]

    keys = [
        (
            shard["umap_dim"],
            shard["n_neighbors"],
            shard["min_dist"],
            shard["umap_metric"],
            *(_row_parameter_key(shortlist.loc[candidate_id])[4:]),
        )
        for candidate_id in shard["candidate_ids"]
    ]
    task_results = _evaluate_shard_configurations(keys, umap_embeddings, hdbscan_workers)

    records = []
    passing_ids = []
    passing_labels = []
    for candidate_id, task_result in zip(shard["candidate_ids"], task_results):
        timing_records.extend(task_result.timing_records)
        record = dict(task_result.result)
        record.update({
            "candidate_id": candidate_id,
            "umap_group_index": shard["umap_group_index"],
            "seed": shard["seed"],
            "passed": int(task_result.labels is not None),
        })
        records.append(record)
        if task_result.labels is not None:
            passing_ids.append(candidate_id)
            passing_labels.append(np.asarray(task_result.labels, dtype=np.int32))

    runs = pd.DataFrame(records).sort_values("candidate_id").reset_index(drop=True)
    label_array = (
        np.stack(passing_labels)
        if passing_labels
        else np.empty((0, len(embedding_array)), dtype=np.int32)
    )
    # Labels are written first; a shard counts as complete only once its runs
    # table exists and agrees with them.
    _atomic_write_npz(
        _shard_labels_path(model_path_prefix, shard_index),
        candidate_ids=np.asarray(passing_ids, dtype=np.int32),
        labels=label_array,
    )
    _atomic_write_full_precision_dataframe(runs, _shard_runs_path(model_path_prefix, shard_index))
    if _validate_shard(model_path_prefix, shard, len(embedding_array)) is None:
        raise RuntimeError(f"Stability shard {shard_index} was not persisted")
    return {
        "shard_index": shard_index,
        "passed": len(passing_ids),
        "evaluated": len(records),
        "seconds": sum(record["duration_seconds"] for record in timing_records),
        "timing_records": timing_records,
    }


def _initialize_stability_worker(embedding_array, model_path_prefix, manifest, policy_name):
    global _STABILITY_WORKER_EMBEDDING
    global _STABILITY_WORKER_PREFIX
    global _STABILITY_WORKER_MANIFEST
    activate_selection_policy(policy_name)
    _STABILITY_WORKER_EMBEDDING = embedding_array
    _STABILITY_WORKER_PREFIX = model_path_prefix
    _STABILITY_WORKER_MANIFEST = manifest


def _run_stability_worker(shard_index):
    return _evaluate_stability_shard(
        _STABILITY_WORKER_PREFIX,
        _STABILITY_WORKER_MANIFEST,
        _STABILITY_WORKER_EMBEDDING,
        shard_index,
    )


def run_pending_stability_shards(
        model_path_prefix,
        embedding_path,
        embedding_array,
        *,
        shard_indices,
        n_workers,
        hdbscan_workers=1,
        timing=None,
):
    """Evaluate the requested shards that lack a valid checkpoint.

    Shards run in a bounded process pool of ``n_workers``; alternatively, one
    shard at a time can evaluate its HDBSCAN configurations with
    ``hdbscan_workers``. Pool workers cannot start their own pools, so the two
    forms of parallelism are exclusive. A shard with a valid completed
    checkpoint is skipped, so a retried Slurm array task does not recompute it.
    """
    shard_indices = tuple(int(index) for index in shard_indices)
    if not shard_indices:
        logging.info("No pending stability shards")
        return
    if n_workers < 1 or hdbscan_workers < 1:
        raise ValueError("n_workers and hdbscan_workers must be at least one")
    manifest = _read_manifest(model_path_prefix)
    _validate_manifest(
        model_path_prefix,
        manifest,
        embedding_path,
        len(embedding_array),
    )
    shards = manifest["shards"]
    invalid = [index for index in shard_indices if index < 0 or index >= len(shards)]
    if invalid:
        raise ValueError(
            f"stability shard indices must be between 0 and {len(shards) - 1}: {invalid}"
        )
    requested_count = len(shard_indices)
    shard_indices = tuple(
        index
        for index in shard_indices
        if _validate_shard(model_path_prefix, shards[index], len(embedding_array)) is None
    )
    if len(shard_indices) != requested_count:
        logging.info(
            "Skipping %d stability shards with valid checkpoints",
            requested_count - len(shard_indices),
        )
    if not shard_indices:
        logging.info("No pending stability shards")
        return
    worker_count = min(n_workers, len(shard_indices))
    if worker_count > 1 and hdbscan_workers > 1:
        raise ValueError(
            "Parallel stability shards cannot also use parallel HDBSCAN workers"
        )
    logging.info(
        "Running %d stability shards with %d shard workers and %d HDBSCAN workers",
        len(shard_indices),
        worker_count,
        hdbscan_workers,
    )

    def record(completed_count, result):
        if timing is not None:
            timing.add_many(result["timing_records"])
        logging.info(
            "Stability shard %d complete (%d/%d): passed=%d/%d total=%.2fs",
            result["shard_index"],
            completed_count,
            len(shard_indices),
            result["passed"],
            result["evaluated"],
            result["seconds"],
        )

    if worker_count == 1:
        for completed_count, index in enumerate(shard_indices, start=1):
            record(completed_count, _evaluate_stability_shard(
                model_path_prefix,
                manifest,
                embedding_array,
                index,
                hdbscan_workers=hdbscan_workers,
            ))
        return

    context = mp.get_context("spawn")
    with context.Pool(
            processes=worker_count,
            initializer=_initialize_stability_worker,
            initargs=(
                embedding_array,
                model_path_prefix,
                manifest,
                active_selection_policy().name,
            ),
    ) as pool:
        for completed_count, result in enumerate(pool.imap_unordered(
                _run_stability_worker,
                shard_indices,
                chunksize=1,
        ), start=1):
            record(completed_count, result)


def clustered_agreement(labels_a, labels_b):
    """Return the ARI over frames that both runs cluster, and those frames' fraction.

    Noise frames are excluded rather than scored as clusters; how much the noise
    sets agree is measured separately by ``noise_jaccard``. The ARI is undefined
    (NaN) when no frame is clustered in both runs.
    """
    labels_a = np.asarray(labels_a)
    labels_b = np.asarray(labels_b)
    if labels_a.ndim != 1 or labels_a.shape != labels_b.shape:
        raise ValueError("Clustering labels must be one-dimensional and equally long")
    clustered = (labels_a != -1) & (labels_b != -1)
    if not clustered.any():
        return float("nan"), 0.0
    return (
        float(adjusted_rand_score(labels_a[clustered], labels_b[clustered])),
        float(np.count_nonzero(clustered) / clustered.size),
    )


def noise_jaccard(labels_a, labels_b):
    """Return the Jaccard index of two HDBSCAN noise sets (1 when both are empty)."""
    noise_a = np.asarray(labels_a) == -1
    noise_b = np.asarray(labels_b) == -1
    union = int(np.count_nonzero(noise_a | noise_b))
    if union == 0:
        return 1.0
    return int(np.count_nonzero(noise_a & noise_b)) / union


def pairwise_stability(label_records):
    """Summarize agreement over every pair of runs keyed by seed.

    Returns the mean clustered-frame ARI, the mean fraction of frames clustered
    in both runs, the mean noise Jaccard, and the clustered-frame ARI per pair.
    """
    if len(label_records) < 2:
        return float("nan"), float("nan"), float("nan"), {}
    scores = {}
    fractions = []
    jaccards = []
    for (seed_a, labels_a), (seed_b, labels_b) in itertools.combinations(
            sorted(label_records.items()),
            2,
    ):
        score, fraction = clustered_agreement(labels_a, labels_b)
        scores[(seed_a, seed_b)] = score
        fractions.append(fraction)
        jaccards.append(noise_jaccard(labels_a, labels_b))
    return (
        float(np.mean(list(scores.values()))),
        float(np.mean(fractions)),
        float(np.mean(jaccards)),
        scores,
    )


def _compared(value):
    """Round a stability statistic to the precision at which it is compared."""
    return round(float(value), STABILITY_METRIC_DECIMALS) if pd.notnull(value) else np.nan


def summarize_stability(shortlist, runs, labels_by_candidate, seed_count, scan_seed=config_seed):
    """Summarize each shortlisted configuration across its repeated runs."""
    summaries = []
    pairwise_by_candidate = {}
    for _, candidate in shortlist.iterrows():
        candidate_id = int(candidate["candidate_id"])
        candidate_runs = runs[runs["candidate_id"].astype(int) == candidate_id]
        passing = candidate_runs[candidate_runs["passed"].astype(int) == 1]
        dbcv = passing["dbcv"].astype(float).to_numpy()
        mean_ari, mean_fraction, mean_noise_jaccard, pairwise = pairwise_stability(
            labels_by_candidate.get(candidate_id, {})
        )
        pairwise_by_candidate[candidate_id] = pairwise
        representative = {
            "representative_seed": np.nan,
            "representative_mean_clustered_ari": np.nan,
            "representative_dbcv": np.nan,
            "representative_n_clusters": np.nan,
            "representative_noise_ratio": np.nan,
        }
        if len(passing):
            medoid = select_medoid(passing, pairwise)
            medoid_run = passing[passing["seed"].astype(int) == medoid["seed"]].iloc[0]
            representative = {
                "representative_seed": medoid["seed"],
                "representative_mean_clustered_ari": medoid["mean_peer_ari"],
                "representative_dbcv": float(medoid_run["dbcv"]),
                "representative_n_clusters": int(medoid_run["n_clusters"]),
                "representative_noise_ratio": float(medoid_run["noise_ratio"]),
            }
        scan_runs = candidate_runs[candidate_runs["seed"].astype(int) == scan_seed]
        scan_seed_reproduced = np.nan
        if len(scan_runs) == 1:
            scan_run = scan_runs.iloc[0]
            scan_seed_reproduced = int(
                pd.notnull(scan_run["n_clusters"])
                and int(scan_run["n_clusters"]) == int(candidate["n_clusters"])
                and int(scan_run["n_noise"]) == int(candidate["n_noise"])
            )
        summaries.append({
            "candidate_id": candidate_id,
            "umap_group_index": int(candidate["umap_group_index"]),
            **{column: candidate[column] for column in _RESULT_KEY_COLUMNS},
            "broad_dbcv": candidate["dbcv"],
            "pass_count": int(len(passing)),
            "pass_rate": float(len(passing) / seed_count),
            "median_dbcv": _compared(np.median(dbcv)) if dbcv.size else np.nan,
            "lower_quartile_dbcv": (
                _compared(np.quantile(dbcv, 0.25)) if dbcv.size else np.nan
            ),
            # Only compared statistics are rounded here; the others keep full
            # precision until the table is written, so they are rounded once.
            "mean_clustered_ari": _compared(mean_ari),
            "mean_clustered_fraction": mean_fraction,
            "mean_noise_jaccard": mean_noise_jaccard,
            **representative,
            "scan_seed_reproduced": scan_seed_reproduced,
        })
    summary = pd.DataFrame(summaries)
    for column in ("representative_seed", "representative_n_clusters"):
        summary[column] = summary[column].astype("Int64")
    return summary, pairwise_by_candidate


def build_stability_tables(manifest, shortlist, runs, labels_by_candidate):
    """Select the robust configuration and build the human-facing tables.

    Returns the summary with its selection flag, the selected candidate ID and
    representative seed, that run's parameter key, and the robust
    best-parameter record. Nothing is refitted or written.
    """
    summary, _pairwise = summarize_stability(
        shortlist,
        runs,
        labels_by_candidate,
        len(manifest["seeds"]),
    )
    winner = select_robust_configuration(summary, manifest["required_passes"])
    winner_id = int(winner["candidate_id"])
    summary["selected_configuration"] = (
        summary["candidate_id"].astype(int) == winner_id
    ).astype(int)
    selected_seed = int(winner["representative_seed"])
    selected_run = runs[
        (runs["candidate_id"].astype(int) == winner_id)
        & (runs["passed"].astype(int) == 1)
        & (runs["seed"].astype(int) == selected_seed)
    ].iloc[0]
    key = _row_parameter_key(selected_run)
    best_record = selected_run.to_dict()
    best_record.update({
        "selected_seed": selected_seed,
        "representative_mean_clustered_ari": winner["representative_mean_clustered_ari"],
        **{
            column: winner[column]
            for column in (
                "pass_count",
                "pass_rate",
                *_RANKING_COLUMNS,
                "mean_clustered_fraction",
                "mean_noise_jaccard",
            )
        },
        "broad_winner_selected": int(tuple(manifest["broad_winner"]) == key),
    })
    return summary, winner_id, selected_seed, key, best_record


def select_robust_configuration(summary, required_passes):
    """Return the eligible summary row with the best robust ranking.

    Statistics are compared at ``STABILITY_METRIC_DECIMALS``; rows equal at
    that precision fall back to deterministic parameter order.
    """
    eligible = summary[
        (summary["pass_count"] >= required_passes)
        & summary[_RANKING_COLUMNS].notnull().all(axis=1)
    ]
    if eligible.empty:
        raise RuntimeError(
            f"No stability configuration passed at least {required_passes} repetitions"
        )
    return min(
        (row for _, row in eligible.iterrows()),
        key=lambda row: (
            *(-_compared(row[column]) for column in _RANKING_COLUMNS),
            _parameter_sort_key(_row_parameter_key(row)),
        ),
    )


def select_medoid(passing_runs, pairwise_scores):
    """Return the passing seed with the highest mean clustered-frame ARI to its peers.

    Mean ARI and DBCV are compared at ``STABILITY_METRIC_DECIMALS``; remaining
    ties go to the lower seed. A single passing run is its own representative.
    """
    rows = []
    seeds = sorted(int(seed) for seed in passing_runs["seed"])
    for seed in seeds:
        peer_scores = [
            score
            for pair, score in pairwise_scores.items()
            if seed in pair
        ]
        if len(peer_scores) != len(seeds) - 1:
            raise RuntimeError(f"Missing pairwise ARI values for seed {seed}")
        row = passing_runs[passing_runs["seed"].astype(int) == seed].iloc[0]
        rows.append({
            "seed": seed,
            "mean_peer_ari": _compared(np.mean(peer_scores)) if peer_scores else np.nan,
            "dbcv": _compared(row["dbcv"]),
        })

    def missing_last(value):
        return (1, 0.0) if pd.isna(value) else (0, -value)

    return min(
        rows,
        key=lambda row: (
            missing_last(row["mean_peer_ari"]),
            missing_last(row["dbcv"]),
            row["seed"],
        ),
    )


def finalize_stability_selection(
        model_path_prefix,
        embedding_path,
        embedding_array,
        *,
        timing=None,
):
    """Validate all repetitions, select the robust configuration, and retain its arrays."""
    manifest = _read_manifest(model_path_prefix)
    _validate_manifest(
        model_path_prefix,
        manifest,
        embedding_path,
        len(embedding_array),
    )
    shortlist = _load_shortlist(model_path_prefix, manifest)
    run_frames = []
    labels_by_candidate = {}
    combined_candidate_ids = []
    combined_seeds = []
    combined_labels = []
    for shard in manifest["shards"]:
        validated = _validate_shard(model_path_prefix, shard, len(embedding_array))
        if validated is None:
            raise RuntimeError(f"Stability shard {shard['index']} is incomplete")
        runs, candidate_ids, labels = validated
        run_frames.append(runs)
        for candidate_id, candidate_labels in zip(candidate_ids, labels):
            candidate_id = int(candidate_id)
            labels_by_candidate.setdefault(candidate_id, {})[shard["seed"]] = candidate_labels
            combined_candidate_ids.append(candidate_id)
            combined_seeds.append(shard["seed"])
            combined_labels.append(candidate_labels)

    runs = pd.concat(run_frames, ignore_index=True).sort_values(
        ["candidate_id", "seed"],
        kind="stable",
    ).reset_index(drop=True)
    expected_rows = len(shortlist) * len(manifest["seeds"])
    if len(runs) != expected_rows:
        raise RuntimeError(f"Stability runs contain {len(runs)} rows; expected {expected_rows}")

    summary, winner_id, selected_seed, key, best_record = build_stability_tables(
        manifest,
        shortlist,
        runs,
        labels_by_candidate,
    )
    reproduced = summary["scan_seed_reproduced"].dropna()
    if len(reproduced):
        logging.info(
            "Seed-%d stability runs reproduced %d/%d broad-scan cluster and noise counts",
            config_seed,
            int(reproduced.sum()),
            len(reproduced),
        )

    start = time.perf_counter()
    umap_embeddings = _fit_umap(embedding_array, *key[:4], selected_seed)
    if timing is not None:
        timing.add(timing_record(
            "stability_selected_umap",
            time.perf_counter() - start,
            task="selected",
            seed=selected_seed,
        ))
    selected_result = _evaluate_hdbscan_configuration(
        key,
        umap_embeddings,
        retain_labels=True,
    )
    if timing is not None:
        timing.add_many(selected_result.timing_records)
    if selected_result.labels is None:
        raise RuntimeError("Selected stability medoid no longer passes the production gates")
    if not np.array_equal(selected_result.labels, labels_by_candidate[winner_id][selected_seed]):
        raise RuntimeError("Selected stability medoid did not reproduce its stored labels")

    result = selected_result.result
    candidate = RetainedClusteringCandidate(
        key=key,
        umap_embeddings=umap_embeddings,
        labels=selected_result.labels,
        silhouette=result["silhouette"],
        modified_silhouette=result["m_silhouette"],
        dbcv=result["dbcv"],
        n_clusters=result["n_clusters"],
        result_dbcv=result["dbcv"],
    )
    # Shard checkpoints keep full precision; these combined tables are for people.
    _atomic_write_dataframe(runs, _runs_output_path(model_path_prefix))
    _atomic_write_dataframe(
        summary,
        _summary_output_path(model_path_prefix),
        extra_float_decimals=_SUMMARY_FLOAT_DECIMALS,
    )
    _atomic_write_npz(
        _labels_output_path(model_path_prefix),
        candidate_ids=np.asarray(combined_candidate_ids, dtype=np.int32),
        seeds=np.asarray(combined_seeds, dtype=np.int64),
        labels=np.stack(combined_labels).astype(np.int32, copy=False),
    )
    _write_candidate(candidate, _candidate_output_path(model_path_prefix))
    _atomic_write_dataframe(
        pd.DataFrame([best_record]),
        _best_output_path(model_path_prefix),
        extra_float_decimals=_SUMMARY_FLOAT_DECIMALS,
    )
    return candidate, pd.Series(best_record)


def load_stability_candidate(model_path_prefix, *, n_points):
    """Load a completed robust candidate, or return ``None`` when absent."""
    best_path = _best_output_path(model_path_prefix)
    candidate_path = _candidate_output_path(model_path_prefix)
    if not best_path.is_file() and not candidate_path.is_file():
        return None
    if not best_path.is_file() or not candidate_path.is_file():
        raise ValueError("Robust clustering artifacts are only partially present")
    best_row = pd.read_csv(best_path).iloc[0]
    candidate = _load_candidate(candidate_path, n_points=n_points)
    if candidate.key != _row_parameter_key(best_row):
        raise ValueError("Robust candidate parameters do not match robust best parameters")
    return candidate


def _validate_frame_order(output_path, broad_path):
    columns = ["traj", "frame", "unsorted_traj"]
    robust = pd.read_csv(output_path, usecols=lambda column: column in columns)
    broad = pd.read_csv(broad_path, usecols=lambda column: column in columns)
    if list(robust.columns) != list(broad.columns) or not robust.equals(broad):
        raise RuntimeError(
            "Robust assignments do not match the frame and history order of "
            f"{broad_path.name}"
        )


def save_robust_cluster_assignments(
        model_path_prefix,
        candidate,
        metadata,
        target,
        *,
        clustering_workers,
        map_walkers=True,
        timing=None,
):
    """Run KMeans on the robust realization and write its assignment table."""
    start = time.perf_counter()
    kmeans_labels, _kmeans_score = compute_kmeans(
        candidate.umap_embeddings,
        n_clusters=int(candidate.n_clusters),
        random_state=config_seed,
        clustering_workers=clustering_workers,
        timing=timing,
    )
    if timing is not None:
        timing.add(timing_record(
            "stability_kmeans_stage",
            time.perf_counter() - start,
            task="stage",
        ))

    output_path = robust_assignments_path(model_path_prefix)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    try:
        save_cluster_assignments(
            candidate.umap_embeddings,
            {"HDBSCAN": candidate.labels, "KMeans": kmeans_labels},
            metadata,
            model_path_prefix,
            target,
            output_path=temporary_path,
            map_walkers=map_walkers,
        )
        _validate_frame_order(temporary_path, _broad_assignments_path(model_path_prefix))
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    logging.info("Robust cluster assignments saved to %s", output_path)
    return output_path


def stability_selection_state(model_path_prefix, embedding_path, n_points):
    """Return ``complete`` or ``ready`` without writing any artifact."""
    require_completed_broad_scan(model_path_prefix)
    if _manifest_path(model_path_prefix).is_file():
        manifest = _read_manifest(model_path_prefix)
        _validate_manifest(model_path_prefix, manifest, embedding_path, n_points)
    if robust_assignments_path(model_path_prefix).is_file():
        if load_stability_candidate(model_path_prefix, n_points=n_points) is None:
            raise ValueError("Robust assignments exist without their robust candidate")
        return "complete"
    return "ready"


def run_stability_selection(
        model_path_prefix,
        embedding_path,
        embedding_array,
        metadata,
        target,
        *,
        clustering_workers,
        map_walkers=True,
        timing=None,
):
    """Run or resume the complete stability stage for one completed model."""
    state = stability_selection_state(
        model_path_prefix,
        embedding_path,
        len(embedding_array),
    )
    if state == "complete":
        logging.info("Robust clustering selection is already complete")
        return load_stability_candidate(model_path_prefix, n_points=len(embedding_array))

    plan = prepare_stability_selection(
        model_path_prefix,
        embedding_path,
        len(embedding_array),
    )
    run_pending_stability_shards(
        model_path_prefix,
        embedding_path,
        embedding_array,
        shard_indices=plan.pending_indices,
        n_workers=clustering_workers,
        timing=timing,
    )
    return complete_stability_selection(
        model_path_prefix,
        embedding_path,
        embedding_array,
        metadata,
        target,
        clustering_workers=clustering_workers,
        map_walkers=map_walkers,
        timing=timing,
    )


def complete_stability_selection(
        model_path_prefix,
        embedding_path,
        embedding_array,
        metadata,
        target,
        *,
        clustering_workers,
        map_walkers=True,
        timing=None,
):
    """Select from completed shards and write the robust assignments.

    Every shard must already have a valid checkpoint. A completed selection is
    loaded without recomputation.
    """
    state = stability_selection_state(
        model_path_prefix,
        embedding_path,
        len(embedding_array),
    )
    if state == "complete":
        logging.info("Robust clustering selection is already complete")
        return load_stability_candidate(model_path_prefix, n_points=len(embedding_array))
    candidate, best = finalize_stability_selection(
        model_path_prefix,
        embedding_path,
        embedding_array,
        timing=timing,
    )
    logging.info(
        "Robust selection: %s seed=%d DBCV=%.3f median DBCV=%.4f "
        "lower-quartile DBCV=%.4f mean clustered-frame ARI=%.4f passes=%d",
        candidate.key,
        int(best["selected_seed"]),
        float(best["dbcv"]),
        float(best["median_dbcv"]),
        float(best["lower_quartile_dbcv"]),
        float(best["mean_clustered_ari"]),
        int(best["pass_count"]),
    )
    save_robust_cluster_assignments(
        model_path_prefix,
        candidate,
        metadata,
        target,
        clustering_workers=clustering_workers,
        map_walkers=map_walkers,
        timing=timing,
    )
    return candidate
