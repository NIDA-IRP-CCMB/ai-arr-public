"""Bounded parameter-grid expansion around successive clustering winners."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ai_arr.clustering.metrics import (
    DEFAULT_SELECTION_POLICY,
    active_selection_policy,
    selection_policy,
)


EXPANSION_METADATA_KEY = "_boundary_expansion"
# Name of the selection policy of the search that wrote a run grid. Grids
# written before the key existed belong to the default policy.
SELECTION_POLICY_KEY = "_selection_policy"
EXPANSION_SCHEMA_VERSION = 2
MAX_EXPANSION_ROUNDS = 5
MIN_UMAP_DIM = 3
# Terminal status of a search in which no row passes the selection gates.
NO_ELIGIBLE_STATUS = "no_eligible"

_MIN_SAMPLES_GRID_KEY = "hdbscan_min_samples"
_MIN_SAMPLES_RESULT_COLUMN = "hdbscan_min_samples"
_MIN_SAMPLES_STEP = 5


def _boundary_rules():
    """Return (result column, lower limit, step) per expandable grid key."""
    return {
        "umap_dims": ("umap_dim", MIN_UMAP_DIM, 1),
        "umap_n_neighbors": ("umap_n_neighbors", 5, 5),
        "hdbscan_min_cluster_size": (
            "hdbscan_min_cluster_size",
            active_selection_policy().min_hdbscan_min_cluster_size,
            5,
        ),
    }


def _native(value):
    return value.item() if isinstance(value, np.generic) else value


def _sorted_unique(values):
    return sorted({_native(value) for value in values})


# Columns that identify one clustering configuration in a results table.
_CONFIGURATION_COLUMNS = ("umap_dim", "umap_n_neighbors", "umap_min_dist", "umap_metric",
                          "hdbscan_min_cluster_size", "hdbscan_min_samples", "hdbscan_metric")


def _evaluated_neighbor(evaluated, best_row, column):
    """``value -> bool``: whether ``evaluated`` (results of earlier rounds) holds the winner's
    configuration with ``column`` set to ``value``; always False without results."""
    if evaluated is None or column not in evaluated.columns:
        return lambda value: False
    same = np.ones(len(evaluated), dtype=bool)
    for other in _CONFIGURATION_COLUMNS:
        if other != column and other in evaluated.columns and other in best_row:
            same &= (evaluated[other] == _native(best_row[other])).to_numpy()
    tried = {_native(value) for value in evaluated.loc[same, column]}
    return lambda value: value in tried


def _slide_boundary(values, best, *, lower_limit, step, evaluated=lambda value: False):
    """Move a fixed-width grid one step toward a winning boundary, unless the value beyond that
    boundary was already evaluated with the winner's other settings: the winner is then interior
    over the rounds, and sliding back would only repeat an earlier window."""
    values = _sorted_unique(values)
    best = _native(best)
    if best == values[0]:
        candidate = values[0] - step
        if candidate < lower_limit or evaluated(candidate):
            return values
        return _sorted_unique([candidate, *values[:-1]])
    if best == values[-1]:
        if evaluated(values[-1] + step):
            return values
        return _sorted_unique([*values[1:], values[-1] + step])
    return values


def _three_min_samples(best):
    """Return three step-spaced min-samples values around the winner."""
    best = int(_native(best))
    lower_limit = active_selection_policy().min_hdbscan_min_samples
    lower = best - _MIN_SAMPLES_STEP
    if lower < lower_limit:
        lower = lower_limit
        return [lower, lower + _MIN_SAMPLES_STEP, lower + 2 * _MIN_SAMPLES_STEP]
    return [lower, best, best + _MIN_SAMPLES_STEP]


def expand_parameter_grid(params, best_row, evaluated=None):
    """Return the one-round grid and a map of values changed by the policy. ``evaluated``, the
    results of the configurations scanned so far, keeps a window from sliding back onto values
    already evaluated with the winner's other settings."""
    expanded = {key: list(values) for key, values in params.items()}
    changes = {}

    for grid_key, (result_column, lower_limit, step) in _boundary_rules().items():
        old_values = _sorted_unique(params[grid_key])
        new_values = _slide_boundary(
            old_values,
            best_row[result_column],
            lower_limit=lower_limit,
            step=step,
            evaluated=_evaluated_neighbor(evaluated, best_row, result_column),
        )
        expanded[grid_key] = new_values
        if new_values != old_values:
            changes[grid_key] = {"before": old_values, "after": new_values}

    # UMAP min_dist is deliberately fixed at its existing value(s). For the
    # current production template this remains the singleton [0.0].
    old_min_samples = _sorted_unique(params[_MIN_SAMPLES_GRID_KEY])
    new_min_samples = _three_min_samples(best_row[_MIN_SAMPLES_RESULT_COLUMN])
    expanded[_MIN_SAMPLES_GRID_KEY] = new_min_samples
    if new_min_samples != old_min_samples:
        changes[_MIN_SAMPLES_GRID_KEY] = {
            "before": old_min_samples,
            "after": new_min_samples,
        }

    return expanded, changes


def upper_boundary_parameters(params, best_row):
    """Return expandable numeric parameters whose winner is at the upper edge."""
    columns = {
        **{
            grid_key: result_column
            for grid_key, (result_column, _lower_limit, _step) in _boundary_rules().items()
        },
        _MIN_SAMPLES_GRID_KEY: _MIN_SAMPLES_RESULT_COLUMN,
    }
    return [
        grid_key
        for grid_key, result_column in columns.items()
        if _native(best_row[result_column]) == max(params[grid_key])
    ]


def load_grid_document(path):
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load clustering parameter grid {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Clustering parameter grid {path} must contain a JSON object")
    return value


def _atomic_write_document(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = Path(f"{path}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    os.replace(temporary_path, path)


def write_parameter_grid(
        params,
        path,
        *,
        metadata=None,
        preserve_metadata=True,
        policy_name=None,
):
    """Write grid values while retaining private workflow metadata.

    ``policy_name`` records the selection policy of a new search; a grid
    without the record keeps or acquires none and belongs to the default policy.
    """
    path = Path(path)
    document = {}
    if preserve_metadata and path.is_file():
        document = {
            key: value
            for key, value in load_grid_document(path).items()
            if key.startswith("_")
        }
    document.update({key: [_native(item) for item in values] for key, values in params.items()})
    if metadata is not None:
        document[EXPANSION_METADATA_KEY] = metadata
    if policy_name is not None and policy_name != DEFAULT_SELECTION_POLICY.name:
        document[SELECTION_POLICY_KEY] = selection_policy(policy_name).name
    _atomic_write_document(document, path)


def require_grid_selection_policy(path, policy_name):
    """Fail when a run grid was written under a different selection policy."""
    recorded = grid_selection_policy_name(path)
    if recorded is not None and recorded != selection_policy(policy_name).name:
        raise ValueError(
            f"{Path(path).name} belongs to a search under the {recorded!r} "
            f"selection policy, not {policy_name!r}; pass --clustering-policy "
            f"{recorded}, or start a new search with --re_scan"
        )


def grid_selection_policy_name(path):
    """Return the selection policy recorded in a run grid (default if unrecorded)."""
    path = Path(path)
    if not path.is_file():
        return None
    name = load_grid_document(path).get(SELECTION_POLICY_KEY, DEFAULT_SELECTION_POLICY.name)
    return selection_policy(name).name


def expansion_metadata(path):
    path = Path(path)
    if not path.is_file():
        return None
    metadata = load_grid_document(path).get(EXPANSION_METADATA_KEY)
    if not isinstance(metadata, dict):
        return None
    if metadata.get("schema_version") not in (1, EXPANSION_SCHEMA_VERSION):
        raise ValueError(f"Unsupported boundary-expansion metadata in {path}")
    if metadata.get("schema_version") == EXPANSION_SCHEMA_VERSION:
        return metadata
    return {
        "schema_version": EXPANSION_SCHEMA_VERSION,
        "migrated_from_schema_version": 1,
        "migrated_from_status": metadata.get("status", "prepared"),
        "max_rounds": MAX_EXPANSION_ROUNDS,
        "status": metadata.get("status", "prepared"),
        "completed_rounds": 1 if metadata.get("status") == "complete" else 0,
        "selected_round": None,
        "finalized_selected_round": None,
        "rounds": [{
            "round_index": 1,
            "status": metadata.get("status", "prepared"),
            "source_best": metadata.get("source_best", {}),
            "changes": metadata.get("changes", {}),
        }],
    }


def _write_metadata(grid_path, metadata):
    document = load_grid_document(grid_path)
    document[EXPANSION_METADATA_KEY] = metadata
    _atomic_write_document(document, grid_path)


def _source_best(best_row):
    best_columns = {
        result_column
        for result_column, _lower_limit, _step in _boundary_rules().values()
    } | {_MIN_SAMPLES_RESULT_COLUMN}
    return {
        column: _native(best_row[column])
        for column in sorted(best_columns)
    }


def _finish_expansion(metadata, params, best_row, status):
    return {
        **metadata,
        "status": status,
        "upper_boundary_parameters": upper_boundary_parameters(params, best_row),
    }


def prepare_boundary_expansion(
        params,
        best_row,
        grid_path,
        *,
        selected_round=None,
        finalized_selected_round=None,
        evaluated=None,
):
    """Persist the next model-specific grid and return its round index.

    ``evaluated`` is the results table of every configuration scanned so far
    (``expand_parameter_grid``).

    Expansion rounds are numbered from one; round zero is the initial grid.
    ``None`` as the returned round index means the search is exhausted or has
    reached its five-round safety cap.
    """
    metadata = expansion_metadata(grid_path) or {
        "schema_version": EXPANSION_SCHEMA_VERSION,
        "max_rounds": MAX_EXPANSION_ROUNDS,
        "status": "complete",
        "completed_rounds": 0,
        "selected_round": 0,
        "finalized_selected_round": None,
        "rounds": [],
    }
    metadata = dict(metadata)
    metadata["max_rounds"] = MAX_EXPANSION_ROUNDS
    if selected_round is not None:
        metadata["selected_round"] = int(selected_round)
    if finalized_selected_round is not None:
        metadata["finalized_selected_round"] = int(finalized_selected_round)

    if metadata.get("status") == "prepared":
        prepared = metadata["rounds"][-1]
        _write_metadata(grid_path, metadata)
        return params, prepared.get("changes", {}), prepared["round_index"]
    if metadata.get("status") in ("exhausted", "capped"):
        _write_metadata(grid_path, metadata)
        return params, {}, None

    completed_rounds = int(metadata.get("completed_rounds", 0))
    if completed_rounds >= MAX_EXPANSION_ROUNDS:
        metadata = _finish_expansion(metadata, params, best_row, "capped")
        _write_metadata(grid_path, metadata)
        return params, {}, None

    expanded, changes = expand_parameter_grid(params, best_row, evaluated)
    if not changes:
        metadata = _finish_expansion(metadata, params, best_row, "exhausted")
        _write_metadata(grid_path, metadata)
        return params, {}, None

    round_index = completed_rounds + 1
    round_metadata = {
        "round_index": round_index,
        "status": "prepared",
        "source_best": _source_best(best_row),
        "changes": changes,
    }
    metadata = {
        **metadata,
        "status": "prepared",
        "rounds": [*metadata.get("rounds", []), round_metadata],
    }
    metadata.pop("upper_boundary_parameters", None)
    write_parameter_grid(expanded, grid_path, metadata=metadata)
    return expanded, changes, round_index


def mark_boundary_expansion_complete(grid_path, round_index=None, selected_round=None):
    metadata = expansion_metadata(grid_path)
    if metadata is None:
        return
    rounds = [dict(item) for item in metadata.get("rounds", [])]
    if round_index is None:
        prepared = [item for item in rounds if item.get("status") == "prepared"]
        if not prepared:
            return
        round_index = prepared[-1]["round_index"]
    found = False
    for item in rounds:
        if item.get("round_index") == round_index:
            item["status"] = "complete"
            found = True
    if not found:
        raise ValueError(f"Boundary-expansion round {round_index} is not recorded")
    updated = {
        **metadata,
        "status": "complete",
        "completed_rounds": max(
            int(metadata.get("completed_rounds", 0)),
            int(round_index),
        ),
        "rounds": rounds,
    }
    if selected_round is not None:
        updated["selected_round"] = int(selected_round)
    _write_metadata(grid_path, updated)


def mark_boundary_expansion_no_eligible(grid_path, summary):
    """Record that the initial search ended with no selectable configuration.

    Expansion slides the grid around a winner, so a search without one is
    terminal. No round is selected, and no final assignments exist.
    """
    _write_metadata(grid_path, {
        "schema_version": EXPANSION_SCHEMA_VERSION,
        "max_rounds": MAX_EXPANSION_ROUNDS,
        "status": NO_ELIGIBLE_STATUS,
        "completed_rounds": 0,
        "selected_round": None,
        "finalized_selected_round": None,
        "rounds": [],
        "no_eligible_configuration": summary,
    })


def mark_boundary_expansion_finalized(grid_path):
    """Record that final assignments reflect the currently selected round."""
    metadata = expansion_metadata(grid_path)
    if metadata is None:
        return
    updated = {
        **metadata,
        "finalized_selected_round": metadata.get("selected_round"),
    }
    _write_metadata(grid_path, updated)
