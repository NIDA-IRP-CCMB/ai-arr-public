"""Resolve model-run directories without creating or moving any files.

Only standard-library modules and the lightweight project configuration are
imported, so shell workflows can share the analysis path policy without
loading the scientific runtime.
"""

from __future__ import annotations

import os
from pathlib import Path

from ai_arr import config


_CONFIGURED_SUBDIR = object()


def collection_for_target(target: str | None) -> str:
    """Return the established collection name, rejecting unknown targets."""
    try:
        return config.model_import_collections[target]
    except KeyError:
        choices = ", ".join(sorted(config.model_import_collections))
        raise ValueError(
            f"A known target is required for a new model-run directory; "
            f"got {target!r}. Choose one of: {choices}"
        ) from None


def _validate_model_prefix(model_prefix: str) -> None:
    if (
        not isinstance(model_prefix, str)
        or not model_prefix
        or model_prefix in (".", "..")
        or "/" in model_prefix
        or "\\" in model_prefix
    ):
        raise ValueError("model_prefix must be a non-empty run name without directory components")


def _existing_run_directories(
    plot_root: Path, model_prefix: str, *, parent_depth: int = 2,
) -> list[Path]:
    """Find a run below the requested number of eligible parent levels."""
    candidates = []
    parents = [plot_root]
    for depth in range(parent_depth + 1):
        next_parents = []
        for parent in parents:
            if not parent.is_dir():
                continue
            candidate = parent / model_prefix
            if candidate.is_dir():
                candidates.append(candidate)
            if depth < parent_depth:
                next_parents.extend(
                    path for path in sorted(parent.iterdir())
                    if not path.name.startswith("_") and path.is_dir()
                )
        parents = next_parents
    return candidates


def canonical_run_directory(
    model_prefix: str,
    target: str | None,
    *,
    plot_root: str | os.PathLike | None = None,
    import_subdir=_CONFIGURED_SUBDIR,
) -> Path:
    """Return a new run's configured destination, independent of existing runs.

    This pure path operation also supplies the destination for explicit layout
    migrations. It neither probes nor changes the filesystem.
    """
    _validate_model_prefix(model_prefix)
    root = Path(config.plot_dir if plot_root is None else plot_root)
    subdir = config.model_import_plot_subdir if import_subdir is _CONFIGURED_SUBDIR else import_subdir
    if subdir is None:
        if target is not None:
            collection_for_target(target)
        return root / model_prefix
    return root / subdir / collection_for_target(target) / model_prefix


def resolve_run_directory(
    model_prefix: str,
    target: str | None = None,
    *,
    plot_root: str | os.PathLike | None = None,
    import_subdir=_CONFIGURED_SUBDIR,
    existing_only: bool = False,
) -> Path | None:
    """Find an existing run, or select its condition's new import directory.

    Existing direct, historical, flat-import, and collection directories remain
    at their current locations. Distinct copies of a run are an error, even if
    one is at the canonical destination. Symlink aliases of the same directory
    count once and the returned path preserves the configured spelling.

    A target is required only when selecting a new destination. An existing-only
    query returns ``None`` for a missing run. No query creates directories.
    Passing ``import_subdir=None`` preserves the configured direct-output mode.
    """
    _validate_model_prefix(model_prefix)
    root = Path(config.plot_dir if plot_root is None else plot_root)
    subdir = config.model_import_plot_subdir if import_subdir is _CONFIGURED_SUBDIR else import_subdir
    matches = _existing_run_directories(root, model_prefix)
    # Explicitly configured import roots may be nested or outside plot_root;
    # retain both their flat layout and their condition collections.
    if subdir is not None:
        matches.extend(_existing_run_directories(root / subdir, model_prefix, parent_depth=1))
    unique = {}
    for path in matches:
        unique.setdefault(path.resolve(strict=True), path)
    if len(unique) > 1:
        locations = ", ".join(str(path) for path in unique.values())
        raise ValueError(f"Model run {model_prefix!r} is ambiguous below {root}: {locations}")
    if unique:
        return next(iter(unique.values()))
    if existing_only:
        return None

    destination = canonical_run_directory(
        model_prefix, target, plot_root=root, import_subdir=subdir,
    )
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(f"Model-run destination is not a directory: {destination}")
    return destination
