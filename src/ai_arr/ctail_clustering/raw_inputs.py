"""Canonical inputs for the isolated C-tail numerical producers.

Planning uses metadata only. Explicit preflight may hash a resident topology
and read twelve bytes of each resident DCD; it never downloads cloud files or
opens trajectory coordinates. TAE preparation reads validated saved artifacts.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import os
from pathlib import Path
import stat
import struct
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from ai_arr.clustering.run_results import Run


# Darwin's SF_DATALESS (sys/stat.h): opening such a file can hydrate it.
SF_DATALESS = 0x40000000
RUNTIME_MODULES = ("numpy", "pandas", "scipy", "vmd", "sklearn",
                   "umap", "pynndescent")
_REFERENCE_SHA256 = {
    "basal": "40caa17a81a24d7984d48ef8037c8a543139aaa6df5bc3e9927800605a2520e7",
    "active": "afb2f26eae486f9a23c032587a8a5f1c9243c2bcc822ae9c411b1244568ee946",
}


@dataclass(frozen=True)
class SystemInput:
    state: str
    target: str
    run: Run | None
    burnin: int
    frames_per_replica: int
    tae_clusters: int
    topology: Path
    traj_dir: Path
    reference_sha256: str
    replicas: tuple[int, ...] = tuple(range(37, 47))


def system_input(state: str, tae_run: Path | None = None) -> SystemInput:
    """Resolve the published cohort and an optional model-result directory."""
    from ai_arr.clustering.run_results import Run
    from ai_arr.config import DynamicConfig, target_basal_arr2_hmr, target_v2rpp_arr2dp_hmr

    if state not in _REFERENCE_SHA256:
        raise ValueError(f"Unknown C-tail state {state!r}; choose basal or active")
    layout = DynamicConfig()
    basal = state == "basal"
    layout.real_target = target_basal_arr2_hmr if basal else target_v2rpp_arr2dp_hmr
    run = None
    if tae_run is not None:
        folder = Path(tae_run).absolute()
        name = folder.name.removeprefix("protein_tae_")
        if name == folder.name or not name:
            raise ValueError("TAE run directory must be named protein_tae_<run_id>")
        run = Run(200, 0.1, "0.1", name, folder.parent)
    return SystemInput(
        state=state, target=layout.real_target, run=run,
        burnin=400 if basal else 1000,
        frames_per_replica=4021 if basal else 7586,
        tae_clusters=481 if basal else 835,
        topology=Path(__file__).resolve().parents[3] / layout.pdb_path,
        traj_dir=Path(layout.traj_dir).absolute(),
        reference_sha256=_REFERENCE_SHA256[state],
    )


def expected_rows(spec: SystemInput) -> np.ndarray:
    """Return the complete replica-major cohort in original zero-based frames."""
    integers = (spec.burnin, spec.frames_per_replica, spec.tae_clusters, *spec.replicas)
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
           for value in integers):
        raise ValueError("Burn-in, frame count, cluster count, and replicas must be integers")
    if not 0 <= spec.burnin < spec.frames_per_replica:
        raise ValueError("Burn-in must leave at least one frame per replica")
    if spec.tae_clusters < 1:
        raise ValueError("TAE cluster count must be positive")
    if (not spec.replicas or min(spec.replicas) < 0
            or tuple(sorted(set(spec.replicas))) != tuple(spec.replicas)):
        raise ValueError("Replicas must be unique nonnegative indices in increasing order")
    frames = np.arange(spec.burnin, spec.frames_per_replica, dtype=np.int64)
    return np.column_stack((np.repeat(spec.replicas, len(frames)),
                            np.tile(frames, len(spec.replicas)))).astype(np.int64)


def topology_path(system: str, tdir: str | Path) -> str:
    """Use the explicit topology override or the producer's legacy location.

    There is deliberately no search for an alternate topology when a path is
    missing. The coordinating workflow passes its verified canonical start.
    """
    override = os.environ.get("CTAIL_TOPOLOGY")
    if override is not None:
        if not override.strip():
            raise ValueError("CTAIL_TOPOLOGY must name an explicit topology file")
        return str(Path(override).expanduser())
    return str(Path(tdir) / f"{system}_proteinonly.pdb")


def require_local(path: str | Path) -> Path:
    """Reject missing, empty, nonfile, or dataless input using stat alone."""
    path = Path(path)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Input is not a regular file: {path}")
    if getattr(info, "st_flags", 0) & SF_DATALESS:
        raise ValueError(f"Cloud-only/dataless input: {path}; make it resident explicitly before retrying")
    if info.st_size == 0:
        raise ValueError(f"Input is empty: {path}; restore a complete file before retrying")
    return path


def _artifact_paths(spec: SystemInput) -> tuple[Path, ...]:
    run = spec.run
    if run is None:
        return ()
    return (run.path("umap_cluster_assignments.csv"),
            run.folder / "cluster_stats" / f"{run.prefix}_hdbscan_cluster_statistics.csv",
            run.path("umap_hdbscan_best_params.csv"),
            run.path("umap_hdbscan_full_params.json"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with require_local(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dcd_frames(path: Path) -> int:
    # NSET is at bytes 8..11 of the ordinary 32-bit-record-marker DCD header.
    with require_local(path).open("rb") as handle:
        header = handle.read(12)
    if len(header) != 12 or header[4:8] != b"CORD":
        raise ValueError(f"Invalid or unsupported coordinate DCD header: {path}")
    for endian in ("<", ">"):
        if struct.unpack(f"{endian}i", header[:4])[0] == 84:
            return struct.unpack(f"{endian}i", header[8:])[0]
    raise ValueError(f"Unsupported DCD record marker (expected 84): {path}")


def preflight(spec: SystemInput, check_dependencies: bool = True,
              inspect_headers: bool = True, *, modules: tuple[str, ...] | None = None,
              check_artifacts: bool = True) -> list[str]:
    """List prerequisites without hydrating files or reading frames.

    ``modules`` may restrict availability checks to a branch's top-level
    import names. Probing dotted names could import their parents, so those
    are rejected rather than violating the metadata-only dependency check.
    """
    issues = []
    try:
        expected_rows(spec)
    except ValueError as error:
        return [str(error)]
    if check_dependencies:
        for module in RUNTIME_MODULES if modules is None else modules:
            if not isinstance(module, str) or not module.isidentifier():
                issues.append(f"Dependency probe must name a top-level Python module: {module!r}")
                continue
            try:
                available = importlib.util.find_spec(module) is not None
            except (ImportError, ValueError) as error:
                issues.append(f"Cannot inspect Python module {module}: {error}")
                continue
            if not available:
                issues.append(f"Required Python module {module} is unavailable; use the verified project environment")
    dcds = [spec.traj_dir / f"{spec.target}_rep{rep}_wrapped.dcd" for rep in spec.replicas]
    resident = set()
    artifacts = _artifact_paths(spec) if check_artifacts else ()
    for path in (spec.topology, *dcds, *artifacts):
        try:
            require_local(path)
        except (OSError, ValueError) as error:
            issues.append(f"{path}: {error}; restore/sync the complete local input before execution")
        else:
            resident.add(path)
    if spec.topology in resident:
        try:
            actual = _sha256(spec.topology)
            if actual != spec.reference_sha256:
                issues.append(f"Reference topology SHA256 differs: {spec.topology}; expected "
                              f"{spec.reference_sha256}, found {actual}; restore the verified simulation start")
        except (OSError, ValueError) as error:
            issues.append(str(error))
    if inspect_headers:
        for path in dcds:
            if path not in resident:
                continue
            try:
                count = _dcd_frames(path)
                if count != spec.frames_per_replica:
                    issues.append(f"{path}: DCD header reports {count} frames; expected "
                                  f"{spec.frames_per_replica}; restore the complete matching trajectory")
            except (OSError, ValueError) as error:
                issues.append(str(error))
    return issues


def _integers(values, description: str, minimum: int = 0) -> np.ndarray:
    try:
        numeric = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{description} must contain integers") from error
    if (not np.isfinite(numeric).all() or not (numeric == np.rint(numeric)).all()
            or (numeric < minimum).any() or (numeric >= 2**63).any()):
        raise ValueError(f"{description} must contain integers >= {minimum}")
    return numeric.astype(np.int64)


def prepare_tae(spec: SystemInput, output: Path, *, verify_cohort=None) -> Path:
    """Join the canonical partition to the full cohort and create a new archive.

    Rank identity comes from the owning saved-artifact readers. It is never
    reconstructed from cluster sizes or the legacy figS10 adapter.
    """
    from ai_arr.clustering.artifacts import load_cluster_assignments
    from ai_arr.clustering.run_results import floor_selection, labels_and_ranks
    from ai_arr.clustering.statistics import calculate_cluster_statistics

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite a TAE archive: {output}")
    if spec.run is None:
        raise ValueError("TAE comparison requires the final model run directory")
    assignments, statistics, best, grid = _artifact_paths(spec)
    for path in (assignments, statistics, best, grid):
        require_local(path)
    _, methods, metadata = load_cluster_assignments(str(spec.run.folder / spec.run.prefix))
    raw_labels, ranks = labels_and_ranks(spec.run)
    raw_labels = _integers(raw_labels, "HDBSCAN labels", minimum=-1)
    ranks = _integers(ranks, "HDBSCAN ranks", minimum=-1)
    if not np.array_equal(methods["HDBSCAN"], raw_labels):
        raise ValueError("The owning assignment readers returned different HDBSCAN labels")
    rows = expected_rows(spec)
    keys = [(item["traj"], item["frame"]) for item in metadata]
    source = pd.MultiIndex.from_tuples(keys)
    wanted = pd.MultiIndex.from_arrays(rows.T)
    if (not source.is_unique or len(source) != len(wanted)
            or not source.difference(wanted).empty or not wanted.difference(source).empty):
        raise ValueError("Canonical assignments do not contain the complete replica/frame cohort")
    if len(ranks) != len(source) or len(raw_labels) != len(source):
        raise ValueError("Assignment labels/ranks and frame metadata differ in length")
    if not np.array_equal(raw_labels == -1, ranks == -1):
        raise ValueError("HDBSCAN noise labels and ranks disagree")
    clustered = np.unique(ranks[ranks >= 0])
    if not np.array_equal(clustered, np.arange(spec.tae_clusters)):
        raise ValueError(f"HDBSCAN ranks must cover exactly 0..{spec.tae_clusters - 1}")
    order = source.get_indexer(wanted)
    labels = ranks[order] + 1
    sizes = np.bincount(labels, minlength=spec.tae_clusters + 1)[1:]

    stats = pd.read_csv(statistics)
    missing = {"rank_id", "cluster_id", "size"} - set(stats)
    if missing:
        raise ValueError(f"{statistics}: missing cluster statistics columns {sorted(missing)}")
    stat_ranks = _integers(stats.rank_id, "Cluster statistics rank_id")
    stat_labels = _integers(stats.cluster_id, "Cluster statistics cluster_id")
    stat_sizes = _integers(stats["size"], "Cluster statistics size", minimum=1)
    stat_order = np.argsort(stat_ranks)
    if not np.array_equal(stat_ranks[stat_order], np.arange(spec.tae_clusters)):
        raise ValueError("Cluster statistics rank_id must be unique and cover every canonical rank")
    if not np.array_equal(stat_sizes[stat_order], sizes):
        raise ValueError("Cluster statistics sizes differ from assignment rank sizes")
    for rank, raw in enumerate(stat_labels[stat_order]):
        if not np.array_equal(raw_labels == raw, ranks == rank):
            raise ValueError(f"Cluster statistics raw label differs from assignment rank {rank}")
    canonical_stats = calculate_cluster_statistics(methods, metadata, method="HDBSCAN")
    if not np.array_equal(stat_labels[stat_order], [item["cluster_id"] for item in canonical_stats]):
        raise ValueError("Assignment ranks differ from the owning cluster-size/tie ordering")

    # The owning reader defines the first ranked row as the floor selection;
    # the persisted table may retain additional ranked configurations.
    if pd.read_csv(best).empty:
        raise ValueError(f"{best}: selected configuration table is empty")
    selected = floor_selection(spec.run)
    if selected is None:
        raise ValueError("The canonical run has no selected floor configuration")
    if not {"n_clusters", "n_noise"} <= set(selected.index):
        raise ValueError("Selected parameters must include n_clusters and n_noise")
    counts = _integers(selected[["n_clusters", "n_noise"]], "Selected cluster/noise counts")
    expected_counts = np.array([spec.tae_clusters, np.count_nonzero(labels == 0)])
    if not np.array_equal(counts, expected_counts):
        raise ValueError(f"Selected cluster/noise counts {counts.tolist()} differ from assignments "
                         f"{expected_counts.tolist()}")
    if verify_cohort is not None:
        verify_cohort(spec, rows, labels, sizes)

    # Exclusive creation also prevents a concurrent creator being overwritten.
    with output.open("xb") as handle:
        np.savez_compressed(handle, rows=rows, label=labels)
    return output
