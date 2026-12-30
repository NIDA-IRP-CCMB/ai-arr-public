"""Archive the working files of completed clustering stages.

Each completed stage gets one checksum-inventoried archive beside its final
outputs:

- ``<model>_clustering_scan.tar.gz``: the broad scan's working directories
  (``clustering_array*/``, ``clustering_recovery/``), embedding and clustering
  stage logs, Slurm output, resource samples, and timings.
- ``<model>_clustering_stability.tar.gz``: ``clustering_stability/`` and the
  robust-selection logs, Slurm output, and resource samples.

Final outputs (frame embeddings, parameter tables, the run-specific grid,
assignments, and robust-selection outputs) stay loose, as do files owned by
other workflows. A stage is archived only after it completes, so running or
resumable work keeps its live files. An earlier single
``<model>_clustering_diagnostics.tar.gz`` is split into the stage archives.

When a rescan or grid extension finds no eligible configuration, the
selection outputs of the replaced search no longer describe the run. They are
moved into ``<model>_clustering_results.pre-rescan-<stamp>.tar.gz`` before the
scan stage is archived.
"""

from __future__ import annotations

import fnmatch
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from ai_arr.clustering.boundary_expansion import NO_ELIGIBLE_STATUS, expansion_metadata
from ai_arr.clustering.distributed import ARRAY_DIRECTORY_NAME, RECOVERY_DIRECTORY_NAME
from ai_arr.clustering.stability import (
    STABILITY_DIRECTORY_NAME,
    reset_stability_selection,
    stability_outputs_follow_scan,
    stability_selection_outputs_exist,
)


SCAN_STAGE = "scan"
STABILITY_STAGE = "stability"
ARCHIVE_SUFFIXES = {
    SCAN_STAGE: "_clustering_scan.tar.gz",
    STABILITY_STAGE: "_clustering_stability.tar.gz",
}
LEGACY_ARCHIVE_SUFFIX = "_clustering_diagnostics.tar.gz"
MANIFEST_NAME = "clustering_diagnostics_manifest.json"
SCHEMA_VERSION = 2
_READABLE_SCHEMA_VERSIONS = (1, SCHEMA_VERSION)
_SCAN_SLURM_PATTERNS = (
    "embedding_prepare_*",
    "scan_*",
    "expand_*",
    "finalize_*",
    "recover_*",
)
_SUPERSEDED_RESULT_SUFFIXES = (
    "_umap_hdbscan_best_params.csv",
    "_umap_cluster_assignments.csv",
)
_RESCAN_STAMP_PATTERN = re.compile(r"\.pre-rescan-(\d{8}T\d{6}Z)\.tar\.gz$")
_STABILITY_JOB_PATTERN = re.compile(r"^stability(?:_shard|_final)?_(\d+)[._]")
_RESOURCE_PATTERN = re.compile(r"^resources_(\d+)_(.+)$")


@dataclass(frozen=True)
class StageArchiveResult:
    stage: str
    archive_path: Path
    file_count: int
    uncompressed_bytes: int
    archived_new_files: int


def archive_path(model_path_prefix, stage) -> Path:
    return Path(f"{model_path_prefix}{ARCHIVE_SUFFIXES[stage]}")


def _legacy_archive_path(model_path_prefix) -> Path:
    return Path(f"{model_path_prefix}{LEGACY_ARCHIVE_SUFFIX}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _required_outputs(model_path_prefix: Path) -> list[Path]:
    return [
        Path(f"{model_path_prefix}_umap_hdbscan_full_params.csv"),
        Path(f"{model_path_prefix}_umap_hdbscan_best_params.csv"),
        Path(f"{model_path_prefix}_umap_hdbscan_full_params.json"),
        Path(f"{model_path_prefix}_umap_cluster_assignments.csv"),
    ]


def _superseded_result_paths(model_path_prefix: Path) -> list[Path]:
    return [Path(f"{model_path_prefix}{suffix}") for suffix in _SUPERSEDED_RESULT_SUFFIXES]


def _has_no_eligible_configuration(model_path_prefix: Path) -> bool:
    metadata = expansion_metadata(Path(f"{model_path_prefix}_umap_hdbscan_full_params.json"))
    return metadata is not None and metadata.get("status") == NO_ELIGIBLE_STATUS


def _require_scored_outputs(model_path_prefix: Path) -> None:
    """Require the outputs that describe a search without a winner."""
    required = _required_outputs(model_path_prefix)
    missing = [path for path in (required[0], required[2]) if not path.is_file()]
    if missing:
        names = ", ".join(path.name for path in missing)
        raise ValueError(f"Cannot archive an incomplete clustering run; missing: {names}")


def _validate_completed_scan(model_path_prefix: Path) -> None:
    """Require final broad outputs that no expansion round is still changing."""
    if _has_no_eligible_configuration(model_path_prefix):
        # Only the scored rows and the grid describe a search without a winner.
        _require_scored_outputs(model_path_prefix)
        stale = [path for path in _superseded_result_paths(model_path_prefix) if path.exists()]
        if stale:
            names = ", ".join(path.name for path in stale)
            raise ValueError(
                "A clustering run without an eligible configuration still has "
                f"selection outputs: {names}"
            )
        return

    missing = [path for path in _required_outputs(model_path_prefix) if not path.is_file()]
    if missing:
        names = ", ".join(path.name for path in missing)
        raise ValueError(f"Cannot archive an incomplete clustering run; missing: {names}")

    grid_path = Path(f"{model_path_prefix}_umap_hdbscan_full_params.json")
    metadata = expansion_metadata(grid_path)
    if metadata is not None:
        if metadata.get("status", "prepared") == "prepared":
            raise ValueError(
                "Cannot archive a clustering scan while a boundary-expansion round "
                "is prepared or running"
            )
        selected = metadata.get("selected_round")
        finalized = metadata.get("finalized_selected_round")
        if selected != finalized:
            raise ValueError(
                "Cannot archive clustering diagnostics before final assignments "
                f"reflect the selected round ({selected!r} != {finalized!r})"
            )


def _stability_job_ids(names) -> set[str]:
    """Return Slurm job IDs recorded by robust-selection log names."""
    return {
        match.group(1)
        for name in names
        if (match := _STABILITY_JOB_PATTERN.match(name))
    }


def _classify(relative: str, model_name: str, stability_job_ids: set[str]) -> str | None:
    """Return the stage that owns a run-directory file, or ``None`` to keep it loose."""
    path = PurePosixPath(relative)
    top = path.parts[0]
    name = path.name
    if len(path.parts) > 1:
        if top == STABILITY_DIRECTORY_NAME:
            return STABILITY_STAGE
        if top.startswith(ARRAY_DIRECTORY_NAME) or top == RECOVERY_DIRECTORY_NAME:
            return SCAN_STAGE
        if top == "slurm" and len(path.parts) == 2:
            if name.startswith("stability_"):
                return STABILITY_STAGE
            resource = _RESOURCE_PATTERN.match(name)
            if resource:
                # Older shard samples lack a stage name; their array IDs are
                # recorded by the robust-selection Slurm logs.
                if (
                        resource.group(2).startswith("stability")
                        or resource.group(1) in stability_job_ids
                ):
                    return STABILITY_STAGE
                return SCAN_STAGE
            if any(fnmatch.fnmatch(name, pattern) for pattern in _SCAN_SLURM_PATTERNS):
                return SCAN_STAGE
            return None
    if name.endswith(".log"):
        if name.startswith(f"{model_name}_cluster_frame_embedding_stability"):
            return STABILITY_STAGE
        if (
                name.startswith(f"{model_name}_cluster_frame_embedding")
                or name.startswith(f"{model_name}_generate_frame_embedding")
                or name == f"{model_name}_clustering_archive.log"
        ):
            return SCAN_STAGE
    return None


def _is_live_job_file(relative: str, live_job_id: str | None) -> bool:
    """Return whether a Slurm file belongs to the job running this archive."""
    if not live_job_id:
        return False
    path = PurePosixPath(relative)
    return (
        path.parts[0] == "slurm"
        and re.search(rf"_{re.escape(live_job_id)}[._]", path.name) is not None
    )


def _loose_stage_files(model_path_prefix: Path, live_job_id: str | None) -> dict[str, list[Path]]:
    run_dir = model_path_prefix.parent
    archive_names = {archive_path(model_path_prefix, stage).name for stage in ARCHIVE_SUFFIXES}
    archive_names.add(_legacy_archive_path(model_path_prefix).name)
    files = [
        path for path in run_dir.rglob("*")
        if (path.is_file() or path.is_symlink()) and path.name not in archive_names
    ]
    slurm_names = [path.name for path in files if path.parent == run_dir / "slurm"]
    stability_ids = _stability_job_ids(slurm_names)
    stage_files = {stage: [] for stage in ARCHIVE_SUFFIXES}
    for path in files:
        relative = path.relative_to(run_dir).as_posix()
        stage = _classify(relative, model_path_prefix.name, stability_ids)
        if stage is None or _is_live_job_file(relative, live_job_id):
            continue
        if path.is_symlink():
            raise ValueError(f"Refusing to archive a symlink: {path}")
        stage_files[stage].append(path)
    return stage_files


def _safe_member_name(name: str) -> bool:
    path = Path(name)
    return not path.is_absolute() and ".." not in path.parts


def _load_existing_archive(archive_file: Path, destination: Path) -> dict[str, dict]:
    """Extract and verify an archive, returning its inventory by member path."""
    if not archive_file.exists():
        return {}
    with tarfile.open(archive_file, "r:gz") as archive:
        members = archive.getmembers()
        if any(not _safe_member_name(member.name) for member in members):
            raise ValueError(f"Unsafe member path in {archive_file}")
        manifest_member = archive.getmember(MANIFEST_NAME)
        manifest_handle = archive.extractfile(manifest_member)
        if manifest_handle is None:
            raise ValueError(f"Missing internal manifest in {archive_file}")
        manifest = json.load(manifest_handle)
        if manifest.get("schema_version") not in _READABLE_SCHEMA_VERSIONS:
            raise ValueError(f"Unsupported clustering archive schema in {archive_file}")
        expected = {item["path"]: item for item in manifest.get("files", [])}
        actual_names = {
            member.name for member in members
            if member.isfile() and member.name != MANIFEST_NAME
        }
        if actual_names != set(expected):
            raise ValueError(
                f"Clustering archive inventory does not match its manifest: {archive_file}"
            )
        for member in members:
            if not member.isfile() or member.name == MANIFEST_NAME:
                continue
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"Could not read {member.name} from {archive_file}")
            output = destination / member.name
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("wb") as handle:
                shutil.copyfileobj(source, handle)
            record = expected[member.name]
            if output.stat().st_size != record["size"] or _sha256(output) != record["sha256"]:
                raise ValueError(f"Checksum mismatch for {member.name} in {archive_file}")
        return expected


def _write_archive(source_root: Path, archive_file: Path, model_name: str, stage: str) -> dict:
    files = sorted(path for path in source_root.rglob("*") if path.is_file())
    records = [
        {
            "path": path.relative_to(source_root).as_posix(),
            "size": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in files
    ]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model_prefix": model_name,
        "stage": stage,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": records,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    temporary = archive_file.with_name(f".{archive_file.name}.tmp-{os.getpid()}")
    try:
        with tarfile.open(temporary, "w:gz") as archive:
            for path in files:
                archive.add(
                    path,
                    arcname=path.relative_to(source_root).as_posix(),
                    recursive=False,
                )
            info = tarfile.TarInfo(MANIFEST_NAME)
            info.size = len(manifest_bytes)
            info.mtime = int(datetime.now(timezone.utc).timestamp())
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(manifest_bytes))
        with tempfile.TemporaryDirectory(prefix="clustering-archive-verify-") as verify_dir:
            verified = _load_existing_archive(temporary, Path(verify_dir))
        if set(verified) != {record["path"] for record in records}:
            raise ValueError(f"Failed to verify newly written archive {temporary}")
        os.replace(temporary, archive_file)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest


def _remove_empty_directories(run_dir: Path, removed: list[Path]) -> None:
    candidates = {path.parent for path in removed}
    for directory in sorted(candidates, key=lambda path: len(path.parts), reverse=True):
        while directory != run_dir and run_dir in directory.parents:
            try:
                directory.rmdir()
            except OSError:
                break
            directory = directory.parent


def _remove_empty_working_directories(run_dir: Path, stages: list[str]) -> None:
    """Remove completed stages' working directories that hold no files.

    Files pruned before archiving, such as a recovered candidate, can leave
    empty directories that no archived file accounted for. Only empty
    directories are removed.
    """
    tops = []
    if SCAN_STAGE in stages:
        tops.extend(run_dir.glob(f"{ARRAY_DIRECTORY_NAME}*"))
        tops.append(run_dir / RECOVERY_DIRECTORY_NAME)
    if STABILITY_STAGE in stages:
        tops.append(run_dir / STABILITY_DIRECTORY_NAME)
    for top in tops:
        if top.is_symlink() or not top.is_dir():
            continue
        directories = [path for path in top.rglob("*") if path.is_dir() and not path.is_symlink()]
        for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
            try:
                directory.rmdir()
            except OSError:
                pass
        try:
            top.rmdir()
        except OSError:
            pass


def archive_completed_clustering(model_path_prefix, *, live_job_id=None) -> list[StageArchiveResult]:
    """Archive each completed clustering stage and remove its loose working files.

    The broad scan must be complete. Robust selection is archived only once all
    of its outputs exist. Files named for ``live_job_id``, the Slurm job
    running this call, are left loose because that job is still writing them.
    Every archive is written and read back against its checksum inventory
    before any loose file or the legacy archive is removed.
    """
    model_path_prefix = Path(model_path_prefix)
    run_dir = model_path_prefix.parent
    if _has_no_eligible_configuration(model_path_prefix):
        _require_scored_outputs(model_path_prefix)
        preserve_superseded_results(model_path_prefix)
    _validate_completed_scan(model_path_prefix)
    loose = _loose_stage_files(model_path_prefix, live_job_id)
    legacy_path = _legacy_archive_path(model_path_prefix)
    # Loose files are archived only for completed stages; the legacy archive's
    # members were already archived and always move to their stage archive.
    completed_stages = [SCAN_STAGE]
    if stability_selection_outputs_exist(model_path_prefix):
        completed_stages.append(STABILITY_STAGE)
    archive_stages = list(completed_stages)

    results = []
    with tempfile.TemporaryDirectory(prefix="clustering-archive-") as temp_dir:
        temp_root = Path(temp_dir)
        staged = {stage: temp_root / stage for stage in ARCHIVE_SUFFIXES}
        for stage in ARCHIVE_SUFFIXES:
            staged[stage].mkdir()
            _load_existing_archive(archive_path(model_path_prefix, stage), staged[stage])
        if legacy_path.exists():
            legacy_root = temp_root / "legacy"
            legacy_root.mkdir()
            legacy_members = _load_existing_archive(legacy_path, legacy_root)
            legacy_ids = _stability_job_ids(
                PurePosixPath(name).name for name in legacy_members
            )
            for name in legacy_members:
                # Everything in the legacy archive was already archived clustering
                # output; unrecognized members stay with the broad scan.
                stage = _classify(name, model_path_prefix.name, legacy_ids) or SCAN_STAGE
                destination = staged[stage] / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(legacy_root / name, destination)
                if stage not in archive_stages:
                    archive_stages.append(stage)

        for stage in archive_stages:
            new_files = loose[stage] if stage in completed_stages else []
            for source in new_files:
                destination = staged[stage] / source.relative_to(run_dir)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            manifest = _write_archive(
                staged[stage],
                archive_path(model_path_prefix, stage),
                model_path_prefix.name,
                stage,
            )
            results.append(StageArchiveResult(
                stage=stage,
                archive_path=archive_path(model_path_prefix, stage),
                file_count=len(manifest["files"]),
                uncompressed_bytes=sum(item["size"] for item in manifest["files"]),
                archived_new_files=len(new_files),
            ))

    removed = [path for stage in completed_stages for path in loose[stage]]
    for path in removed:
        path.unlink()
    legacy_path.unlink(missing_ok=True)
    _remove_empty_directories(run_dir, removed)
    _remove_empty_working_directories(run_dir, completed_stages)
    return results


def retire_stale_stability_selection(model_path_prefix, *, n_points):
    """After a broad finalization, remove the robust-selection outputs and the stability archive when
    the scan's ten-seed shortlist has changed (``stability.stability_outputs_follow_scan``), so that
    the ten-seed stage runs again; keep them when it has not, as after a grid extension that adds no
    configuration to the shortlist. Returns ``None`` (no outputs), ``True`` (kept), or ``False``
    (removed)."""
    follows = stability_outputs_follow_scan(model_path_prefix, n_points=n_points)
    if follows is False:
        reset_stability_selection(model_path_prefix)
        archive_path(model_path_prefix, STABILITY_STAGE).unlink(missing_ok=True)
    return follows


def preserve_archives_for_rescan(model_path_prefix, *, stages=None) -> list[Path]:
    """Rename existing clustering archives so a rescan never merges into them (``stages``: only these
    stage archives; a grid extension keeps the stability archive with its robust selection)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    preserved = []
    stages = ARCHIVE_SUFFIXES if stages is None else stages
    for path in (
            *(archive_path(model_path_prefix, stage) for stage in stages),
            _legacy_archive_path(model_path_prefix),
    ):
        if path.exists():
            target = path.with_name(
                path.name.removesuffix(".tar.gz") + f".pre-rescan-{stamp}.tar.gz"
            )
            os.replace(path, target)
            preserved.append(target)
    return preserved


def preserve_superseded_results(model_path_prefix) -> Path | None:
    """Archive selection outputs that a search without a winner left behind.

    A rescan or grid extension replaces the selected configuration only when
    finalization writes new outputs. When the new search has no eligible
    configuration, the previous best-parameter table and assignments would
    otherwise remain beside results that do not select them. They are moved,
    after a verified write, into
    ``<model>_clustering_results.pre-rescan-<stamp>.tar.gz``, stamped like the
    scan archive that the same rescan preserved.
    """
    model_path_prefix = Path(model_path_prefix)
    stale = [path for path in _superseded_result_paths(model_path_prefix) if path.is_file()]
    if not stale:
        return None
    stamps = [
        match.group(1)
        for path in model_path_prefix.parent.glob(
            f"{model_path_prefix.name}_clustering_scan.pre-rescan-*.tar.gz"
        )
        if (match := _RESCAN_STAMP_PATTERN.search(path.name))
    ]
    stamp = max(stamps) if stamps else datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = model_path_prefix.parent / (
        f"{model_path_prefix.name}_clustering_results.pre-rescan-{stamp}.tar.gz"
    )
    if target.exists():
        raise FileExistsError(f"Refusing to replace preserved clustering results: {target}")
    with tempfile.TemporaryDirectory(prefix="clustering-results-") as temp_dir:
        staged = Path(temp_dir)
        for path in stale:
            shutil.copy2(path, staged / path.name)
        _write_archive(staged, target, model_path_prefix.name, "results")
    for path in stale:
        path.unlink()
    return target
