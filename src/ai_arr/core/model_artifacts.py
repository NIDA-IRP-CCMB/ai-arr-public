"""Validated storage and discovery for residue-model run artifacts."""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import cast

CHECKPOINTS_DIRNAME = "checkpoints"
TRAINING_ARCHIVE_NAME = "training_artifacts.zip"
ARCHIVE_SCHEMA_VERSION = 1


class ModelArtifactError(ValueError):
    """Raised when a model run does not satisfy the artifact-layout contract."""


@dataclass(frozen=True)
class LooseRunInventory:
    model_prefix: str
    run_id: str
    member_indices: tuple[int, ...]
    checkpoint_pairs: tuple[tuple[Path, Path], ...]
    loss_curves: tuple[Path, ...]
    training_logs: tuple[Path, ...]
    log_layout: str

    @property
    def checkpoint_paths(self) -> tuple[Path, ...]:
        return tuple(path for pair in self.checkpoint_pairs for path in pair)

    @property
    def diagnostic_files(self) -> tuple[tuple[str, Path], ...]:
        return tuple((f"loss_curves/{path.name}", path) for path in self.loss_curves) + tuple(
            (f"logs/{path.name}", path) for path in self.training_logs
        )


def _indexed_paths(directory: Path, prefix: str, suffix: str) -> dict[int, Path]:
    pattern = re.compile(rf"{re.escape(prefix)}_(\d+){re.escape(suffix)}")
    indexed = {}
    for path in directory.glob(f"{prefix}_*{suffix}"):
        match = pattern.fullmatch(path.name)
        if match:
            indexed[int(match.group(1))] = path
    return indexed


def run_id_from_model_prefix(model_prefix: str) -> str:
    prefix = "protein_tae_"
    if not model_prefix.startswith(prefix) or model_prefix == prefix:
        raise ModelArtifactError(
            f"Unsupported residue-model prefix '{model_prefix}'; expected protein_tae_<RUN_ID>"
        )
    return model_prefix.removeprefix(prefix)


def _checkpoint_inventory(
    directory: Path, model_prefix: str, run_id: str
) -> tuple[tuple[int, ...], tuple[tuple[Path, Path], ...]]:
    weights = _indexed_paths(directory, model_prefix, ".pth")
    configs = _indexed_paths(directory, model_prefix, ".json")
    if not weights and not configs:
        raise ModelArtifactError(f"No checkpoint files found for '{model_prefix}'")
    if weights.keys() != configs.keys():
        raise ModelArtifactError(
            "Checkpoint weights/configs are not paired: "
            f"missing JSON for {sorted(weights.keys() - configs.keys())}, "
            f"missing PTH for {sorted(configs.keys() - weights.keys())}"
        )

    indices = tuple(sorted(weights))
    if indices != tuple(range(len(indices))):
        raise ModelArtifactError(
            f"Checkpoint member indices must be contiguous from zero; found {list(indices)}"
        )

    declared_sizes = set()
    for index in indices:
        config_path = configs[index]
        try:
            config = json.loads(config_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelArtifactError(f"Cannot read checkpoint config {config_path}: {exc}") from exc
        if not isinstance(config, dict):
            raise ModelArtifactError(f"Checkpoint config must contain a JSON object: {config_path}")
        if config.get("model_index", index) != index:
            raise ModelArtifactError(
                f"Config {config_path} declares model_index={config.get('model_index')}, expected {index}"
            )
        if str(config.get("ensemble_run_id", run_id)) != run_id:
            raise ModelArtifactError(
                f"Config {config_path} declares ensemble_run_id={config.get('ensemble_run_id')}, "
                f"expected {run_id}"
            )
        size = config.get("ensemble_size")
        if size is not None:
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                raise ModelArtifactError(f"Config {config_path} has invalid ensemble_size={size}")
            declared_sizes.add(size)

    if len(declared_sizes) > 1:
        raise ModelArtifactError(f"Checkpoint configs disagree on ensemble_size: {declared_sizes}")
    if declared_sizes and declared_sizes != {len(indices)}:
        raise ModelArtifactError(
            f"Checkpoint configs declare ensemble_size={next(iter(declared_sizes))}, "
            f"but found {len(indices)} members"
        )
    return indices, tuple((weights[index], configs[index]) for index in indices)


def _require_indexed_files(
    directory: Path,
    prefix: str,
    suffix: str,
    indices: tuple[int, ...],
    label: str,
) -> tuple[Path, ...]:
    found = _indexed_paths(directory, prefix, suffix)
    expected = set(indices)
    if set(found) != expected:
        raise ModelArtifactError(
            f"{label} do not match checkpoint members: "
            f"missing {sorted(expected - set(found))}, unexpected {sorted(set(found) - expected)}"
        )
    return tuple(found[index] for index in indices)


def _optional_indexed_files(
    directory: Path,
    prefix: str,
    suffix: str,
    indices: tuple[int, ...],
    label: str,
) -> tuple[Path, ...]:
    found = _indexed_paths(directory, prefix, suffix)
    unexpected = set(found) - set(indices)
    if unexpected:
        raise ModelArtifactError(
            f"{label} contain unexpected member indices: {sorted(unexpected)}"
        )
    return tuple(found[index] for index in indices if index in found)


def inventory_loose_run(run_dir: str | os.PathLike, model_prefix: str) -> LooseRunInventory:
    """Validate loose artifacts from either array or serial ensemble training."""
    directory = Path(run_dir)
    run_id = run_id_from_model_prefix(model_prefix)
    indices, checkpoint_pairs = _checkpoint_inventory(directory, model_prefix, run_id)
    loss_curves = _optional_indexed_files(
        directory, f"protein_loss_curve_{run_id}", ".png", indices, "Loss curves"
    )

    indexed_logs = _indexed_paths(directory, f"protein_train_{run_id}", ".log")
    shared_log = directory / f"protein_train_{run_id}.log"
    if shared_log.is_file() and indexed_logs:
        raise ModelArtifactError(
            "Training logs mix serial and array layouts; use either one shared log or indexed logs"
        )
    if shared_log.is_file():
        training_logs, log_layout = (shared_log,), "shared"
    else:
        training_logs = _require_indexed_files(
            directory, f"protein_train_{run_id}", ".log", indices, "Indexed training logs"
        )
        log_layout = "indexed"

    return LooseRunInventory(
        model_prefix,
        run_id,
        indices,
        checkpoint_pairs,
        loss_curves,
        training_logs,
        log_layout,
    )


def _write_training_archive(path: Path, inventory: LooseRunInventory) -> None:
    manifest = {
        "schema_version": ARCHIVE_SCHEMA_VERSION,
        "model_prefix": inventory.model_prefix,
        "run_id": inventory.run_id,
        "member_indices": list(inventory.member_indices),
        "loss_curve_indices": [
            int(path.stem.rsplit("_", 1)[1]) for path in inventory.loss_curves
        ],
        "log_layout": inventory.log_layout,
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for archive_name, source in inventory.diagnostic_files:
            archive.write(source, archive_name)
        info = zipfile.ZipInfo("manifest.json", date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _expected_archive_names(manifest: dict, path: Path) -> set[str]:
    model_prefix = manifest.get("model_prefix")
    run_id = manifest.get("run_id")
    indices = manifest.get("member_indices")
    loss_curve_indices = manifest.get("loss_curve_indices", indices)
    log_layout = manifest.get("log_layout", "indexed")
    if (
        not isinstance(model_prefix, str)
        or not isinstance(run_id, str)
        or run_id_from_model_prefix(model_prefix) != run_id
        or not isinstance(indices, list)
        or log_layout not in {"shared", "indexed"}
        or not all(
            isinstance(index, int) and not isinstance(index, bool) for index in indices
        )
        or indices != list(range(len(indices)))
        or not isinstance(loss_curve_indices, list)
        or not all(
            isinstance(index, int) and not isinstance(index, bool)
            for index in loss_curve_indices
        )
        or loss_curve_indices != sorted(set(loss_curve_indices))
        or not set(loss_curve_indices).issubset(indices)
    ):
        raise ModelArtifactError(f"Invalid run metadata in {path}")
    indices = cast(list[int], indices)
    loss_curve_indices = cast(list[int], loss_curve_indices)
    names = {
        f"loss_curves/protein_loss_curve_{run_id}_{index}.png"
        for index in loss_curve_indices
    }
    if log_layout == "shared":
        names.add(f"logs/protein_train_{run_id}.log")
    else:
        names.update(f"logs/protein_train_{run_id}_{index}.log" for index in indices)
    return names | {"manifest.json"}


def validate_training_archive(
    archive_path: str | os.PathLike,
    *,
    expected_model_prefix: str | None = None,
) -> dict[str, object]:
    """Validate the manifest, expected diagnostic names, and ZIP CRCs."""
    path = Path(archive_path)
    try:
        with zipfile.ZipFile(path) as archive:
            corrupt_entry = archive.testzip()
            if corrupt_entry:
                raise ModelArtifactError(f"Corrupt archive member: {corrupt_entry}")
            try:
                manifest = json.loads(archive.read("manifest.json"))
            except (KeyError, json.JSONDecodeError) as exc:
                raise ModelArtifactError(f"Invalid archive manifest in {path}: {exc}") from exc
            if not isinstance(manifest, dict) or manifest.get("schema_version") != ARCHIVE_SCHEMA_VERSION:
                raise ModelArtifactError(f"Unsupported or invalid archive manifest in {path}")
            if expected_model_prefix and manifest.get("model_prefix") != expected_model_prefix:
                raise ModelArtifactError(
                    f"Archive model_prefix={manifest.get('model_prefix')} does not match "
                    f"{expected_model_prefix}"
                )

            archive_names = archive.namelist()
            if len(archive_names) != len(set(archive_names)):
                raise ModelArtifactError(f"Archive contains duplicate member names in {path}")
            if set(archive_names) != _expected_archive_names(manifest, path):
                raise ModelArtifactError(f"Archive entries do not match run metadata in {path}")
    except (OSError, zipfile.BadZipFile) as exc:
        raise ModelArtifactError(f"Cannot read training archive {path}: {exc}") from exc
    return manifest


def discover_checkpoint_prefixes(base_prefix: str | os.PathLike) -> list[str]:
    """Discover a complete ensemble in the required checkpoints directory."""
    base = Path(base_prefix)
    checkpoint_dir = base.parent / CHECKPOINTS_DIRNAME
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Required checkpoint directory does not exist: {checkpoint_dir}")
    indices, _ = _checkpoint_inventory(
        checkpoint_dir, base.name, run_id_from_model_prefix(base.name)
    )
    return [str(checkpoint_dir / f"{base.name}_{index}") for index in indices]


def validate_organized_run(run_dir: str | os.PathLike, model_prefix: str) -> tuple[int, ...]:
    directory = Path(run_dir)
    run_id = run_id_from_model_prefix(model_prefix)
    loose = [
        path
        for prefix, suffix in (
            (model_prefix, ".pth"),
            (model_prefix, ".json"),
            (f"protein_loss_curve_{run_id}", ".png"),
            (f"protein_train_{run_id}", ".log"),
        )
        for path in _indexed_paths(directory, prefix, suffix).values()
    ]
    shared_log = directory / f"protein_train_{run_id}.log"
    if shared_log.exists():
        loose.append(shared_log)
    if loose:
        raise ModelArtifactError(
            f"Loose managed artifacts remain beside the organized layout: {[p.name for p in loose]}"
        )

    prefixes = discover_checkpoint_prefixes(directory / model_prefix)
    checkpoint_indices = tuple(int(Path(prefix).name.rsplit("_", 1)[1]) for prefix in prefixes)
    manifest = validate_training_archive(
        directory / TRAINING_ARCHIVE_NAME, expected_model_prefix=model_prefix
    )
    if tuple(cast(list[int], manifest["member_indices"])) != checkpoint_indices:
        raise ModelArtifactError("Training archive members do not match checkpoint members")
    return checkpoint_indices


def organize_model_run(
    run_dir: str | os.PathLike,
    model_prefix: str,
    *,
    dry_run: bool = False,
) -> LooseRunInventory:
    """Atomically move checkpoints and archive diagnostics after validation."""
    directory = Path(run_dir)
    checkpoint_dir = directory / CHECKPOINTS_DIRNAME
    archive_path = directory / TRAINING_ARCHIVE_NAME
    if checkpoint_dir.exists() or archive_path.exists():
        if checkpoint_dir.is_dir() and archive_path.is_file():
            validate_organized_run(directory, model_prefix)
            raise ModelArtifactError(f"Run is already organized: {directory}")
        raise ModelArtifactError(
            f"Incomplete organized layout in {directory}; both {CHECKPOINTS_DIRNAME}/ "
            f"and {TRAINING_ARCHIVE_NAME} are required"
        )

    inventory = inventory_loose_run(directory, model_prefix)
    if dry_run:
        return inventory

    token = uuid.uuid4().hex
    staged_dir = directory / f".{CHECKPOINTS_DIRNAME}.{token}.tmp"
    staged_archive = directory / f".{TRAINING_ARCHIVE_NAME}.{token}.tmp"
    committed = False
    try:
        _write_training_archive(staged_archive, inventory)
        validate_training_archive(staged_archive, expected_model_prefix=model_prefix)
        staged_dir.mkdir()
        for source in inventory.checkpoint_paths:
            os.replace(source, staged_dir / source.name)
        os.replace(staged_dir, checkpoint_dir)
        os.replace(staged_archive, archive_path)
        committed = True
        for _, source in inventory.diagnostic_files:
            source.unlink()
        validate_organized_run(directory, model_prefix)
    except Exception:
        if not committed:
            source_dir = checkpoint_dir if checkpoint_dir.is_dir() else staged_dir
            if source_dir.is_dir():
                for original in inventory.checkpoint_paths:
                    moved = source_dir / original.name
                    if moved.exists() and not original.exists():
                        os.replace(moved, original)
            if checkpoint_dir.is_dir():
                shutil.rmtree(checkpoint_dir)
            if archive_path.exists():
                archive_path.unlink()
        raise
    finally:
        if staged_dir.exists():
            shutil.rmtree(staged_dir)
        if staged_archive.exists():
            staged_archive.unlink()
    return inventory


def find_loose_model_runs(root: str | os.PathLike) -> list[tuple[Path, str]]:
    """Find unique loose residue-model ensemble prefixes below a root directory."""
    candidates = {
        (path.parent, path.stem.rsplit("_", 1)[0])
        for path in Path(root).rglob("protein_tae_*_0.pth")
        if path.parent.name != CHECKPOINTS_DIRNAME
    }
    return sorted(candidates, key=lambda item: (str(item[0]), item[1]))
