"""Versioned, target- and replica-sharded cache for residue-token trajectories."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
from typing import Any, Iterable, Mapping
from uuid import uuid4

import numpy as np

try:
    import fcntl
except ImportError:  # pragma: no cover - the project currently targets macOS
    fcntl = None


CACHE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class CachedResidueTrajectory:
    """One processed residue-token trajectory restored from a cache shard."""

    normalized_contacts: np.ndarray
    coordinates: np.ndarray
    chains: np.ndarray
    resids: np.ndarray
    cache_fingerprint: str
    created_at: str


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(item) for item in value), key=repr)
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def stable_fingerprint(value: Any) -> str:
    """Return a deterministic SHA-256 fingerprint for JSON-compatible data."""

    payload = json.dumps(
        _jsonable(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: os.PathLike[str] | str) -> str:
    """Hash a small code or configuration file used by preprocessing."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_file_manifest(paths: Iterable[os.PathLike[str] | str]) -> list[dict[str, Any]]:
    """Describe large scientific sources without hashing their complete contents."""

    entries = []
    for path in sorted({Path(raw_path).expanduser().resolve() for raw_path in paths}):
        if path.exists():
            stat = path.stat()
            entries.append({
                "path": str(path),
                "exists": True,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            })
        else:
            entries.append({"path": str(path), "exists": False})
    return entries


def _safe_component(value: str, field: str) -> str:
    component = str(value)
    if not component or component in {".", ".."} or Path(component).name != component:
        raise ValueError(f"{field} must be a single non-empty path component")
    return component


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(value), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


@contextmanager
def _file_lock(path: Path, *, exclusive: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        if fcntl is not None:
            operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            fcntl.flock(handle.fileno(), operation)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _array_metadata(path: Path, array: np.ndarray) -> dict[str, Any]:
    return {
        "file": path.name,
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "size_bytes": path.stat().st_size,
    }


def _write_array(path: Path, values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values)
    array = np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=values.dtype,
        shape=values.shape,
    )
    array[...] = values
    array.flush()
    metadata = _array_metadata(path, array)
    del array
    return metadata


class ResidueTokenCache:
    """Manage one preprocessing configuration and replica cache shard."""

    def __init__(
            self,
            cache_root: os.PathLike[str] | str,
            target: str,
            source_group: str,
            replica: int,
            variant_configuration: Mapping[str, Any],
    ):
        self.cache_root = Path(cache_root).expanduser().resolve()
        self.target = _safe_component(target, "target")
        self.source_group = _safe_component(source_group, "source_group")
        self.replica = int(replica)
        if self.replica < 0:
            raise ValueError("replica must be non-negative")
        self.variant_configuration = _jsonable(variant_configuration)
        variant = stable_fingerprint(self.variant_configuration)[:16]
        self.dataset_dir = (
            self.cache_root / self.target / self.source_group / "residue_tokens"
        )
        self.replica_dir = (
            self.dataset_dir / "configurations" / variant / f"rep{self.replica}"
        )
        self.generations_dir = self.replica_dir / "generations"
        self.current_path = self.replica_dir / "current.json"

    def _expected_identity(self, configuration, source_files) -> dict[str, Any]:
        identity = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "target": self.target,
            "source_group": self.source_group,
            "replica": self.replica,
            "variant_configuration": self.variant_configuration,
            "configuration": _jsonable(configuration),
            "source_files": _jsonable(source_files),
        }
        identity["fingerprint"] = stable_fingerprint(identity)
        return identity

    def load(self, *, configuration, source_files) -> CachedResidueTrajectory | None:
        """Load a valid shard, returning ``None`` with a logged reason on a miss."""

        with _file_lock(self.replica_dir / ".write.lock", exclusive=False):
            return self._load_locked(
                configuration=configuration,
                source_files=source_files,
            )

    def _load_locked(self, *, configuration, source_files) -> CachedResidueTrajectory | None:
        if not self.current_path.exists():
            logging.info("Residue cache MISS for rep %d: no cache shard", self.replica)
            return None
        try:
            with self.current_path.open(encoding="utf-8") as handle:
                pointer = json.load(handle)
            generation_dir = self.generations_dir / pointer["generation"]
            with (generation_dir / "manifest.json").open(encoding="utf-8") as handle:
                manifest = json.load(handle)

            expected = self._expected_identity(configuration, source_files)
            cached_identity = manifest["identity"]
            if cached_identity.get("schema_version") != CACHE_SCHEMA_VERSION:
                logging.info("Residue cache MISS for rep %d: schema changed", self.replica)
                return None
            if cached_identity.get("configuration") != expected["configuration"]:
                changed = sorted(
                    key
                    for key in set(cached_identity.get("configuration", {}))
                    | set(expected["configuration"])
                    if cached_identity.get("configuration", {}).get(key)
                    != expected["configuration"].get(key)
                )
                logging.info(
                    "Residue cache MISS for rep %d: preprocessing changed (%s)",
                    self.replica,
                    ", ".join(changed) or "unknown field",
                )
                return None
            if cached_identity.get("source_files") != expected["source_files"]:
                logging.info("Residue cache MISS for rep %d: source files changed", self.replica)
                return None
            if cached_identity.get("fingerprint") != expected["fingerprint"]:
                logging.info("Residue cache MISS for rep %d: identity mismatch", self.replica)
                return None

            arrays = {
                name: self._load_array(generation_dir, specification)
                for name, specification in manifest["arrays"].items()
            }
            self._validate_arrays(arrays, configuration)
            logging.info(
                "Residue cache HIT for rep %d: generation=%s, fingerprint=%s",
                self.replica,
                generation_dir,
                expected["fingerprint"][:12],
            )
            return CachedResidueTrajectory(
                normalized_contacts=arrays["normalized_contacts"],
                coordinates=arrays["coordinates"],
                chains=arrays["chains"],
                resids=arrays["resids"],
                cache_fingerprint=expected["fingerprint"],
                created_at=manifest["created_at"],
            )
        except (KeyError, OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            logging.warning(
                "Residue cache MISS for rep %d: invalid cache shard (%s)",
                self.replica,
                exc,
            )
            return None

    @staticmethod
    def _load_array(generation_dir: Path, specification: Mapping[str, Any]) -> np.ndarray:
        path = generation_dir / specification["file"]
        if not path.exists() or path.stat().st_size != specification["size_bytes"]:
            raise ValueError(f"cached array {path.name} is missing or has the wrong size")
        array = np.load(path, mmap_mode="c", allow_pickle=False)
        if list(array.shape) != specification["shape"] or str(array.dtype) != specification["dtype"]:
            raise ValueError(f"cached array {path.name} has the wrong shape or dtype")
        return array

    @staticmethod
    def _validate_arrays(arrays: Mapping[str, np.ndarray], configuration: Mapping[str, Any]) -> None:
        required = {"normalized_contacts", "coordinates", "chains", "resids"}
        if set(arrays) != required:
            raise ValueError(f"cached arrays must be exactly {sorted(required)}")
        normalized = arrays["normalized_contacts"]
        coordinates = arrays["coordinates"]
        chains = arrays["chains"]
        resids = arrays["resids"]
        if normalized.dtype != np.float32 or normalized.ndim != 3:
            raise ValueError("normalized_contacts must be a three-dimensional float32 array")
        if coordinates.dtype != np.float32 or coordinates.ndim != 3 or coordinates.shape[2] != 3:
            raise ValueError("coordinates must have shape (frames, residues, 3) and dtype float32")
        frames, residues, _ = coordinates.shape
        if normalized.shape[0] != frames or normalized.shape[2] != residues:
            raise ValueError("cached contacts and coordinates have incompatible shapes")
        if chains.shape != (residues,) or resids.shape != (residues,):
            raise ValueError("cached chain and residue metadata do not match coordinates")

        subset = configuration.get("num_residues_subset")
        subset_enabled = bool(configuration.get("subset_for_tokens"))
        expected_tokens = int(subset) if subset_enabled and subset is not None else residues
        if expected_tokens > residues:
            raise ValueError("configured residue subset exceeds cached residue count")
        if normalized.shape[1] != expected_tokens:
            raise ValueError("cached token count does not match preprocessing configuration")

    def save(
            self,
            *,
            configuration,
            source_files,
            normalized_contacts,
            coordinates,
            chains,
            resids,
    ) -> str:
        """Atomically publish a processed trajectory and return its fingerprint."""

        arrays = {
            "normalized_contacts": np.asarray(normalized_contacts),
            "coordinates": np.asarray(coordinates),
            "chains": np.asarray(chains),
            "resids": np.asarray(resids),
        }
        self._validate_arrays(arrays, configuration)
        with _file_lock(self.replica_dir / ".write.lock", exclusive=True):
            return self._save_locked(
                configuration=configuration,
                source_files=source_files,
                arrays=arrays,
            )

    def _save_locked(self, *, configuration, source_files, arrays) -> str:
        identity = self._expected_identity(configuration, source_files)
        generation = f"{identity['fingerprint'][:12]}-{uuid4().hex[:12]}"
        generation_dir = self.generations_dir / generation
        generation_dir.mkdir(parents=True, exist_ok=False)
        try:
            array_metadata = {
                name: _write_array(generation_dir / f"{name}.npy", values)
                for name, values in arrays.items()
            }
            manifest = {
                "identity": identity,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "format": {
                    "container": "uncompressed NumPy .npy arrays",
                    "loading": "copy-on-write memory mapping",
                },
                "arrays": array_metadata,
            }
            _write_json_atomic(generation_dir / "manifest.json", manifest)
            self._write_dataset_manifest()
            _write_json_atomic(self.current_path, {
                "generation": generation,
                "fingerprint": identity["fingerprint"],
            })
            self._remove_old_generations(generation)
            logging.info(
                "Residue cache WRITE for rep %d: generation=%s, fingerprint=%s",
                self.replica,
                generation_dir,
                identity["fingerprint"][:12],
            )
            return identity["fingerprint"]
        except Exception:
            shutil.rmtree(generation_dir, ignore_errors=True)
            raise

    def _write_dataset_manifest(self) -> None:
        _write_json_atomic(self.dataset_dir / "manifest.json", {
            "schema_version": CACHE_SCHEMA_VERSION,
            "target": self.target,
            "source_group": self.source_group,
            "layout": "preprocessing-configuration/replica/generation",
            "compression": "none",
            "population": "on demand for requested replicas",
        })

    def _remove_old_generations(self, current_generation: str) -> None:
        for path in self.generations_dir.iterdir():
            if path.is_dir() and path.name != current_generation:
                shutil.rmtree(path, ignore_errors=True)
