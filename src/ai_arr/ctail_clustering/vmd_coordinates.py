"""Validate and prepare canonical C-alpha coordinates through native-I/O children.

This module never imports VMD; preparation can safely precede numerical fork
pools in the same parent interpreter.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .raw_inputs import SystemInput, _dcd_frames, _sha256, expected_rows, require_local, system_input


def reference_coordinates(topology: Path) -> np.ndarray:
    """Read ordered C-alpha coordinates with the same float32 precision as VMD."""
    segment, chain = [], []
    with require_local(topology).open(encoding="ascii") as handle:
        for line in handle:
            if line[:6].strip() not in ("ATOM", "HETATM") or line[12:16].strip() != "CA":
                continue
            if line[72:76].strip() != "B" and line[21:22] != "B":
                continue
            try:
                resid = int(line[22:26])
                if not 7 <= resid <= 418:
                    continue
                xyz = [float(line[start:start + 8]) for start in (30, 38, 46)]
            except ValueError as error:
                raise ValueError(f"{topology}: malformed C-alpha PDB record") from error
            if line[72:76].strip() == "B":
                segment.append((resid, xyz))
            if line[21:22] == "B":
                chain.append((resid, xyz))
    selected = segment if segment else chain
    if [resid for resid, _ in selected] != list(range(7, 419)):
        raise ValueError(f"{topology}: reference must contain exactly the ordered 412 B C-alpha residues 7-418")
    reference = np.asarray([xyz for _, xyz in selected], dtype=np.float32).astype(np.float64)
    if not np.isfinite(reference).all():
        raise ValueError(f"{topology}: reference C-alpha coordinates are not finite")
    return reference


def prepare_coordinates(spec: SystemInput, output: Path, *, burnin: int | None = None) -> Path:
    """Validate all inputs before VMD I/O, then create one new coordinate archive."""
    from .native_io import load_ca
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite prepared coordinates: {output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"Prepared-coordinate output directory does not exist: {output.parent}")
    burn = spec.burnin if burnin is None else burnin
    if (isinstance(burn, (bool, np.bool_)) or not isinstance(burn, (int, np.integer))
            or not spec.burnin <= burn < spec.frames_per_replica):
        raise ValueError(f"burnin must be an integer from {spec.burnin} through {spec.frames_per_replica - 1}")
    if tuple(spec.replicas) != tuple(range(37, 47)):
        raise ValueError("Prepared coordinates require all ten ordered replicas 37 through 46")
    rows = expected_rows(replace(spec, burnin=int(burn)))
    trajectories = [spec.traj_dir / f"{spec.target}_rep{rep}_wrapped.dcd" for rep in spec.replicas]
    # Finish every metadata check before opening even the resident headers.
    for path in (spec.topology, *trajectories):
        require_local(path)
    digest = _sha256(spec.topology)
    if digest != spec.reference_sha256:
        raise ValueError(f"{spec.topology}: topology SHA256 differs from the verified canonical simulation start")
    counts = np.asarray([_dcd_frames(path) for path in trajectories], dtype=np.int64)
    if not np.array_equal(counts, np.full(10, spec.frames_per_replica)):
        raise ValueError(f"DCD frame counts {counts.tolist()} differ from the canonical {spec.frames_per_replica} frames per replica")
    reference = reference_coordinates(spec.topology)
    ca, actual_rows = load_ca(spec.target, spec.traj_dir, spec.topology, int(burn),
                              replicas=spec.replicas, rows=rows, use_cache=False)
    if ca.dtype != np.float32 or ca.shape != (len(rows), 412, 3) or not np.isfinite(ca).all():
        raise ValueError(f"Native reader returned an invalid C-alpha coordinate array {ca.shape}/{ca.dtype}")
    if actual_rows.dtype != np.int64 or not np.array_equal(actual_rows, rows):
        raise ValueError("Native reader returned different or non-int64 ordered frame keys")
    for replica, count in zip(spec.replicas, counts):
        size = int(count) - int(burn)
        print(f"{spec.target} replica {replica}: {size} frames ({burn}..{int(count) - 1})", flush=True)
    if _sha256(spec.topology) != digest:
        raise ValueError(f"{spec.topology}: topology changed while preparing coordinates")
    with output.open("xb") as handle:
        np.savez_compressed(handle, system=np.asarray(spec.target), burnin=np.int64(burn),
                            replicas=np.asarray(spec.replicas, dtype=np.int64), frame_counts=counts,
                            ca=ca, rows=rows, reference=reference,
                            topology_sha256=np.asarray(digest), reference_sha256=np.asarray(digest))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, choices=("basal", "active"))
    parser.add_argument("--burnin", type=int, help="First original DCD frame (at least the canonical burn-in)")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = prepare_coordinates(system_input(args.state), args.output, burnin=args.burnin)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Prepared coordinates: {result}", flush=True)


if __name__ == "__main__":
    main()
