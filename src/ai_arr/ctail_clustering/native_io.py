"""Native trajectory I/O isolated from numerical processes and their fork pools.

Public functions never import VMD. They validate requests, launch this module's
private worker in a fresh interpreter, and return only after that child exits.
"""
from __future__ import annotations

from contextlib import contextmanager

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .raw_inputs import _dcd_frames, _sha256, require_local

REPLICAS = tuple(range(37, 47))
CA_SELECTION = ("segname B and name CA and resid 7 to 418",
                "chain B and name CA and resid 7 to 418")


def _rows(values):
    rows = np.asarray(values)
    if (rows.ndim != 2 or rows.shape[1] != 2 or not len(rows)
            or not np.issubdtype(rows.dtype, np.integer) or (rows < 0).any()
            or len(np.unique(rows, axis=0)) != len(rows)):
        raise ValueError("rows must be nonempty unique integer (replica, original-frame) pairs")
    return rows.astype(np.int64, copy=False)


def _replicas(values):
    replicas = np.asarray(values)
    if (replicas.ndim != 1 or not len(replicas) or not np.issubdtype(replicas.dtype, np.integer)
            or (replicas < 0).any() or not np.array_equal(replicas, np.unique(replicas))):
        raise ValueError("replicas must be unique nonnegative integers in increasing order")
    return tuple(map(int, replicas))


def _selection(value):
    choices = [value] if isinstance(value, str) else list(value)
    if not choices or any(not isinstance(item, str) or not item.strip() for item in choices):
        raise ValueError("Atom selections must be nonempty VMD strings or ordered fallback strings")
    return choices


def _inputs(system, tdir, topology, rows=None, *, replicas=REPLICAS, burnin=0):
    if isinstance(burnin, (bool, np.bool_)) or not isinstance(burnin, (int, np.integer)) or burnin < 0:
        raise ValueError("burnin must be a nonnegative integer")
    topology, tdir = Path(topology).absolute(), Path(tdir).absolute()
    allowed = _replicas(replicas)
    selected = None if rows is None else _rows(rows)
    if selected is not None and not np.isin(selected[:, 0], allowed).all():
        raise ValueError("Requested rows include a replica outside replicas")
    used = allowed if selected is None else tuple(map(int, np.unique(selected[:, 0])))
    trajectories = {rep: tdir / f"{system}_rep{rep}_wrapped.dcd" for rep in used}
    # Complete metadata checks before any content access can hydrate a file.
    for path in (topology, *trajectories.values()):
        require_local(path)
    counts = {rep: _dcd_frames(path) for rep, path in trajectories.items()}
    if selected is None:
        if any(count <= burnin for count in counts.values()):
            raise ValueError("Every DCD must contain frames after burnin")
        selected = np.concatenate([np.column_stack((np.full(counts[rep] - burnin, rep),
                                                   np.arange(burnin, counts[rep]))) for rep in used]).astype(np.int64)
    elif any(frame < burnin or frame >= counts[int(rep)] for rep, frame in selected):
        raise ValueError("Requested original frame is before burnin or beyond its DCD header count")
    return dict(system=str(system), topology=str(topology), topology_sha256=_sha256(topology),
                trajectories={str(rep): str(path) for rep, path in trajectories.items()},
                frame_counts={str(rep): count for rep, count in counts.items()}, rows=selected.tolist())


@contextmanager
def native_results(request, module, filename):
    """Run a native worker in an isolated child, including staged source overlays."""
    with tempfile.TemporaryDirectory(prefix="ai-arr-native-io-") as directory:
        root = Path(directory)
        source = root / "request.json"
        source.write_text(json.dumps(request))
        package, _, leaf = module.rpartition(".")
        bootstrap = (
            "import importlib, importlib.util, sys\n"
            f"name = {module!r}\n"
            f"package = importlib.import_module({package!r})\n"
            "spec = importlib.util.spec_from_file_location(name, sys.argv[1])\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "sys.modules[name] = module\n"
            f"setattr(package, {leaf!r}, module)\n"
            "spec.loader.exec_module(module)\n"
            "module.main(['--worker', sys.argv[2]])\n"
        )
        result = subprocess.run([sys.executable, "-c", bootstrap, str(Path(filename).resolve()), str(source)],
                                capture_output=True, text=True,
                                env={**os.environ, "VMDFORCECPUCOUNT": "1"})
        if result.returncode:
            detail = (result.stderr + "\n" + result.stdout)[-6000:]
            raise RuntimeError(f"Native I/O child exited {result.returncode}:\n{detail}")
        yield root


def _run_worker(request):
    with native_results(request, "ai_arr.ctail_clustering.native_io", __file__) as root:
        with np.load(require_local(root / "result.npz"), allow_pickle=False) as stored:
            return {key: stored[key] for key in stored.files}


def _cached_ca(system, topology, burnin, replicas, rows):
    cache = os.environ.get("CTAIL_COORDINATES")
    if cache is None:
        return None
    if not cache.strip():
        raise ValueError("CTAIL_COORDINATES must name a prepared-coordinate archive")
    require_local(topology)
    cache = require_local(cache)
    from .producers.ctail_kscan_pair_rmsd import load_prepared_coordinates
    with np.load(cache, allow_pickle=False) as stored:
        saved_burn = stored["burnin"]
    if saved_burn.shape != () or not np.issubdtype(saved_burn.dtype, np.integer):
        raise ValueError(f"{cache}: invalid prepared burnin")
    saved_burn = int(saved_burn)
    ca, saved_rows, _ = load_prepared_coordinates(cache, system, saved_burn, topology, topology)
    if burnin < saved_burn:
        raise ValueError(f"Requested burnin {burnin} precedes prepared burnin {saved_burn}")
    if rows is None:
        mask = np.isin(saved_rows[:, 0], replicas) & (saved_rows[:, 1] >= burnin)
        wanted = saved_rows[mask]
        if set(wanted[:, 0]) != set(replicas):
            raise ValueError("Prepared coordinates do not contain every requested replica after burnin")
    else:
        wanted = _rows(rows)
        if not np.isin(wanted[:, 0], replicas).all() or (wanted[:, 1] < burnin).any():
            raise ValueError("Requested cache rows are outside replicas or before burnin")
    # Archive validation above established unique, complete, ordered frame keys.
    indices = {tuple(key): index for index, key in enumerate(saved_rows)}
    try:
        positions = np.asarray([indices[tuple(key)] for key in wanted], dtype=np.int64)
    except KeyError as error:
        raise ValueError(f"Requested frame {error.args[0]} is absent from prepared coordinates") from error
    return ca[positions].copy(), wanted.astype(np.int64, copy=True)


def load_ca(system, tdir, topology, burnin, *, replicas=REPLICAS, rows=None, use_cache=True):
    """Load all post-burn frames, or exact explicit keys in their request order.

    An explicitly configured prepared archive must match; it never triggers a
    silent raw reread. Valid cache subsets need no DCD/header access. Explicit
    ``use_cache=False`` forces native extraction when creating a new archive.
    """
    if not isinstance(use_cache, bool):
        raise ValueError("use_cache must be an explicit boolean")
    replicas = _replicas(replicas)
    if isinstance(burnin, (bool, np.bool_)) or not isinstance(burnin, (int, np.integer)) or burnin < 0:
        raise ValueError("burnin must be a nonnegative integer")
    cached = _cached_ca(system, Path(topology), int(burnin), replicas, rows) if use_cache else None
    if cached is not None:
        return cached
    request = _inputs(system, tdir, topology, rows, replicas=replicas, burnin=int(burnin))
    request.update(operation="groups", groups={"ca": list(CA_SELECTION)}, expected_sizes={"ca": 412}, ca_group="ca")
    result = _run_worker(request)
    wanted = np.asarray(request["rows"], dtype=np.int64)
    ca = result["ca"]
    if ca.dtype != np.float32 or ca.shape != (len(wanted), 412, 3) or not np.isfinite(ca).all():
        raise ValueError("Native child returned invalid C-alpha coordinates")
    if not np.array_equal(result["rows"], wanted):
        raise ValueError("Native child returned different frame keys")
    return ca, wanted


def load_reference(topology):
    """Read canonical reference C-alpha coordinates without importing VMD."""
    from .vmd_coordinates import reference_coordinates
    return reference_coordinates(Path(topology))


def minimum_distances(system, tdir, topology, rows, groups, pairs, expected_sizes=None):
    """Return nonperiodic float64 group-pair minima, one column per pair.

    Group values are VMD strings or ordered strings tried only when the prior
    selection is empty. Coordinate differences are evaluated in float64 from
    VMD's float32 coordinates, matching the source nonperiodic distance input.
    """
    rows = _rows(rows)
    groups = {str(name): _selection(value) for name, value in groups.items()}
    pairs = [tuple(pair) for pair in pairs]
    if not groups or not pairs or any(len(pair) != 2 or any(name not in groups for name in pair) for pair in pairs):
        raise ValueError("Distance pairs must name two existing nonempty atom groups")
    expected_sizes = {} if expected_sizes is None else dict(expected_sizes)
    if any(name not in groups or isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1
           for name, size in expected_sizes.items()):
        raise ValueError("expected_sizes must give positive integer sizes of named groups")
    request = _inputs(system, tdir, topology, rows, replicas=np.unique(rows[:, 0]))
    request.update(operation="distances", groups=groups, pairs=pairs,
                   expected_sizes={name: int(size) for name, size in expected_sizes.items()})
    result = _run_worker(request)
    distances = result["distances"]
    if (distances.dtype != np.float64 or distances.shape != (len(rows), len(pairs))
            or not np.isfinite(distances).all() or (distances < 0).any()
            or not np.array_equal(result["rows"], rows)):
        raise ValueError("Native child returned invalid minimum distances or frame keys")
    return distances


def load_atom_groups(system, tdir, topology, rows, groups, expected_sizes=None, *, backbone_residues=None):
    """Read requested frames once per replica, returning coordinates and atom identity.

    Optional chain-B backbone angles are evaluated in the same native pass;
    no additional DCD read is needed. The canonical topology owns atom order.
    """
    rows = _rows(rows)
    groups = {name: _selection(value) for name, value in groups.items()}
    reserved = {"rows", "phi", "psi", "angle_residues"}
    if (not groups or any(not isinstance(name, str) or not name.isidentifier()
                          or name.startswith("__") or name in reserved for name in groups)):
        raise ValueError("Atom groups require distinct nonreserved identifier names")
    expected_sizes = {} if expected_sizes is None else dict(expected_sizes)
    if any(name not in groups or isinstance(size, bool) or not isinstance(size, int) or size < 1
           for name, size in expected_sizes.items()):
        raise ValueError("expected_sizes must give positive atom counts for named groups")
    angles = None if backbone_residues is None else np.asarray(backbone_residues)
    if angles is not None and (angles.ndim != 1 or not len(angles)
                              or not np.issubdtype(angles.dtype, np.integer)
                              or (np.diff(angles) != 1).any()):
        raise ValueError("Backbone residues must be consecutive ordered integers")
    request = _inputs(system, tdir, topology, rows, replicas=np.unique(rows[:, 0]))
    request.update(operation="groups", groups=groups, expected_sizes=expected_sizes,
                   include_atom_metadata=True,
                   backbone_residues=None if angles is None else angles.tolist())
    result = _run_worker(request)
    if not np.array_equal(result["rows"], rows):
        raise ValueError("Native atom groups returned different ordered frame keys")
    coordinates, metadata = {}, {}
    for name in groups:
        values = result[name]
        names, chains, resids = (result[f"__{field}_{name}"] for field in ("names", "chains", "resids"))
        count = len(names)
        if (values.dtype != np.float32 or values.shape != (len(rows), count, 3) or not count
                or not np.isfinite(values).all() or names.shape != (count,) or chains.shape != (count,)
                or resids.shape != (count,) or names.dtype.kind != "U" or chains.dtype.kind != "U"
                or not np.issubdtype(resids.dtype, np.integer) or (names == "").any()
                or (name in expected_sizes and count != expected_sizes[name])):
            raise ValueError(f"Native atom group {name!r} has invalid coordinates or atom identities")
        coordinates[name], metadata[name] = values, dict(names=names, chains=chains, resids=resids)
    output = dict(rows=rows, coordinates=coordinates, atom_metadata=metadata)
    if angles is not None:
        phi, psi = result["phi"], result["psi"]
        if (not np.array_equal(result["angle_residues"], angles)
                or phi.shape != (len(rows), len(angles)) or psi.shape != phi.shape
                or phi.dtype != np.float64 or psi.dtype != np.float64
                or not np.isfinite(phi).all() or not np.isfinite(psi).all()):
            raise ValueError("Native backbone angles have invalid residue order, frame count, or values")
        output.update(phi=phi, psi=psi, angle_residues=angles)
    return output


def _select(atomsel, molid, choices, expected=None):
    for text in choices:
        selection = atomsel(text, molid=molid)
        if len(selection):
            if expected is not None and len(selection) != expected:
                raise ValueError(f"Selection {text!r} has {len(selection)} atoms; expected {expected}")
            return selection
    raise ValueError(f"Empty atom selection: {choices}")


def _read_requested(molecule, molid, dcd, frames):
    frames = np.unique(frames)
    breaks = np.flatnonzero(np.diff(frames) != 1) + 1
    mapping, loaded = {}, 0
    for run in np.split(frames, breaks):
        molecule.read(molid, "dcd", dcd, first=int(run[0]), last=int(run[-1]), stride=1, waitfor=-1)
        for frame in run:
            mapping[int(frame)] = loaded
            loaded += 1
        if molecule.numframes(molid) != loaded:
            raise ValueError(f"{dcd}: VMD loaded {molecule.numframes(molid)} frames; expected {loaded}")
    return mapping


def _read_request(source):
    source = Path(source)
    request = json.loads(source.read_text())
    topology = require_local(request["topology"])
    if _sha256(topology) != request["topology_sha256"]:
        raise ValueError("Topology changed before the native I/O worker started")
    trajectories = request["trajectories"]
    for replica, path in trajectories.items():
        require_local(path)
        if _dcd_frames(Path(path)) != request["frame_counts"][replica]:
            raise ValueError(f"{path}: DCD header changed before native I/O")
    return source, request, topology, trajectories, _rows(request["rows"])


def _worker(source):
    from vmd import atomsel, molecule, vmdnumpy

    source, request, topology, trajectories, rows = _read_request(source)
    operation = request["operation"]
    arrays = {"rows": rows}
    angle_residues = request.get("backbone_residues")
    if angle_residues is not None:
        arrays.update(angle_residues=np.asarray(angle_residues, dtype=np.int64),
                      phi=np.empty((len(rows), len(angle_residues)), dtype=np.float64),
                      psi=np.empty((len(rows), len(angle_residues)), dtype=np.float64))
    if operation == "distances":
        arrays["distances"] = np.empty((len(rows), len(request["pairs"])), dtype=np.float64)
    for replica in np.unique(rows[:, 0]):
        positions = np.flatnonzero(rows[:, 0] == replica)
        molid = molecule.load("pdb", str(topology))
        try:
            selections = {name: _select(atomsel, molid, choices, request["expected_sizes"].get(name))
                          for name, choices in request["groups"].items()}
            angle_selection = None
            if angle_residues is not None:
                angle_selection = atomsel("chain B and name CA and resid "
                                          + " ".join(map(str, angle_residues)), molid=molid)
                if list(angle_selection.resid) != angle_residues:
                    raise ValueError("Backbone C-alpha residues differ from the requested order")
            if request.get("ca_group") and list(selections[request["ca_group"]].resid) != list(range(7, 419)):
                raise ValueError("C-alpha residues must be exactly 7..418 in atom order")
            indices = {name: np.asarray(selection.index, dtype=np.int64) for name, selection in selections.items()}
            if operation == "groups":
                for name, index in indices.items():
                    if request.get("include_atom_metadata"):
                        for field in ("names", "chains", "resids"):
                            attribute = {"names": "name", "chains": "chain", "resids": "resid"}[field]
                            value = np.asarray(getattr(selections[name], attribute))
                            key = f"__{field}_{name}"
                            if key in arrays and not np.array_equal(arrays[key], value):
                                raise ValueError(f"Atom identity/order differs between replicas: {name}/{field}")
                            arrays[key] = value
                    shape = (len(rows), len(index), 3)
                    if name in arrays and arrays[name].shape != shape:
                        raise ValueError("Atom group size differs between replicas")
                    if name not in arrays:
                        arrays[name] = np.empty(shape, dtype=np.float32)
            molecule.delframe(molid, 0, 0)
            frames = _read_requested(molecule, molid, trajectories[str(replica)], rows[positions, 1])
            for position in positions:
                local_frame = frames[int(rows[position, 1])]
                xyz = vmdnumpy.timestep(molid, local_frame)
                if angle_selection is not None:
                    molecule.set_frame(molid, local_frame)
                    angle_selection.frame = local_frame
                    angle_selection.update()
                    arrays["phi"][position] = angle_selection.phi
                    arrays["psi"][position] = angle_selection.psi
                if operation == "groups":
                    for name, index in indices.items():
                        arrays[name][position] = xyz[index]
                else:
                    for column, (first, second) in enumerate(request["pairs"]):
                        # Match the source distance routine's float32
                        # displacement followed by double norm arithmetic.
                        delta = (xyz[indices[first]][:, None, :] - xyz[indices[second]][None, :, :]).astype(np.float64)
                        arrays["distances"][position, column] = np.sqrt(np.sum(delta * delta, axis=2)).min()
        finally:
            molecule.delete(molid)
    if any(np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all()
           for array in arrays.values()):
        raise ValueError("Native I/O returned nonfinite coordinates or distances")
    with (source.parent / "result.npz").open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    if _sha256(topology) != request["topology_sha256"]:
        raise ValueError("Topology changed during native I/O")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path, help=argparse.SUPPRESS)
    _worker(parser.parse_args(argv).worker)


if __name__ == "__main__":
    main()
