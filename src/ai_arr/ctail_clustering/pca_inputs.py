"""Prepare Cartesian Cα PCA scores and frame-level crevice measurements."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .producers import ctail_pca_cluster as pca_cluster
from .producers.ctail_rmsd_cluster import MAIN
from .raw_inputs import expected_rows, preflight, system_input

APPROVED_PCS = (2, 3, 4, 5, 6, *range(8, 31, 2))
SEGS = {
    "basal": (("tail", 357, 418), ("proximal", 360, 381), ("middle", 382, 395),
              ("distal_I", 396, 405), ("distal_II", 406, 418)),
    "active": (("tail", 357, 418), ("proximal_I", 363, 372), ("proximal_II", 373, 387),
               ("middle", 388, 399), ("distal_I", 400, 408), ("distal_II", 409, 418)),
}
PAIRS = (("back", 374, 307), ("front", 375, 255), ("crevice", 392, 244))
LOOPS = (("finger", 63, 75), ("middle_loop", 130, 138), ("c_loop", 242, 246))
CONTACT_CUTOFF = 4.5


def cartesian_projection(ca, reference, n_components):
    """Fit main-body-aligned tail Cα coordinates and retain the requested PCs."""
    fit = pca_cluster.fit_indices()
    n_body = MAIN[1] - MAIN[0] + 1
    aligned = np.concatenate([pca_cluster.superpose(ca[start:start + 4096], reference, fit)
                              for start in range(0, len(ca), 4096)])
    tail = aligned[:, n_body:].reshape(len(ca), -1)
    mean, eigenvalues, vectors = pca_cluster.pca(tail)
    scores = (tail - mean) @ vectors[:, :n_components]
    fractions = eigenvalues / eigenvalues.sum()
    if not np.isfinite(scores).all() or not np.isfinite(fractions).all():
        raise ValueError("Malformed Cartesian PCA output")
    return scores, fractions


def _heavy_atoms(selection):
    heavy = 'not (name "H.*" "1H.*" "2H.*" "3H.*")'
    return tuple(f"{prefix} and ({selection} and ({heavy}))" for prefix in ("segname B", "chain B"))


def frame_contacts(system, tdir, topology, rows, ca, middle):
    """Return Cα distances and two-loop heavy-atom contacts per middle residue."""
    from .native_io import minimum_distances

    residues = np.arange(middle[1], middle[2] + 1)
    groups = {f"middle_{x}": _heavy_atoms(f"resid {x}") for x in residues}
    groups.update({name: _heavy_atoms(f"resid {a} to {b}") for name, a, b in LOOPS})
    loop_pairs = [(f"middle_{x}", name) for x in residues for name, _, _ in LOOPS]
    distances = minimum_distances(system, tdir, topology, rows, groups, loop_pairs)
    inside = (distances.reshape(len(rows), len(residues), len(LOOPS)) < CONTACT_CUTOFF).sum(axis=2) >= 2
    ca_distances = {name: np.linalg.norm(ca[:, a - 7] - ca[:, b - 7], axis=1) for name, a, b in PAIRS}
    return residues, inside, ca_distances


def write_contacts(spec, output, ca, rows):
    """Save frame-aligned active-state contact features for the matched PCA fits."""
    if spec.state != "active":
        raise ValueError("Crevice measurements require the active-state trajectory")
    if (not np.array_equal(rows, expected_rows(spec)) or ca.shape != (len(rows), 412, 3)
            or ca.dtype != np.float32):
        raise ValueError("Full ordered Cα coordinates are required for crevice measurements")
    middle = next(segment for segment in SEGS[spec.state] if segment[0] == "middle")
    residues, inside, distances = frame_contacts(spec.target, spec.traj_dir, spec.topology, rows, ca, middle)
    with Path(output).open("xb") as handle:
        np.savez_compressed(handle, rows=rows, middle=residues, inside=inside,
                            **{key: value.astype(np.float32) for key, value in distances.items()})


def prepare_cartesian(spec, work):
    from .native_io import load_ca, load_reference

    issues = preflight(spec, modules=("numpy", "vmd"), check_artifacts=False)
    if issues:
        raise ValueError("\n".join(issues))
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    rows = expected_rows(spec)
    coordinates, loaded = load_ca(spec.target, spec.traj_dir, spec.topology, spec.burnin,
                                  replicas=spec.replicas, rows=rows)
    if not np.array_equal(loaded, rows):
        raise ValueError("Loaded Cα coordinates differ from the requested cohort")
    reference = load_reference(spec.topology)
    scores, fractions = cartesian_projection(coordinates, reference, max(APPROVED_PCS))
    for suffix, values in (("ca", coordinates), ("rows", rows), ("pc", scores), ("var", fractions)):
        np.save(work / f"{spec.target}_{suffix}.npy", values, allow_pickle=False)
    if spec.state == "active":
        write_contacts(spec, work / "frames.npz", coordinates, rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", choices=("basal", "active"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args(argv)
    try:
        spec = system_input(args.state)
        prepare_cartesian(spec, args.work)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
