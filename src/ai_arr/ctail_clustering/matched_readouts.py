"""Structural readouts of the fixed-TAE-parameter PCA comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ai_arr.clustering.statistics import ANALYZED_CLUSTER_ROUNDING, analyzed_cluster_count
from ai_arr.conf_analysis.crevice_engagement import (
    FOOTPRINT_SHARE,
    MIDDLE_PLACED_BODY_A,
    MIDDLE_PLACED_TAIL_A,
)
from ai_arr.ctail_clustering.pca_inputs import APPROVED_PCS, SEGS
from ai_arr.ctail_clustering.producers import ctail_cluster_pair_rmsd as pair_rmsd
from ai_arr.ctail_clustering.raw_inputs import expected_rows, require_local, system_input


def analyzed_count(sizes):
    """Apply the same clustered-frame coverage and rounding used by TAE."""
    if sizes.ndim != 1 or not len(sizes) or (sizes <= 0).any() or (np.diff(sizes) > 0).any():
        raise ValueError("Cluster sizes must be positive and sorted in decreasing order")
    return analyzed_cluster_count(
        [{"ratio": size / sizes.sum()} for size in sizes],
        round_up_to=ANALYZED_CLUSTER_ROUNDING,
    )


def frame_readouts(path, rows, middle):
    """Reuse saved per-frame measurements after checking their exact frame keys."""
    with np.load(require_local(path), allow_pickle=False) as stored:
        archive = {name: stored[name] for name in ("rows", "back", "front", "crevice", "inside", "middle")}
    expected_middle = np.arange(middle[1], middle[2] + 1)
    if not np.array_equal(archive["rows"], rows) or not np.array_equal(archive["middle"], expected_middle):
        raise ValueError(f"{path}: frame keys or middle-segment residues differ")
    contacts = archive["inside"]
    if contacts.dtype != np.bool_ or contacts.shape != (len(rows), len(expected_middle)):
        raise ValueError(f"{path}: expected one Boolean contact flag per frame and middle residue")
    for name in ("back", "front", "crevice"):
        distance = archive[name]
        if distance.shape != (len(rows),) or not np.isfinite(distance).all() or (distance < 0).any():
            raise ValueError(f"{path}: invalid {name} distances")
    return archive


def cluster_contacts(archive, indices):
    """Measure crevice engagement and assign the side from median distances."""
    shares = archive["inside"][indices].mean(axis=0)
    maximum = float(shares.max())
    distances = {
        f"{stat}_{name}": float(operation(archive[name][indices]))
        for name in ("back", "front", "crevice")
        for stat, operation in (("mean", np.mean), ("median", np.median))
    }
    return {
        **distances,
        "side": "back" if distances["median_back"] < distances["median_front"] else "front",
        "crevice_engaged": maximum >= FOOTPRINT_SHARE,
        "canonical_per_residue_max_share": maximum,
        "engaging_residues": " ".join(map(str, archive["middle"][shares >= FOOTPRINT_SHARE])),
    }


def pair_means(ca, indices, segments):
    """Mean main-body-tail and tail-tail RMSD over every distinct frame pair."""
    if len(indices) < 2:
        raise ValueError("Pairwise cluster RMSD requires at least two frames")
    prepared = pair_rmsd.prep(ca[indices], segments)
    frames = np.arange(len(indices))
    totals = np.zeros((len(segments), 2))
    count = 0
    for start in range(0, len(indices), 256):
        first = frames[start:start + 256]
        values = pair_rmsd.pairs(prepared, first, frames)
        upper = first[:, None] < frames[None, :]
        totals += values[:, :2, upper].sum(axis=2)
        count += int(upper.sum())
    means = totals / count
    if means.shape != (len(segments), 2) or not np.isfinite(means).all():
        raise ValueError("The pair kernel returned invalid segment RMSDs")
    return {
        f"{metric}_{segment[0]}": float(means[i, j])
        for i, segment in enumerate(segments)
        for j, metric in enumerate(("mbt", "tt"))
    }


def summarize(state, pc, work, selected, *, structure=False, frames=None):
    """Return one row per ranked cluster, with RMSDs for the analyzed population."""
    spec = system_input(state)
    work = Path(work)
    with np.load(require_local(selected), allow_pickle=False) as saved:
        rows, label = saved["rows"], saved["label"]
    ca = np.load(require_local(work / f"{spec.target}_ca.npy"), mmap_mode="r", allow_pickle=False)
    coordinate_rows = np.load(require_local(work / f"{spec.target}_rows.npy"), allow_pickle=False)
    if not np.array_equal(rows, expected_rows(spec)) or not np.array_equal(rows, coordinate_rows):
        raise ValueError(f"{spec.target}: the partition, prepared coordinates and cohort differ")
    if ca.shape != (len(rows), 412, 3) or ca.dtype != np.float32:
        raise ValueError(f"{spec.target}: invalid prepared C-alpha coordinates")
    if label.shape != (len(rows),) or not np.issubdtype(label.dtype, np.integer) or (label < 0).any():
        raise ValueError(f"{spec.target}: invalid size-ranked labels")
    sizes = np.bincount(label)[1:]
    count = analyzed_count(sizes)
    segments = SEGS[spec.state]
    tail, middle = segments[0], next(item for item in segments if item[0] == "middle")
    active_structure = state == "active" and (pc == 20 or structure)
    archive = None
    if active_structure:
        retained_frames = work / "frames.npz" if frames is None else frames
        archive = frame_readouts(retained_frames, rows, middle)
    result = []
    for rank, size in enumerate(sizes, start=1):
        row = dict(cluster=rank, frames=int(size), fraction=float(size / sizes.sum()), analyzed=int(rank <= count))
        if rank <= count:
            indices = np.flatnonzero(label == rank)
            row.update(pair_means(ca, indices, (tail, middle) if active_structure else (tail,)))
            if archive is not None:
                row.update(cluster_contacts(archive, indices))
                row["middle_placed"] = (
                    row["tt_middle"] < MIDDLE_PLACED_TAIL_A and row["mbt_middle"] < MIDDLE_PLACED_BODY_A
                )
                row["crevice_bound"] = row["crevice_engaged"] and row["middle_placed"]
        result.append(row)
    return pd.DataFrame(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", choices=("basal", "active"))
    parser.add_argument("pc", type=int)
    parser.add_argument("work", type=Path)
    parser.add_argument("selected", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--structure", action="store_true", help="Include middle-segment contacts and RMSDs for this active partition")
    parser.add_argument("--frames", type=Path, help="Optional saved frame contact archive")
    args = parser.parse_args(argv)
    if not 2 <= args.pc <= 186:
        parser.error("pc must be between 2 and 186")
    if args.structure and args.state != "active":
        parser.error("Crevice measurements require an active partition")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    table = summarize(args.state, args.pc, args.work, args.selected, structure=args.structure, frames=args.frames)
    with args.output.open("x") as handle:
        table.to_csv(handle, sep="\t", index=False, float_format="%.17g")
    analyzed = table[table.analyzed == 1]
    print(
        f"{args.state}, {args.pc} PCs: {len(table)} clusters, {len(analyzed)} analyzed, "
        f"{analyzed.frames.sum() / table.frames.sum():.6%} of clustered frames"
    )


if __name__ == "__main__":
    main()
