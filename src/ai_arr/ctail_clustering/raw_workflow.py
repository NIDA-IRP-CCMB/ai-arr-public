"""Run the numerical RMSD and Cartesian PCA clustering comparison."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from .producers.ctail_kscan_pair_rmsd import median_bin
from .raw_inputs import expected_rows, preflight, prepare_tae, require_local, system_input
from .vmd_coordinates import prepare_coordinates

PRODUCERS = "ai_arr.ctail_clustering.producers"
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def derive_elbows(scan, tae_k):
    """Use the largest normalized distance below the chord on the common grid."""
    data = pd.read_csv(scan, sep="\t")
    counts = {}
    for method in ("rmsd", "pca"):
        series = data[
            (data.method == method) & (data.segment == "ctail") &
            (data.metric == "mt") & (data.k <= 2000) & (data.k != tae_k)
        ].sort_values("k")
        k, means = (series[column].to_numpy(float) for column in ("k", "mean"))
        if (len(k) < 3 or not np.isfinite(k).all() or not np.isfinite(means).all()
                or (np.diff(k) <= 0).any() or means[0] <= means[-1]):
            raise ValueError(f"{scan}: invalid or incomplete elbow scan for {method}")
        position = (k - k[0]) / (k[-1] - k[0])
        improvement = (means[0] - means) / (means[0] - means[-1])
        counts[method] = int(k[np.argmax(improvement - position)])
    return counts


def _verify_cohort(product, expected, *, partition=False):
    with np.load(require_local(product), allow_pickle=False) as data:
        if not np.array_equal(data["rows"], expected):
            raise ValueError(f"{product}: incomplete or reordered replica/frame cohort")
        if partition:
            label = data["label"]
            if (label.shape != (len(expected),) or not np.issubdtype(label.dtype, np.integer)
                    or (label < 1).any() or len(np.unique(label)) != int(data["k"])):
                raise ValueError(f"{product}: incomplete or invalid partition")


def _verify_window_results(scan, windows, reference, scores, counts, tae_k):
    """Check the same full-cohort partitions across the numerical analyses."""
    summary = pd.read_csv(scan / "kscan_pair.tsv", sep="\t")
    for check in (windows / "check.txt", scores / "check_kfull.txt"):
        record = require_local(check).read_text()
        if not all(f"same partition as fig{number}: True" in record for number in (2, 3)):
            raise ValueError(f"{check}: a full-window partition disagrees with the corresponding baseline")
    scores = pd.read_csv(scores / "window_scores_kfull.tsv", sep="\t")
    with (np.load(scan / "kscan_pair.npz", allow_pickle=False) as scanned,
          np.load(windows / "window_pairs.npz", allow_pickle=False) as sampled,
          np.load(reference / "pair_rmsd.npz", allow_pickle=False) as compared):
        segment = list(scanned["segments"]).index("ctail")
        metric = list(scanned["metrics"]).index("mt")
        width = float(scanned["bin"])
        if (width != float(sampled["bin"]) or width != float(compared["bin"])
                or not np.array_equal(scanned["rows"], compared["rows"])
                or not np.array_equal(scanned["segments"], compared["segments"])
                or not np.array_equal(scanned["metrics"], compared["metrics"])
                or int(scanned["tae_k"]) != tae_k or int(compared["tae_label"].max()) != tae_k
                or not np.array_equal(scanned[f"pca_{tae_k}"][segment], compared["pcakm_pooled"][segment])):
            raise ValueError(f"{scan}: reference counts or matched PCA pair distributions disagree")
        lengths = sampled["window_ns"]
        if not np.array_equal(lengths, scores.window_ns) or not len(lengths):
            raise ValueError(f"{windows}: score and pair window lengths disagree")
        for method, k in counts.items():
            selected = scanned[f"{method}_{k}"][segment, metric]
            full_window = sampled[f"within_{method}_full"][-1]
            exact = summary.loc[(summary.method == method) & (summary.k == k)
                                & (summary.segment == "ctail") & (summary.metric == "mt"), "mean"]
            count = selected.sum()
            if (not (sampled[f"k_{method}_full"] == k).all()
                    or not (scores[f"k_{method}"] == k).all() or count <= 0
                    or count != full_window.sum() or np.abs(selected - full_window).sum() > 1e-4 * count
                    or median_bin(full_window, width) != median_bin(selected, width)
                    or len(exact) != 1):
                raise ValueError(f"{windows}: {method} full-window distribution differs from scan at K={k}")
            binned_mean = full_window @ (width * (np.arange(len(full_window)) + 0.5)) / count
            if abs(binned_mean - exact.iloc[0]) > width / 2:
                raise ValueError(f"{windows}: {method} full-window mean differs from scan at K={k}")


def run_baselines(spec, output, scratch, workers):
    """Generate partitions, within-cluster pair distributions and window scores."""
    issues = preflight(spec, modules=("numpy", "scipy", "pandas", "vmd"))
    if issues:
        raise ValueError("\n".join(issues))
    if workers < 1:
        raise ValueError("workers must be positive")
    output = Path(output).absolute()
    scratch = Path(scratch).absolute()
    output.mkdir(parents=True, exist_ok=False)
    scratch.mkdir(parents=True, exist_ok=False)

    state, trajectories, topology = spec.target, spec.traj_dir, spec.topology
    burn, count = spec.burnin, spec.tae_clusters
    rows = expected_rows(spec)
    coordinates = scratch / "coordinates.npz"
    prepare_coordinates(spec, coordinates)

    environment = {**os.environ, **dict.fromkeys(THREADS, "1"), "VMDFORCECPUCOUNT": "1",
                   "CTAIL_TOPOLOGY": str(topology), "CTAIL_COORDINATES": str(coordinates)}

    def run(producer, *arguments, distance="mt"):
        command = [sys.executable, "-m", f"{PRODUCERS}.{producer}", *map(str, arguments)]
        subprocess.run(command, env={**environment, "CTAIL_DIST": distance}, check=True)

    def fit(rmsd_k, pca_k, label_inputs, prefix, distance):
        rmsd, pca = output / f"{prefix}_rmsd", output / f"{prefix}_pca"
        run("ctail_rmsd_cluster", state, trajectories, topology, rmsd_k, burn,
            rmsd, scratch, workers, distance=distance)
        run("ctail_pca_cluster", state, trajectories, topology, pca_k, burn, pca, workers)
        for method, product in (
            ("rmsd", rmsd / state / "clusters.npz"),
            ("pcakm", pca / "kmeans" / state / "clusters.npz"),
        ):
            _verify_cohort(product, rows, partition=True)
            (label_inputs / f"{method}_{state}.npz").symlink_to(product)

    reference = scratch / "reference_inputs"
    reference.mkdir()
    prepare_tae(spec, reference / f"tae_{state}.npz")
    fit(count, count, reference, "reference", "d")
    run("ctail_cluster_pair_rmsd", state, trajectories, burn, reference,
        output / "reference_pairs", workers, "rmsd,pcakm,tae")
    _verify_cohort(output / "reference_pairs" / state / "pair_rmsd.npz", rows)

    scan = output / "cluster_count_scan"
    run("ctail_kscan_pair_rmsd", state, trajectories, topology, burn, count, scan, scratch, workers)
    _verify_cohort(scan / state / "kscan_pair.npz", rows)
    counts = derive_elbows(scan / state / "kscan_pair.tsv", count)
    windows = scratch / "window_inputs"
    windows.mkdir()
    fit(counts["rmsd"], counts["pca"], windows, "window", "mt")
    scores = output / "window_scores"
    for group in range(2):
        run("ctail_window_scores", "run", state, trajectories, topology, windows,
            scores, scratch, group, 2, workers, "full")
    run("ctail_window_scores", "merge", scores, state, 2, "full")
    run("ctail_window_pair_rmsd", state, trajectories, topology, windows,
        output / "window_pairs", scratch, workers)
    _verify_window_results(scan / state, output / "window_pairs" / state,
                           output / "reference_pairs" / state, scores / state, counts, count)
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", choices=("basal", "active"))
    parser.add_argument("--tae-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--check", action="store_true", help="Validate inputs without reading coordinates")
    args = parser.parse_args(argv)
    try:
        spec = system_input(args.state, args.tae_run)
        if args.check:
            issues = preflight(spec, modules=("numpy", "scipy", "pandas", "vmd"))
            if issues:
                parser.error("\n".join(issues))
            print(f"{args.state}: {len(expected_rows(spec)):,} ordered frames")
        else:
            print(run_baselines(spec, args.output, args.scratch, args.workers))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
