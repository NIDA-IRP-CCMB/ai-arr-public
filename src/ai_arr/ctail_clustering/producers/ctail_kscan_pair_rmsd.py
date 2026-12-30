#!/usr/bin/env python3
"""Within-cluster pairwise C-tail RMSD of the fig1-4 clusterings over the number of clusters (fig7).

Frames: as fig1-4, every frame of replicas 37-46 after the burn-in. At each k of KGRID and TAE's k, RMSD k-medoids
on ctail_rmsd_cluster's distance (main-tail RMSD with CTAIL_DIST=mt; ctail_rmsd_cluster.kmedoids) and PCA k-means on the PC scores
(ctail_pca_cluster: main-body Cα 7-356 fit to the start structure, PCs to 95% of the variance, kmeans), both seeded as fig1-4.
Each partition gets fig5's measure (ctail_cluster_pair_rmsd._cluster): every pair of frames in the same cluster,
main-tail, tail-tail and d RMSD of the whole tail and its three segments, pooled in 0.05 Å bins. At TAE's k the
partitions are those of fig1-4, so their histograms must equal fig5's.

Run (compute node): python3 ctail_kscan_pair_rmsd.py <system> <traj_dir> <start.pdb> <burnin> <tae_k> <out_dir>
                    <scratch> [ncpu]
Writes <out_dir>/<system>/kscan_pair.npz (<method>_<k>: pooled counts, segment x metric x bin; <method>_<k>_npair),
kscan_pair.tsv (method, k, segment, metric, pairs, mean, median) and check.txt.
Companions: ctail_rmsd_cluster.py, ctail_pca_cluster.py, ctail_cluster_pair_rmsd.py,
run_ctail_kscan_pair_rmsd_biowulf.sh.
"""
import contextlib
import hashlib
import io
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

KGRID = (50, 75, 100, 125, 150, 175, 200, 250, 300, 350, 400, 500, 600, 700, 800, 1000, 1250, 1500, 1750, 2000, 2500, 3000)
_G = {}


def median_bin(h, width):
    """Median of a binned sample, at the center of the bin holding it."""
    c = np.cumsum(h)
    return (int(np.searchsorted(c, 0.5 * c[-1])) + 0.5) * width


def _fit(task):
    from . import ctail_rmsd_cluster as rc
    from . import ctail_pca_cluster as pc
    method, k = task
    with contextlib.redirect_stdout(io.StringIO()):
        lab = rc.kmedoids(_G["D"], k)[1] if method == "rmsd" else pc.kmeans(_G["Y"], k)[0]
    return method, k, lab.astype(np.int32)


def partitions(D, Y, kgrid, ncpu):
    """{(method, k): labels 0..k-1}; D and Y are shared with the forked workers."""
    _G["D"], _G["Y"] = D, Y
    tasks = sorted([(m, k) for m in ("rmsd", "pca") for k in kgrid], key=lambda t: (t[0] != "rmsd", -t[1]))
    with mp.get_context("fork").Pool(ncpu) as pool:
        out = {(m, k): lab for m, k, lab in pool.imap_unordered(_fit, tasks)}
    _G.clear()
    return out


def pair_hist(Pp, labs, ncpu, log):
    """{(method, k): (pooled counts, pair count, sums)} over every within-cluster pair (ctail_cluster_pair_rmsd)."""
    from . import ctail_cluster_pair_rmsd as cpr
    res = {}
    with mp.get_context("fork").Pool(ncpu, initializer=cpr._init, initargs=(Pp,)) as pool:
        for key in sorted(labs):
            lab = labs[key]
            members = [np.flatnonzero(lab == c) for c in range(int(lab.max()) + 1)]
            assert len(members) == key[1] and all(len(m) for m in members), f"{key}: an empty cluster"
            n = np.array([len(m) for m in members], np.int64)
            pooled = np.zeros((len(cpr.SEGMENTS), 3, cpr.NBIN), np.int64)
            S = np.zeros((len(cpr.SEGMENTS), 3, 2))
            order = np.argsort(-n)
            for c, (h, s, _) in zip(order, pool.imap(cpr._cluster, [members[c] for c in order])):
                assert (h.sum(2) == n[c] * (n[c] - 1) // 2).all(), f"{key} cluster {c}: pair counts"
                pooled += h; S += s
            res[key] = (pooled, int((n * (n - 1) // 2).sum()), S)
            log(f"{key[0]} k {key[1]}: {res[key][1]} pairs, whole-tail main-tail median "
                f"{median_bin(pooled[0, 0], cpr.BIN):.2f} Å")
    return res


def load_prepared_coordinates(path, system, burn, topology, start):
    """Read a complete, provenance-matched Cα cohort without a trajectory library."""
    required = ("system", "burnin", "replicas", "frame_counts", "ca", "rows", "reference",
                "topology_sha256", "reference_sha256")
    with np.load(path, allow_pickle=False) as source:
        missing = set(required) - set(source.files)
        if missing:
            raise ValueError(f"{path}: missing prepared-coordinate arrays {sorted(missing)}")
        data = {key: source[key] for key in required}
    if data["system"].shape != () or data["system"].dtype.kind != "U" or data["system"].item() != system:
        raise ValueError(f"{path}: prepared system differs from CLI system {system!r}")
    saved_burn = data["burnin"]
    if (saved_burn.shape != () or not np.issubdtype(saved_burn.dtype, np.integer)
            or int(saved_burn) != burn or burn < 0):
        raise ValueError(f"{path}: prepared burnin differs from CLI burnin {burn}")
    replicas, counts = data["replicas"], data["frame_counts"]
    if (replicas.shape != (10,) or not np.issubdtype(replicas.dtype, np.integer)
            or not np.array_equal(replicas, np.arange(37, 47))):
        raise ValueError(f"{path}: replicas must be integers 37 through 46 in order")
    if counts.shape != (10,) or not np.issubdtype(counts.dtype, np.integer) or (counts <= burn).any():
        raise ValueError(f"{path}: frame_counts must contain ten integer totals greater than burnin")
    ca, rows, reference = data["ca"], data["rows"], data["reference"]
    expected_count = sum(int(count) - burn for count in counts)
    if ca.dtype != np.dtype("float32") or ca.shape != (expected_count, 412, 3) or not np.isfinite(ca).all():
        raise ValueError(f"{path}: ca must be finite float32 with shape ({expected_count}, 412, 3)")
    if rows.shape != (expected_count, 2) or not np.issubdtype(rows.dtype, np.integer):
        raise ValueError(f"{path}: rows must be integer (replica, frame) pairs for every prepared frame")
    offset = 0
    for replica, count in zip(replicas, counts):
        size = int(count) - burn
        cohort = rows[offset:offset + size]
        if not ((cohort[:, 0] == replica).all()
                and np.array_equal(cohort[:, 1], np.arange(burn, int(count)))):
            raise ValueError(f"{path}: rows must be complete replica-major frames from burnin to frame_counts - 1")
        offset += size
    if reference.dtype != np.dtype("float64") or reference.shape != (412, 3) or not np.isfinite(reference).all():
        raise ValueError(f"{path}: reference must be finite float64 with shape (412, 3)")
    for key, file in (("topology_sha256", topology), ("reference_sha256", start)):
        digest = data[key]
        if digest.shape != () or digest.dtype.kind != "U":
            raise ValueError(f"{path}: {key} must be a scalar SHA-256 string")
        if digest.item() != hashlib.sha256(Path(file).read_bytes()).hexdigest():
            raise ValueError(f"{path}: {key} differs from the CLI file {file}")
    return ca, rows, reference



def main(argv=None, *, k_grid=None):
    from ..native_io import load_ca, load_reference
    from ..raw_inputs import topology_path
    from . import ctail_rmsd_cluster as rc
    from . import ctail_pca_cluster as pc
    from . import ctail_cluster_pair_rmsd as cpr
    args = sys.argv[1:] if argv is None else argv
    system, tdir, start, burn, tae_k, out, work = args[:7]
    burn, tae_k = int(burn), int(tae_k)
    ncpu = int(args[7]) if len(args) > 7 else 1
    kgrid = sorted(set((*(KGRID if k_grid is None else k_grid), tae_k)))
    t0 = time.time()
    lines = []

    def log(s):
        lines.append(s)
        print(s, f"{time.time() - t0:.0f} s", flush=True)

    top = topology_path(system, tdir)
    prepared = os.environ.get("CTAIL_COORDINATES")
    if prepared is not None:
        if not prepared.strip():
            raise ValueError("CTAIL_COORDINATES must name a prepared-coordinate NPZ")
        ca, rows, ref = load_prepared_coordinates(prepared, system, burn, top, start)
        log(f"validated prepared coordinates {prepared}")
    else:
        ca, rows = load_ca(system, tdir, top, burn, replicas=rc.REPS)
        ref = load_reference(start)
    n = len(ca)
    kgrid = [k for k in kgrid if k <= n // 4]

    # distance matrix as ctail_rmsd_cluster.py (CTAIL_DIST), checked against explicit superpositions
    P = rc.prep(ca)
    rng = np.random.default_rng(rc.SEED)
    pr = rng.integers(n, size=(20, 2))
    dpath = os.path.join(work, f"{system}_kscan_pair_D.f32")
    D = np.memmap(dpath, dtype=np.float32, mode="w+", shape=(n, n)); del D
    jobs = [(i, min(i + rc.BLOCK, n), j, min(j + rc.BLOCK, n)) for i in range(0, n, rc.BLOCK)
            for j in range(i, n, rc.BLOCK)]
    with mp.get_context("fork").Pool(ncpu, initializer=rc._init, initargs=(dpath, (n, n), P)) as pool:
        for _ in pool.imap_unordered(rc._block, jobs, chunksize=4):
            pass
    D = np.array(np.memmap(dpath, dtype=np.float32, mode="r", shape=(n, n)))
    os.remove(dpath)
    e_d = np.abs(D[pr[:, 0], pr[:, 1]] - rc.dist(*rc.kabsch_check(ca, pr).T)).max()
    assert e_d < 1e-3, e_d
    del P

    # PC scores as ctail_pca_cluster.py
    idx = pc.fit_indices()
    al = np.concatenate([pc.superpose(ca[s:s + 4096], ref, idx) for s in range(0, n, 4096)])
    nm = rc.MAIN[1] - rc.MAIN[0] + 1
    X = al[:, nm:].reshape(n, -1)
    mu, w, V = pc.pca(X)
    p = int(np.searchsorted(np.cumsum(w) / w.sum(), pc.VAR) + 1)
    Y = (X - mu) @ V[:, :p]
    del al, X
    log(f"frames {n}; distance {rc.DIST}; matrix max |d - explicit SVD| over 20 pairs {e_d:.1e} Å; {p} PCs; k grid {kgrid}")

    labs = partitions(D, Y, kgrid, ncpu)
    del D
    log(f"{len(labs)} partitions")
    res = pair_hist(cpr.prep(ca), labs, ncpu, log)

    od = os.path.join(out, system); os.makedirs(od, exist_ok=True)
    z = {"rows": rows, "kgrid": np.array(kgrid), "tae_k": tae_k, "bin": cpr.BIN, "nbin": cpr.NBIN,
         "segments": np.array([s for s, _, _ in cpr.SEGMENTS]), "metrics": np.array(cpr.METRICS)}
    with open(os.path.join(od, "kscan_pair.tsv"), "w") as fh:
        fh.write("method\tk\tsegment\tmetric\tpairs\tmean\tmedian\n")
        for (m, k), (h, npair, S) in sorted(res.items()):
            z[f"{m}_{k}"], z[f"{m}_{k}_npair"], z[f"{m}_{k}_label"] = h, npair, labs[m, k]
            for a, (s, _, _) in enumerate(cpr.SEGMENTS):
                for b, met in enumerate(cpr.METRICS):
                    fh.write(f"{m}\t{k}\t{s}\t{met}\t{npair}\t{S[a, b, 0] / npair:.17g}\t"
                             f"{median_bin(h[a, b], cpr.BIN):.17g}\n")
    np.savez_compressed(os.path.join(od, "kscan_pair.npz"), **z)
    with open(os.path.join(od, "check.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"CTAILKPAIR_DONE {system} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
