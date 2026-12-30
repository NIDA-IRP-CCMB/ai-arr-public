"""Within-cluster pairwise C-tail RMSD over nested trajectory windows.

Each window retains the last W ns of every replica's analyzed span. K-medoids
uses main-body-aligned tail RMSD, and K-means refits PCA on each window and keeps
the leading PCs explaining 95% of the variance. Both use their full-span elbow
count in every window and seed 42. Within-cluster pair RMSDs use main-body
alignment and are pooled in 0.05 Å bins.

Run through python -m ai_arr.ctail_clustering.raw_workflow.
"""
import multiprocessing as mp
import os
import sys
import time

import numpy as np

BIN, NBIN = 0.05, 2000          # 0-100 Å, as ctail_cluster_pair_rmsd
CHUNK = 512                     # rows per block of a cluster's pairs
_G = {}


def median_bin(h):
    """Median of a binned sample, at the center of its bin (ctail_kscan_pair_rmsd.median_bin)."""
    c = np.cumsum(h)
    return (int(np.searchsorted(c, 0.5 * c[-1])) + 0.5) * BIN


def _within(m):
    """Main-tail histogram of every pair i < j of the frames m."""
    from . import ctail_rmsd_cluster as rc
    M, Tm, Tt = _G["P"]
    h = np.zeros(NBIN, np.int64)
    for s in range(0, len(m), CHUNK):
        a = m[s:s + CHUNK]
        mt = rc.pair_rmsd(M[a], Tm[a], Tt[a], M[m], Tm[m], Tt[m])[0]
        iu = np.arange(s, s + len(a))[:, None] < np.arange(len(m))[None, :]
        h += np.bincount(np.minimum((mt[iu] / BIN).astype(np.int64), NBIN - 1), minlength=NBIN)
    return h


def within(sub, lab, pool):
    """Pooled within-cluster histogram of the labeling lab (0..k-1) of the frames sub; asserts every pair counted."""
    members = [sub[lab == c] for c in np.unique(lab)]
    members.sort(key=len, reverse=True)
    h = np.zeros(NBIN, np.int64)
    for x in pool.imap_unordered(_within, members):
        h += x
    n = np.array([len(m) for m in members], np.int64)
    assert h.sum() == (n * (n - 1) // 2).sum(), "within-cluster pair count"
    return h


def main():
    from ..native_io import load_ca, load_reference
    from ..raw_inputs import topology_path
    from . import ctail_rmsd_cluster as rc
    from . import ctail_pca_cluster as pc
    from . import ctail_window_scores as cws
    system, tdir, start, ind, out, scratch = sys.argv[1:7]
    ncpu = int(sys.argv[7]) if len(sys.argv) > 7 else 1
    t0 = time.time()
    lines = []

    def log(s):
        lines.append(s)
        print(s, f"{time.time() - t0:.0f} s", flush=True)

    rm = np.load(os.path.join(ind, f"rmsd_{system}.npz"))
    km = np.load(os.path.join(ind, f"pcakm_{system}.npz"))
    rows_full = rm["rows"]
    assert np.array_equal(rows_full, km["rows"])
    kfull = {"rmsd": int(rm["k"]), "pca": int(km["k"])}
    per = {r: np.sort(rows_full[rows_full[:, 0] == r, 1]) for r in rc.REPS}
    nf = len(per[rc.REPS[0]])
    for r in rc.REPS:
        assert len(per[r]) == nf and np.array_equal(per[r], np.arange(per[r][0], per[r][0] + nf)), r
    wins = sorted(cws.windows(nf), key=lambda x: x[1])            # ascending
    edges = np.array([nw for _, nw in wins])

    top = topology_path(system, tdir)
    ca, rows = load_ca(system, tdir, top, int(rows_full[:, 1].min()),
                       replicas=rc.REPS, rows=rows_full)
    assert np.array_equal(rows, rows_full), "frames differ from fig2-3"
    n = len(ca)
    t = np.tile(np.arange(nf - 1, -1, -1), len(rc.REPS))          # frames from the replica's last clustered frame

    P = rc.prep(ca)
    path = os.path.join(scratch, f"{system}_wpair_D.f32")
    D = np.memmap(path, dtype=np.float32, mode="w+", shape=(n, n)); del D
    _G["P"] = P
    nw = len(wins)
    jobs = [(i, min(i + rc.BLOCK, n), j, min(j + rc.BLOCK, n)) for i in range(0, n, rc.BLOCK)
            for j in range(i, n, rc.BLOCK)]
    with mp.get_context("fork").Pool(ncpu, initializer=rc._init, initargs=(path, (n, n), P)) as pool:
        for c, _ in enumerate(pool.imap_unordered(rc._block, jobs, chunksize=4)):
            if c % 500 == 0:
                print(f"blocks {c}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)
    D = np.array(np.memmap(path, dtype=np.float32, mode="r", shape=(n, n)))
    os.remove(path)
    rng = np.random.default_rng(rc.SEED)
    pr = rng.integers(n, size=(50, 2))
    ref = rc.kabsch_check(ca, pr)
    err = np.abs(rc.dist(*ref.T) - D[pr[:, 0], pr[:, 1]]).max()
    assert err < 1e-3, err
    log(f"{system}: {n} frames ({nf} per replica), {nw} windows; distance {rc.DIST}; max |d - explicit SVD| over 50 pairs {err:.1e} Å")

    # tail coordinates after the main-body fit, for the window's PCA (as ctail_window_scores.py)
    start_ca = load_reference(start)
    idx = pc.fit_indices()
    nm = rc.MAIN[1] - rc.MAIN[0] + 1
    T = np.concatenate([pc.superpose(ca[s:s + 4096], start_ca, idx) for s in range(0, n, 4096)])[:, nm:].reshape(n, -1)

    z = {"window_ns": np.array([W for W, _ in wins]), "frames": edges * len(rc.REPS),
         "bin": BIN, "nbin": NBIN, "rows": rows}
    for method, k in kfull.items():
        z[f"k_{method}_full"] = np.full(nw, k, dtype=int)
        z[f"within_{method}_full"] = np.zeros((nw, NBIN), np.int64)
    with mp.get_context("fork").Pool(ncpu) as pool:
        for i, (W, f) in enumerate(wins):
            t1 = time.time()
            sub = np.flatnonzero(t < f)
            Dw = D if len(sub) == n else D[np.ix_(sub, sub)]
            mu, wv, V = pc.pca(T[sub])
            p = int(np.searchsorted(np.cumsum(wv) / wv.sum(), pc.VAR) + 1)
            Y = (T[sub] - mu) @ V[:, :p]
            labs = {"rmsd": rc.kmedoids(Dw, kfull["rmsd"])[1], "pca": pc.kmeans(Y, kfull["pca"])[0]}
            del Dw
            for method, lab in labs.items():
                z[f"within_{method}_full"][i] = within(sub, np.asarray(lab), pool)
            if len(sub) == n:
                lines.append(f"full window: RMSD k {kfull['rmsd']}, same partition as fig2: "
                             f"{cws.same_partition(np.asarray(labs['rmsd']), rm['label'])}; PCA k {kfull['pca']}, "
                             f"{p} PCs (saved {int(km['n_pc'])}), same partition as fig3: "
                             f"{cws.same_partition(np.asarray(labs['pca']), km['label'])}")
            print(f"{W} ns: {len(sub)} frames, {p} PCs, medians (Å) "
                  + ", ".join(f"{m} k {kfull[m]} {median_bin(z[f'within_{m}_full'][i]):.2f}" for m in labs)
                  + f"; {time.time() - t1:.0f} s", flush=True)
    del D

    od = os.path.join(out, system)
    os.makedirs(od, exist_ok=True)
    np.savez_compressed(os.path.join(od, "window_pairs.npz"), **z)
    with open(os.path.join(od, "window_pairs.tsv"), "w") as fh:
        cols = ["window_ns", "frames"] + [f"{x}_{m}_full" for m in kfull for x in ("k", "within")]
        fh.write("\t".join(cols) + "\n")
        for i, (W, f) in enumerate(wins):
            v = [f"{W:.17g}", str(f * len(rc.REPS))]
            for m in kfull:
                v += [str(z[f"k_{m}_full"][i]), f"{median_bin(z[f'within_{m}_full'][i]):.17g}"]
            fh.write("\t".join(v) + "\n")
    with open(os.path.join(od, "check.txt"), "w") as fh:
        fh.write("\n".join(lines) + f"\ntotal {time.time() - t0:.0f} s\n")
    print(f"CTAILWPAIR_DONE {system} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
