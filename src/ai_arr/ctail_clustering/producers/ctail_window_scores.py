"""Cluster quality against the simulated length for the βarr1 C-tail clusterings of fig2-3 (figS3).

Windows: the last W ns of every replica's clustered span (replicas 37-46 after the burn-in, the fig2-3 frames;
0.5 ns per frame), W = 100, 200, ... and the full span (1,810.5 ns basal, 3,293 ns V2Rpp-bound). Each window is
clustered anew, as fig2-3 cluster the full span:
  RMSD: k-medoids (ctail_rmsd_cluster.kmedoids, seed 42) on ctail_rmsd_cluster's distance (main-tail RMSD with
        CTAIL_DIST=mt, fig1 from 2026-11-28);
  PCA:  the tail Cα after the main-body fit (ctail_pca_cluster), the PCA refitted on the window's frames, the PCs to
        95% of the variance, k-means (ctail_pca_cluster.kmeans, seed 42) on the PC scores.
k scales with the frames (the user's call, 2026-11-25): k = round(k_full x frames / full-span frames), k_full the
fig1 elbow counts on the scan grid both states share (RMSD 500 / 600, PCA 500 / 400; basal / V2Rpp-bound), so every window
keeps fig2-3's frames per cluster. With kfix, every window is clustered at k = kfix instead (10, the user's call,
2026-11-26), or with kfix "full" at the fig1-3 k of the full span (the user's call, 2026-11-26), written to
window_scores_k<kfix>.tsv; a full window run at another k is also clustered at the saved k for the check. Scores, each on its method's own distance: the silhouette of every frame (median
and mean) and DBCV (Moulavi et al. 2014, as hdbscan.validity.validity_index with metric "precomputed"), d = the
PCs the window's PCA keeps, for both methods (the user's call, 2026-11-25). A one-frame cluster has no density: it
counts as noise in DBCV (in the frame total, nowhere else), and its number is recorded.

Run (compute node):
  python3 ctail_window_scores.py run <system> <traj_dir> <start.pdb> <in_dir> <out_dir> <scratch> <group> <ngroup> [ncpu] [kfix]
  python3 ctail_window_scores.py merge <out_dir> <system> <ngroup> [kfix]
  python3 ctail_window_scores.py check          (DBCV here against dbcv.dense, needs scipy and dbcv.py)
in_dir holds rmsd_<system>.npz and pcakm_<system>.npz (the fig2-3 clusters.npz): their frames are the full span,
their k the full-span counts and their labels the check of the full window. The windows are split over ngroup
array tasks by their n² cost; each task builds the RMSD matrix of its largest window once. Writes
<out_dir>/<system>/window_scores_g<group>.tsv and check_g<group>.txt, merged into window_scores.tsv and check.txt.
Companions: ctail_rmsd_cluster.py, ctail_pca_cluster.py, run_ctail_window_scores_biowulf.sh.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

DT = 0.5                  # ns per frame (the 400-frame burn-in is 0.2 µs)
STEP = 100                # ns between windows
CHUNK = 5e7               # distances per block in the DBCV separation step (memory, not the result)
COLS = ("window_ns", "frames", "n_pc", "pc_variance", "k_rmsd", "dbcv_rmsd", "sil_median_rmsd", "sil_mean_rmsd",
        "single_rmsd", "k_pca", "dbcv_pca", "sil_median_pca", "sil_mean_pca", "single_pca", "seconds")


# --- DBCV on a precomputed distance: hdbscan 0.8 validity_index, as src/arr2_arr3/dbcv.py does for euclidean ---

def core(Dc, d):
    """all_points_core_distance: (sum over the cluster's other frames of dist^-d / (n - 1))^(-1/d), zeros left out."""
    with np.errstate(divide="ignore"):
        inv = np.where(Dc != 0, Dc ** -float(d), 0.0)
    r = inv.sum(1) / (len(Dc) - 1)
    return np.zeros(len(Dc)) if r.sum() == 0 else r ** (-1.0 / d)


def mst(MR):
    """mst_linkage_core (Prim from node 0, lowest index on a tie) with internal_minimum_spanning_tree's parent rule:
    (parent, child, weight) rows."""
    n = len(MR)
    best = np.full(n, np.inf)
    done = np.zeros(n, bool)
    cur, edges = 0, []
    for _ in range(n - 1):
        done[cur] = True
        best = np.minimum(best, MR[cur])
        nxt = int(np.argmin(np.where(done, np.inf, best)))
        w = best[nxt]
        cand = np.flatnonzero(done & np.isclose(MR[nxt], w))
        edges.append((cand[0], nxt, w))
        cur = nxt
    return np.array(edges, float).reshape(-1, 3)


def internal(E, n):
    """Vertices of degree > 1 and the edges joining two of them (all edges when there are none)."""
    deg = np.bincount(E[:, :2].ravel().astype(np.intp), minlength=n)
    v = np.flatnonzero(deg > 1)
    if not len(v):
        v = np.array([0])
    sel = np.isin(E[:, 0], v) & np.isin(E[:, 1], v)
    return v, (E[sel] if sel.any() else E)


def dbcv(D, lab, d):
    """validity_index(D, lab, metric="precomputed", d=d); lab -1 is noise; a one-frame cluster counts as noise.
    Returns (DBCV, number of one-frame clusters)."""
    n = len(lab)
    ids = [c for c in np.unique(lab[lab >= 0])]
    size, sparse, G, C, L = {}, {}, [], [], []
    single = 0
    for c in ids:
        m = np.flatnonzero(lab == c)
        if len(m) < 2:
            single += 1
            continue
        Dc = np.asarray(D[np.ix_(m, m)], dtype=np.float64)
        cd = core(Dc, d)
        np.maximum(Dc, cd[:, None], out=Dc)      # mutual reachability in place: a k = 10 cluster holds ~10^4 frames
        np.maximum(Dc, cd[None, :], out=Dc)
        v, e = internal(mst(Dc), len(m))
        del Dc
        size[c], sparse[c] = len(m), e[:, 2].max()
        G.append(m[v]); C.append(cd[v]); L.append(np.full(len(v), c))
    G, C, L = np.concatenate(G), np.concatenate(C), np.concatenate(L)
    pos = {c: i for i, c in enumerate(size)}
    li = np.array([pos[c] for c in L])
    sep = np.full(len(size), np.inf)
    step = max(1, int(CHUNK // len(G)))
    for a in range(0, len(G), step):            # min mutual reachability to any other cluster, internal nodes only
        b = min(a + step, len(G))
        mr = np.maximum(np.asarray(D[np.ix_(G[a:b], G)], dtype=np.float64), np.maximum(C[a:b, None], C[None, :]))
        mr[li[a:b, None] == li[None, :]] = np.inf
        np.minimum.at(sep, li[a:b], mr.min(1))
    return sum(size[c] / n * (sep[pos[c]] - sparse[c]) / max(sep[pos[c]], sparse[c]) for c in size), single


def check():
    """This DBCV on cdist matrices against dbcv.dense (hdbscan's code transcribed) on toy data, with and without
    noise and with shuffled labels."""
    from scipy.spatial.distance import cdist
    from . import dbcv as ref
    rng = np.random.default_rng(0)
    for dim in (2, 3, 8, 16):
        X = np.vstack([rng.normal(m, 0.4, (150, dim)) for m in (0.0, 2.0, 4.0, 7.0)])
        lab = np.repeat([0, 1, 2, 3], 150)
        noisy = lab.copy()
        noisy[rng.choice(len(X), 30, replace=False)] = -1
        for name, l in (("true", lab), ("noise", noisy), ("shuffled", rng.permutation(lab))):
            a, b = dbcv(cdist(X, X), l, dim)[0], ref.dense(X, l)
            print(f"WINDOW_DBCV_CHECK d={dim} {name}: precomputed {a:.9f} dense {b:.9f}")
            assert abs(a - b) < 1e-9, "precomputed and dense DBCV differ"
    print("WINDOW_DBCV_CHECK_OK")


# --- windows ---

def windows(nf):
    """(W ns, frames per replica), largest first: the full span, then every STEP ns below it."""
    out = [(nf * DT, nf)]
    w = int(nf * DT // STEP) * STEP
    if w == nf * DT:
        w -= STEP
    out += [(float(x), int(round(x / DT))) for x in range(w, 0, -STEP)]
    return out


def groups(ws, ngroup):
    """Longest-processing-time split of the windows by frames² into ngroup lists, each largest first."""
    load = [0.0] * ngroup
    out = [[] for _ in range(ngroup)]
    for w in ws:
        g = int(np.argmin(load))
        out[g].append(w)
        load[g] += float(w[1]) ** 2
    return out


def same_partition(a, b):
    """True when the labelings a and b group the frames identically."""
    pairs = np.unique(np.stack([a, b], 1), axis=0)
    return len(pairs) == len(np.unique(a)) == len(np.unique(b))


def run(system, tdir, start, ind, out, scratch, group, ngroup, ncpu, kfix=""):
    from ..native_io import load_ca, load_reference
    from ..raw_inputs import topology_path
    from . import ctail_rmsd_cluster as rc
    from . import ctail_pca_cluster as pc

    t0 = time.time()
    rm = np.load(os.path.join(ind, f"rmsd_{system}.npz"))
    km = np.load(os.path.join(ind, f"pcakm_{system}.npz"))
    rows_full = rm["rows"]
    assert np.array_equal(rows_full, km["rows"])
    nfull = len(rows_full)
    per = {r: np.sort(rows_full[rows_full[:, 0] == r, 1]) for r in rc.REPS}
    nf = len(per[rc.REPS[0]])
    for r in rc.REPS:
        assert len(per[r]) == nf and np.array_equal(per[r], np.arange(per[r][0], per[r][0] + nf)), r
    mine = groups(windows(nf), ngroup)[group]
    if not mine:
        print(f"CTAILWIN_DONE {system} g{group} no windows", flush=True)
        return
    nmax = mine[0][1]
    od = os.path.join(out, system)
    os.makedirs(od, exist_ok=True)
    tag = f"_k{kfix}" if kfix not in ("", "0") else ""
    kint = int(kfix) if kfix not in ("", "0", "full") else 0
    tsv, chk = os.path.join(od, f"window_scores{tag}_g{group}.tsv"), os.path.join(od, f"check{tag}_g{group}.txt")
    top = topology_path(system, tdir)

    requested_rows = np.array([(r, frame) for r in rc.REPS for frame in per[r][-nmax:]], dtype=np.int64)
    ca, rows = load_ca(system, tdir, top, int(rows_full[:, 1].min()),
                       replicas=rc.REPS, rows=requested_rows)
    n = len(ca)
    print(f"{system} g{group}: {n} frames, windows {[w for w, _ in mine]} ns", flush=True)

    P = rc.prep(ca)
    dpath = os.path.join(scratch, f"{system}_g{group}_D.f32")
    D = np.memmap(dpath, dtype=np.float32, mode="w+", shape=(n, n)); del D
    jobs = [(i, min(i + rc.BLOCK, n), j, min(j + rc.BLOCK, n)) for i in range(0, n, rc.BLOCK)
            for j in range(i, n, rc.BLOCK)]
    with Pool(ncpu, initializer=rc._init, initargs=(dpath, (n, n), P)) as pool:
        for c, _ in enumerate(pool.imap_unordered(rc._block, jobs, chunksize=4)):
            if c % 500 == 0:
                print(f"blocks {c}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)
    D = np.array(np.memmap(dpath, dtype=np.float32, mode="r", shape=(n, n)))
    os.remove(dpath)
    rng = np.random.default_rng(rc.SEED)
    pr = rng.integers(n, size=(50, 2))
    ref = rc.kabsch_check(ca, pr)
    err = np.abs(rc.dist(*ref.T) - D[pr[:, 0], pr[:, 1]]).max()
    assert err < 1e-3, err

    start_ca = load_reference(start)
    idx = pc.fit_indices()
    nm = rc.MAIN[1] - rc.MAIN[0] + 1
    al = np.concatenate([pc.superpose(ca[s:s + 4096], start_ca, idx) for s in range(0, n, 4096)])
    T = al[:, nm:].reshape(n, -1)
    del al
    lines = [f"{system} group {group} of {ngroup}: {n} frames ({nmax} per replica), native CA input; windows use {DT:g} ns/frame",
             f"distance {rc.DIST}; max |matrix - SVD| over 50 pairs: {err:.1e} A", f"matrix {time.time() - t0:.0f} s"]
    with open(tsv, "w") as fh:
        fh.write("\t".join(COLS) + "\n")

    pos = np.arange(n) % nmax                     # frame position within its replica's tail
    for W, nw in mine:
        t1 = time.time()
        sub = np.flatnonzero(pos >= nmax - nw)
        nsub = len(sub)
        kr = int(rm["k"]) if kfix == "full" else kint or max(2, int(round(int(rm["k"]) * nsub / nfull)))
        kp = int(km["k"]) if kfix == "full" else kint or max(2, int(round(int(km["k"]) * nsub / nfull)))
        mu, w, V = pc.pca(T[sub])
        frac = np.cumsum(w) / w.sum()
        p = int(np.searchsorted(frac, pc.VAR) + 1)
        Y = (T[sub] - mu) @ V[:, :p]

        Dw = D if nsub == n else D[np.ix_(sub, sub)]
        med, lab_r = rc.kmedoids(Dw, kr)[:2]
        sil_r = pc.silhouette(Dw, lab_r, ncpu)
        db_r, one_r = dbcv(Dw, lab_r, p)
        if nsub == nfull:                         # the saved fig2 k for the check
            cr = lab_r if kr == int(rm["k"]) else rc.kmedoids(Dw, int(rm["k"]))[1]
            cs_r = sil_r if kr == int(rm["k"]) else pc.silhouette(Dw, cr, ncpu)
        del Dw
        De = pc.euclid(Y)
        lab_p = pc.kmeans(Y, kp)[0]
        sil_p = pc.silhouette(De, lab_p, ncpu)
        db_p, one_p = dbcv(De, lab_p, p)
        if nsub == nfull:                         # the saved fig3 k for the check
            cp = lab_p if kp == int(km["k"]) else pc.kmeans(Y, int(km["k"]))[0]
            cs_p = sil_p if kp == int(km["k"]) else pc.silhouette(De, cp, ncpu)
        del De
        row = (W, nsub, p, frac[p - 1], kr, db_r, np.median(sil_r), sil_r.mean(), one_r, kp, db_p,
               np.median(sil_p), sil_p.mean(), one_p, time.time() - t1)
        with open(tsv, "a") as fh:
            fh.write("\t".join(f"{v:.17g}" if isinstance(v, (float, np.floating)) else str(v) for v in row) + "\n")
        print(f"{W} ns: {nsub} frames, {p} PCs, RMSD k {kr} DBCV {db_r:.4f} silhouette {np.median(sil_r):.4f}; "
              f"PCA k {kp} DBCV {db_p:.4f} silhouette {np.median(sil_p):.4f}; {time.time() - t1:.0f} s", flush=True)
        if nsub == nfull:                         # the full window against the saved fig2-3 runs
            assert np.array_equal(rows, rows_full), "full-window frames differ from fig2-3"
            lines += [f"full window: RMSD k {kr}, checked at the saved k {int(rm['k'])}: same partition as fig2: "
                      f"{same_partition(cr, rm['label'])}" + (f", max |silhouette - saved| {np.abs(cs_r - rm['silhouette']).max():.1e}"
                      if "silhouette" in rm.files else ", no saved silhouette"),
                      f"full window: PCA k {kp}, checked at the saved k {int(km['k'])}: {p} PCs (saved {int(km['n_pc'])}), "
                      f"same partition as fig3: {same_partition(cp, km['label'])}, max |silhouette - saved| "
                      f"{np.nanmax(np.abs(cs_p - km['silhouette'])):.1e}"]
    with open(chk, "w") as fh:
        fh.write("\n".join(lines) + f"\ntotal {time.time() - t0:.0f} s\n")
    print(f"CTAILWIN_DONE {system} g{group} {time.time() - t0:.0f} s", flush=True)


def merge(out, system, ngroup, kfix=""):
    od = os.path.join(out, system)
    tag = f"_k{kfix}" if kfix not in ("", "0") else ""
    if ngroup < 1:
        raise ValueError("ngroup must be positive")
    required = [os.path.join(od, f"{stem}{tag}_g{g}.{suffix}")
                for g in range(ngroup) for stem, suffix in (("window_scores", "tsv"), ("check", "txt"))]
    for file in required:
        if not os.path.isfile(file):
            raise FileNotFoundError(f"Incomplete window-score shards: {file}")
    body, chk = [], []
    for g in range(ngroup):
        f = os.path.join(od, f"window_scores{tag}_g{g}.tsv")
        with open(f) as fh:
            lines = fh.read().splitlines()
        if not lines or tuple(lines[0].split("\t")) != COLS or len(lines) < 2:
            raise ValueError(f"Empty or malformed window-score shard: {f}")
        try:
            values = np.asarray([line.split("\t") for line in lines[1:]], dtype=float)
        except ValueError as error:
            raise ValueError(f"Malformed window-score rows: {f}") from error
        if values.ndim != 2 or values.shape[1] != len(COLS) or not np.isfinite(values).all():
            raise ValueError(f"Malformed or nonfinite window-score rows: {f}")
        body += lines[1:]
        with open(os.path.join(od, f"check{tag}_g{g}.txt")) as fh:
            check = fh.read()
        if not check.strip():
            raise ValueError(f"Empty partition check for group {g}")
        chk.append(check)
    windows = [float(line.split("\t")[0]) for line in body]
    if len(set(windows)) != len(windows):
        raise ValueError("Duplicate windows across score shards")
    body.sort(key=lambda s: float(s.split("\t")[0]))
    with open(os.path.join(od, f"window_scores{tag}.tsv"), "w") as fh:
        fh.write("\t".join(COLS) + "\n" + "\n".join(body) + "\n")
    with open(os.path.join(od, f"check{tag}.txt"), "w") as fh:
        fh.write("".join(chk))
    # Retain input shards and their verification text for reproducibility.
    print(f"CTAILWIN_MERGED {system} {len(body)} windows", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "check":
        check()
    elif a[0] == "merge":
        merge(a[1], a[2], int(a[3]), a[4] if len(a) > 4 else "")
    else:
        run(*a[1:7], int(a[7]), int(a[8]), int(a[9]) if len(a) > 9 else 1, a[10] if len(a) > 10 else "")
