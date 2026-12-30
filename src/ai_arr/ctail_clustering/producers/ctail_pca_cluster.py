"""PCA-based k-means clustering of the βarr1 C-tail (arr2 residues 357-418) at the TAE cluster count.

Frames: as ctail_rmsd_cluster.py. Each frame is superposed on the main-body Cα 7-356 of the system's start
structure, the fit of the RMSD distance (ctail_rmsd_cluster.py) and of ai-arr's main-body-tail RMSDs
(ai_arr.config.main_body_residues); the tail Cα coordinates
(62 x 3) then go into one PCA, and the leading components explaining 95% of the variance are kept (the
paper's PCA preprocessing). Distance: Euclidean in that PC space.
k-means at the TAE count (481 basal, 835 V2Rpp-bound): greedy k-means++ start (seed 42), Lloyd iterations
until no frame changes cluster; per-frame silhouette on the same distance.

Run through python -m ai_arr.ctail_clustering.raw_workflow. Writes the
partition, frame and cluster metrics, numerical checks, and PCA artifacts.
"""
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

from .ctail_rmsd_cluster import MAIN, REPS, SEED, pair_rmsd, prep

VAR = 0.95
MAX_ITER = 1000
WITHIN_CAP = 1500        # within-cluster pairwise RMSD from at most this many members (seeded draw)
BLK = 2048
NTOP = 8
_S = {}


def fit_indices():
    """Indices, among a frame's 412 Cα, of the fit atoms: the main-body Cα 7-356 (MAIN)."""
    return np.arange(MAIN[1] - MAIN[0] + 1)


def superpose(ca, ref, idx):
    """Every frame of ca (n, 412, 3) moved onto ref (412, 3) by the Kabsch fit of the atoms idx."""
    P, Q = ca[:, idx].astype(np.float64), ref[idx].astype(np.float64)
    p, q = P.mean(1, keepdims=True), Q.mean(0)
    H = np.einsum("nka,kb->nab", P - p, Q - q)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    U[:, :, 2] *= d[:, None]
    R = U @ Vt
    return np.einsum("nka,nab->nkb", ca - p, R) + q


def pca(X):
    """(mean, eigenvalues, eigenvectors as columns), largest first."""
    mu = X.mean(0)
    Xc = X - mu
    w, V = np.linalg.eigh(Xc.T @ Xc / (len(X) - 1))
    o = np.argsort(w)[::-1]
    return mu, w[o], V[:, o]


def euclid(Y):
    """Full Euclidean distance matrix (float32) of the rows of Y."""
    n = len(Y)
    sq = (Y ** 2).sum(1)
    D = np.empty((n, n), np.float32)
    for s in range(0, n, BLK):
        d2 = sq[s:s + BLK, None] + sq[None, :] - 2 * Y[s:s + BLK] @ Y.T
        D[s:s + BLK] = np.sqrt(np.clip(d2, 0, None))
    np.fill_diagonal(D, 0)
    return D


def kmeans(Y, k, seed=SEED, max_iter=MAX_ITER):
    """k-means++ start, then Lloyd until no label changes; an emptied cluster takes the frame farthest from
    its own center. Returns labels, centers, iterations, inertia."""
    n = len(Y)
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(n))]
    d2 = ((Y - Y[idx[0]]) ** 2).sum(1)
    trials = 2 + int(np.log(k))                  # greedy k-means++, as scikit-learn
    for _ in range(1, k):
        cand = np.searchsorted(np.cumsum(d2), rng.random(trials) * d2.sum()).clip(max=n - 1)
        new = np.minimum(d2[None, :], ((Y[None, :, :] - Y[cand][:, None, :]) ** 2).sum(2))
        b = int(np.argmin(new.sum(1)))
        idx.append(int(cand[b]))
        d2 = new[b]
    C = Y[idx].copy()
    lab = np.full(n, -1)
    sq = (Y ** 2).sum(1)
    for it in range(1, max_iter + 1):
        new = np.empty(n, int)
        dmin = np.empty(n)
        for s in range(0, n, BLK):
            d = sq[s:s + BLK, None] + (C ** 2).sum(1)[None, :] - 2 * Y[s:s + BLK] @ C.T
            new[s:s + BLK] = d.argmin(1)
            dmin[s:s + BLK] = d[np.arange(len(d)), new[s:s + BLK]]
        cnt = np.bincount(new, minlength=k)
        for e in np.flatnonzero(cnt == 0):
            far = int(np.argmax(np.where(cnt[new] > 1, dmin, -1)))
            cnt[new[far]] -= 1
            new[far], dmin[far] = e, 0.0
            cnt[e] = 1
        if np.array_equal(new, lab):
            break
        lab = new
        for a in range(Y.shape[1]):
            C[:, a] = np.bincount(lab, weights=Y[:, a], minlength=k) / cnt
    else:
        raise RuntimeError(f"k-means did not converge in {max_iter} iterations")
    return lab, C, it, float(dmin.clip(0).sum())


def _sil(rows):
    D, lab, cnt = _S["D"], _S["lab"], _S["cnt"]
    out = np.zeros(len(rows))
    for j, i in enumerate(rows):
        li = lab[i]
        if cnt[li] < 2:
            continue
        sums = np.bincount(lab, weights=D[i], minlength=len(cnt))
        a = sums[li] / (cnt[li] - 1)
        m = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.inf)
        m[li] = np.inf
        out[j] = (m.min() - a) / max(a, m.min())
    return out


def silhouette(D, lab, ncpu):
    """Per-frame silhouette of 0-based labels on the distance matrix D."""
    _S.update(D=D, lab=lab, cnt=np.bincount(lab).astype(float))
    with get_context("fork").Pool(ncpu) as pool:
        return np.concatenate(pool.map(_sil, np.array_split(np.arange(len(lab)), max(1, ncpu * 8))))




def medoids(D, lab_r, k):
    """Select the frame with the least summed distance in each cluster."""
    med_r = []
    for label in range(1, k + 1):
        members = np.flatnonzero(lab_r == label)
        total = np.zeros(len(members))
        for start in range(0, len(members), BLK):
            block = members[start:start + BLK]
            total[start:start + BLK] = D[np.ix_(block, members)].sum(axis=1)
        med_r.append(members[int(np.argmin(total))])
    return np.asarray(med_r)


def ranked(lab):
    """0-based labels (-1 noise) -> rank labels 1.. by population, 0 noise."""
    k = lab.max() + 1
    size = np.bincount(lab[lab >= 0], minlength=k)
    order = np.argsort(-size, kind="stable")
    rank = np.empty(k, int)
    rank[order] = np.arange(1, k + 1)
    return np.where(lab >= 0, rank[np.maximum(lab, 0)], 0), k


def write(od, D, lab_r, k, sil, rows, P, Y, start_rmsd, extra, check, *, top_count=NTOP):
    os.makedirs(od, exist_ok=True)
    n = len(lab_r)
    med_r = medoids(D, lab_r, k)
    nclu = (lab_r > 0).sum()
    rng = np.random.default_rng(SEED)
    stats = []
    for c in range(1, k + 1):
        m = np.where(lab_r == c)[0]
        mm = np.sort(rng.choice(m, WITHIN_CAP, replace=False)) if len(m) > WITHIN_CAP else m
        smt = stt = 0.0
        npair = 0
        for s0 in range(0, len(mm), 1024):
            a, b = pair_rmsd(*(x[mm[s0:s0 + 1024]] for x in P), *(x[mm] for x in P))
            iu = np.arange(s0, min(s0 + 1024, len(mm)))[:, None] < np.arange(len(mm))[None, :]
            smt += a[iu].sum(); stt += b[iu].sum(); npair += iu.sum()
        stats.append((c, len(m), len(m) / n, len(m) / nclu, *rows[med_r[c - 1]], smt / max(npair, 1),
                      stt / max(npair, 1), np.nanmean(sil[m]) if np.isfinite(sil[m]).any() else np.nan))
    mt_s, tt_s = start_rmsd
    np.savez_compressed(os.path.join(od, "clusters.npz"), rows=rows, label=lab_r, medoid=med_r, silhouette=sil,
                        pc1=Y[:, 0], pc2=Y[:, 1], mt_start=mt_s, tt_start=tt_s, k=k, **extra)
    with open(os.path.join(od, "clusters.tsv"), "w") as fh:
        fh.write("cluster\tframes\tfraction\tfraction_clustered\tmedoid_rep\tmedoid_frame\tmean_main_tail_rmsd\t"
                 "mean_tail_tail_rmsd\tmean_silhouette\n")
        for c, nn, f, fc, r, fr, a, b, s in stats:
            fh.write(f"{c}\t{nn}\t{f:.17g}\t{fc:.17g}\t{r}\t{fr}\t{a:.17g}\t{b:.17g}\t{s:.17g}\n")
    with open(os.path.join(od, "frames.tsv"), "w") as fh:
        fh.write("rep\tframe\tcluster\tpc1\tpc2\tmain_tail_rmsd_start\ttail_tail_rmsd_start\tsilhouette\n")
        for (r, fr), c, p1, p2, a, b, s in zip(rows, lab_r, Y[:, 0], Y[:, 1], mt_s, tt_s, sil):
            fh.write(f"{r}\t{fr}\t{c}\t{p1:.17g}\t{p2:.17g}\t{a:.17g}\t{b:.17g}\t{'' if np.isnan(s) else f'{s:.17g}'}\n")
    size = np.bincount(lab_r, minlength=k + 1)[1:]
    with open(os.path.join(od, "check.txt"), "w") as fh:
        fh.write(check + f"clusters {k}\nnoise {100 * (lab_r == 0).mean():.2f}%\n"
                 f"mean silhouette {np.nanmean(sil):.4f}\ntop-{top_count} fraction {size[:top_count].sum() / n:.4f}\n")

    return med_r


def main(argv=None, *, top_count=NTOP, on_partition=None):
    from ..native_io import load_ca, load_reference
    from ..raw_inputs import topology_path
    args = sys.argv[1:] if argv is None else argv
    system, tdir, start, k, burn, out = args[:6]
    k, burn = int(k), int(burn)
    ncpu = int(args[6]) if len(args) > 6 else 1
    top = topology_path(system, tdir)
    t0 = time.time()

    ca, rows = load_ca(system, tdir, top, burn, replicas=REPS)
    n = len(ca)
    ref = load_reference(start)
    idx = fit_indices()
    al = np.concatenate([superpose(ca[s:s + 4096], ref, idx) for s in range(0, n, 4096)])

    # check: the batched fit against an explicit SVD fit for 50 frames
    rng = np.random.default_rng(SEED)
    err = 0.0
    for i in rng.integers(n, size=50):
        A = ca[i, idx].astype(np.float64)
        U, _, Vt = np.linalg.svd((A - A.mean(0)).T @ (ref[idx] - ref[idx].mean(0)))
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        err = max(err, np.abs((ca[i] - A.mean(0)) @ R + ref[idx].mean(0) - al[i]).max())
    assert err < 1e-3, err
    srmsd = np.sqrt(((al[:, idx] - ref[idx]) ** 2).sum(2).mean(1))

    nm = MAIN[1] - MAIN[0] + 1
    X = al[:, nm:].reshape(n, -1)
    mu, w, V = pca(X)
    frac = np.cumsum(w) / w.sum()
    p = int(np.searchsorted(frac, VAR) + 1)
    Y = (X - mu) @ V[:, :p]
    assert np.allclose(Y.var(0, ddof=1), w[:p], rtol=1e-6)
    pdir = os.path.join(out, "pca", system); os.makedirs(pdir, exist_ok=True)
    np.savez_compressed(os.path.join(pdir, "pca.npz"), mean=mu, eigenvalues=w, components=V[:, :p], n_pc=p,
                        fit_residues=np.arange(MAIN[0], MAIN[1] + 1), fit_rmsd=srmsd, rows=rows)
    D = euclid(Y)
    pr = rng.integers(n, size=(200, 2))
    derr = np.abs(D[pr[:, 0], pr[:, 1]] - np.linalg.norm(Y[pr[:, 0]] - Y[pr[:, 1]], axis=1)).max()
    assert derr < 1e-2, derr
    print(f"frames {n}, {p} PCs ({100 * frac[p - 1]:.1f}%), PC1 {100 * w[0] / w.sum():.1f}%, PC2 "
          f"{100 * w[1] / w.sum():.1f}%, matrix {time.time() - t0:.0f} s", flush=True)

    P = prep(ca)
    Ps = prep(ref[None].astype(np.float32))
    mt_s, tt_s = [], []
    for s0 in range(0, n, 4096):
        a, b = pair_rmsd(*(x[s0:s0 + 4096] for x in P), *Ps)
        mt_s.append(a[:, 0]); tt_s.append(b[:, 0])
    start_rmsd = (np.concatenate(mt_s), np.concatenate(tt_s))
    head = (f"frames {n}\nmain-body fit Calpha {len(idx)}; max |batched fit - SVD| over 50 frames: {err:.2e} A\n"
            f"main-body RMSD to start: median {np.median(srmsd):.2f} A, max {srmsd.max():.2f} A\n"
            f"PCs kept {p} ({100 * frac[p - 1]:.2f}% of the variance); PC1 {100 * w[0] / w.sum():.2f}%, "
            f"PC2 {100 * w[1] / w.sum():.2f}%\nmax |D - norm| over 200 pairs: {derr:.1e}\n")

    lab, C, it, inertia = kmeans(Y, k)
    lab_r, kk = ranked(lab)
    assert kk == k and (np.bincount(lab, minlength=k) > 0).all()
    sil = silhouette(D, lab, ncpu)
    print(f"k-means k {k}: {it} iterations, inertia {inertia:.1f}, silhouette {sil.mean():.4f}  "
          f"{time.time() - t0:.0f} s", flush=True)
    output = os.path.join(out, "kmeans", system)
    med_r = write(output, D, lab_r, k, sil, rows, P, Y, start_rmsd,
          dict(n_pc=p, iterations=it, inertia=inertia, burn=burn),
          head + f"k-means: greedy k-means++ seed {SEED}, {it} Lloyd iterations to no change, inertia {inertia:.1f}\n",
                  top_count=top_count)
    if on_partition is not None:
        on_partition(topology=top, trajectories=tdir, system=system, reference=ref, output=output,
                     rows=rows, labels=lab_r, medoids=med_r, distances=D)

    print(f"CTAILPCA_DONE {system} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
