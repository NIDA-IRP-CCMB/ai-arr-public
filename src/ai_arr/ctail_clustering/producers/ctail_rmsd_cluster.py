"""k-medoids clustering of the βarr1 C-tail (arr2 residues 357-418) on two pairwise Cα RMSDs.

main-tail: the two frames superposed on the main body (residues 7-356), RMSD of the tail;
tail-tail: the two frames superposed on the tail itself. Distance d = sqrt(main-tail² + tail-tail²), or with
CTAIL_DIST=mt the main-tail RMSD alone.
Frames: temperature-sorted replicas 37-46 after the burn-in (400 frames basal, 1000 bound), every frame.
k-medoids: k-medoids++ start (seed 42), then FasterPAM eager swaps until a full pass makes none.

Run through python -m ai_arr.ctail_clustering.raw_workflow. Writes the
partition, frame and cluster metrics, and numerical checks for each state.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

MAIN = (7, 356)
TAIL = (357, 418)
REPS = range(37, 47)
SEED = 42
NTOP = 8
BLOCK = 768
DIST = os.environ.get("CTAIL_DIST", "d")   # "d": sqrt(main-tail² + tail-tail²); "mt": main-tail alone
assert DIST in ("d", "mt"), DIST

_G = {}


def horn(S):
    """Horn's 4x4 matrices from cross-covariances S[..., a, b] = sum x_a y_b."""
    xx, xy, xz = S[..., 0, 0], S[..., 0, 1], S[..., 0, 2]
    yx, yy, yz = S[..., 1, 0], S[..., 1, 1], S[..., 1, 2]
    zx, zy, zz = S[..., 2, 0], S[..., 2, 1], S[..., 2, 2]
    N = np.empty(S.shape[:-2] + (4, 4))
    N[..., 0, 0] = xx + yy + zz; N[..., 0, 1] = yz - zy; N[..., 0, 2] = zx - xz; N[..., 0, 3] = xy - yx
    N[..., 1, 1] = xx - yy - zz; N[..., 1, 2] = xy + yx; N[..., 1, 3] = zx + xz
    N[..., 2, 2] = -xx + yy - zz; N[..., 2, 3] = yz + zy
    N[..., 3, 3] = -xx - yy + zz
    for a, b in ((1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (3, 2)):
        N[..., a, b] = N[..., b, a]
    return N


def quat_rot(q):
    a, b, c, d = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = a*a + b*b - c*c - d*d; R[..., 0, 1] = 2*(b*c - a*d); R[..., 0, 2] = 2*(b*d + a*c)
    R[..., 1, 0] = 2*(b*c + a*d); R[..., 1, 1] = a*a - b*b + c*c - d*d; R[..., 1, 2] = 2*(c*d - a*b)
    R[..., 2, 0] = 2*(b*d - a*c); R[..., 2, 1] = 2*(c*d + a*b); R[..., 2, 2] = a*a - b*b - c*c + d*d
    return R


def cross(X, Y):
    """S[i, j, a, b] = sum_k X[i, k, a] Y[j, k, b]."""
    S = np.empty((X.shape[0], Y.shape[0], 3, 3))
    for a in range(3):
        for b in range(3):
            S[:, :, a, b] = X[:, :, a] @ Y[:, :, b].T
    return S


def pair_rmsd(Mi, Tmi, Tti, Mj, Tmj, Ttj):
    """main-tail and tail-tail RMSD for every pair (i, j); inputs centered as in prep()."""
    nt = Tti.shape[1]
    w, v = np.linalg.eigh(horn(cross(Mi, Mj)))
    R = quat_rot(v[..., :, 3])                                     # rotation taking frame i onto frame j
    St = cross(Tmi, Tmj)
    s_mt = np.einsum("ijab,ijba->ij", R, St)                       # sum_k y_k . R x_k = tr(R S)
    g = lambda T: np.einsum("ika,ika->i", T, T)
    mt2 = (g(Tmi)[:, None] + g(Tmj)[None, :] - 2 * s_mt) / nt
    lam = np.linalg.eigvalsh(horn(cross(Tti, Ttj)))[..., 3]
    tt2 = (g(Tti)[:, None] + g(Ttj)[None, :] - 2 * lam) / nt
    return np.sqrt(np.clip(mt2, 0, None)), np.sqrt(np.clip(tt2, 0, None))


def prep(ca):
    """ca (n, 412, 3) for residues 7-418 -> main-centered main and tail, tail-centered tail."""
    nm = MAIN[1] - MAIN[0] + 1
    M, T = ca[:, :nm].astype(np.float64), ca[:, nm:].astype(np.float64)
    c = M.mean(1, keepdims=True)
    return M - c, T - c, T - T.mean(1, keepdims=True)


def kabsch_check(ca, pairs):
    """Explicit SVD superposition for a few pairs, to test pair_rmsd."""
    nm = MAIN[1] - MAIN[0] + 1
    out = []
    for i, j in pairs:
        A, B = ca[i].astype(np.float64), ca[j].astype(np.float64)
        def fit(P, Q):
            P0, Q0 = P - P.mean(0), Q - Q.mean(0)
            U, _, Vt = np.linalg.svd(P0.T @ Q0)
            D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
            return U @ D @ Vt, P.mean(0), Q.mean(0)
        Rm, pm, qm = fit(A[:nm], B[:nm])
        mt = np.sqrt((((A[nm:] - pm) @ Rm + qm - B[nm:]) ** 2).sum(1).mean())
        Rt, pt, qt = fit(A[nm:], B[nm:])
        tt = np.sqrt((((A[nm:] - pt) @ Rt + qt - B[nm:]) ** 2).sum(1).mean())
        out.append((mt, tt))
    return np.array(out)


def dist(mt, tt):
    """The clustering distance from the main-tail and tail-tail RMSDs (DIST)."""
    return mt if DIST == "mt" else np.sqrt(mt ** 2 + tt ** 2)


def _init(path, shape, prepped):
    _G["D"] = np.memmap(path, dtype=np.float32, mode="r+", shape=shape)
    _G["P"] = prepped


def _block(args):
    i0, i1, j0, j1 = args
    M, Tm, Tt = _G["P"]
    mt, tt = pair_rmsd(M[i0:i1], Tm[i0:i1], Tt[i0:i1], M[j0:j1], Tm[j0:j1], Tt[j0:j1])
    d = dist(mt, tt).astype(np.float32)
    D = _G["D"]
    D[i0:i1, j0:j1] = d
    D[j0:j1, i0:i1] = d.T
    return i0, j0


def kmedoids(D, k, seed=SEED, max_pass=100):
    if not isinstance(max_pass, (int, np.integer)) or isinstance(max_pass, (bool, np.bool_)) or max_pass < 1:
        raise ValueError(f"max_pass must be a positive integer; got {max_pass!r}")
    n = D.shape[0]
    rng = np.random.default_rng(seed)
    med = [int(rng.integers(n))]
    dmin = D[med[0]].astype(np.float64)
    for _ in range(1, k):                                          # k-medoids++
        p = dmin ** 2
        c = int(rng.choice(n, p=p / p.sum()))
        med.append(c)
        dmin = np.minimum(dmin, D[c])
    med = np.array(med)

    def assign(rows):
        dm = D[np.ix_(rows, med)].astype(np.float64)
        o = np.argsort(dm, axis=1)[:, :2]
        r = np.arange(len(rows))
        return o[:, 0], dm[r, o[:, 0]], o[:, 1], dm[r, o[:, 1]]

    allr = np.arange(n)
    n1 = np.empty(n, int); d1 = np.empty(n); n2 = np.empty(n, int); d2 = np.empty(n)
    for s in range(0, n, 4096):
        r = allr[s:s + 4096]
        n1[r], d1[r], n2[r], d2[r] = assign(r)
    swaps = 0; passes = 0
    is_med = np.zeros(n, bool); is_med[med] = True
    while passes < max_pass:
        passes += 1; changed = 0
        loss = np.bincount(n1, weights=d2 - d1, minlength=k)
        for c in range(n):
            if is_med[c]:
                continue
            d = D[c].astype(np.float64)
            m1 = d < d1
            acc = (d[m1] - d1[m1]).sum()
            delta = loss + np.bincount(n1[m1], weights=(d1 - d2)[m1], minlength=k)
            m2 = ~m1 & (d < d2)
            delta += np.bincount(n1[m2], weights=(d - d2)[m2], minlength=k)
            kk = int(np.argmin(delta))
            if delta[kk] + acc < -1e-6:
                old = med[kk]; is_med[old] = False; is_med[c] = True; med[kk] = c
                aff = np.where((n1 == kk) | (n2 == kk))[0]
                rest = np.setdiff1d(allr, aff, assume_unique=True)
                dr = d[rest]
                a = dr < d1[rest]; b = ~a & (dr < d2[rest])
                ra, rb = rest[a], rest[b]
                n2[ra], d2[ra] = n1[ra], d1[ra]; n1[ra], d1[ra] = kk, dr[a]
                n2[rb], d2[rb] = kk, dr[b]
                if len(aff):
                    n1[aff], d1[aff], n2[aff], d2[aff] = assign(aff)
                loss = np.bincount(n1, weights=d2 - d1, minlength=k)
                swaps += 1; changed += 1
        print(f"pass {passes}: {changed} swaps, TD {d1.sum():.1f}", flush=True)
        if not changed:
            break
    else:
        raise RuntimeError(f"FasterPAM did not converge in {max_pass} passes; the last pass made {changed} swaps")
    return med, n1, d1.sum(), passes, swaps


def silhouette(D, lab, k):
    cnt = np.bincount(lab, minlength=k).astype(np.float64)
    s = np.zeros(len(lab))
    for i in range(len(lab)):
        sums = np.bincount(lab, weights=D[i], minlength=k)
        li = lab[i]
        if cnt[li] < 2:
            continue
        a = sums[li] / (cnt[li] - 1)
        m = sums / np.where(cnt > 0, cnt, np.inf); m[li] = np.inf
        b = m.min()
        s[i] = (b - a) / max(a, b)
    return s


def main(argv=None, *, top_count=NTOP, on_partition=None):
    from ..native_io import load_ca, load_reference
    from ..raw_inputs import topology_path
    args = sys.argv[1:] if argv is None else argv
    system, tdir, start, k, burn, out, scratch = args[:7]
    k, burn = int(k), int(burn)
    ncpu = int(args[7]) if len(args) > 7 else 1
    od = os.path.join(out, system); os.makedirs(od, exist_ok=True)
    top = topology_path(system, tdir)
    t0 = time.time()

    ca, rows = load_ca(system, tdir, top, burn, replicas=REPS)
    for r in REPS:
        print(f"rep{r}: kept {np.count_nonzero(rows[:, 0] == r)} frames", flush=True)
    n = len(ca)
    P = prep(ca)

    rng = np.random.default_rng(SEED)
    pairs = rng.integers(n, size=(50, 2))
    ref = kabsch_check(ca, pairs)
    got = np.array([[x[0, 0] for x in pair_rmsd(*(a[[i]] for a in P), *(a[[j]] for a in P))] for i, j in pairs])
    err = np.abs(ref - got).max()
    with open(os.path.join(od, "check.txt"), "w") as fh:
        fh.write(f"frames {n}\nmax |pair_rmsd - SVD| over 50 pairs: {err:.2e} A\n")
    assert err < 1e-3, err

    dpath = os.path.join(scratch, f"{system}_D.f32")
    D = np.memmap(dpath, dtype=np.float32, mode="w+", shape=(n, n)); del D
    jobs = [(i, min(i + BLOCK, n), j, min(j + BLOCK, n)) for i in range(0, n, BLOCK) for j in range(i, n, BLOCK)]
    with Pool(ncpu, initializer=_init, initargs=(dpath, (n, n), P)) as pool:
        for c, _ in enumerate(pool.imap_unordered(_block, jobs, chunksize=4)):
            if c % 200 == 0:
                print(f"blocks {c}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)
    D = np.array(np.memmap(dpath, dtype=np.float32, mode="r", shape=(n, n)))
    os.remove(dpath)
    print(f"matrix done {time.time() - t0:.0f} s", flush=True)

    med, lab, td, passes, swaps = kmedoids(D, k)
    sil = silhouette(D, lab, k)
    del D
    size = np.bincount(lab, minlength=k)
    order = np.argsort(-size, kind="stable")                       # rank 1 = most populated
    rank = np.empty(k, int); rank[order] = np.arange(1, k + 1)
    lab_r = rank[lab]; med_r = med[order]

    reference = load_reference(start)
    Ps = prep(reference[None].astype(np.float32))
    mt_s, tt_s = [], []
    for s0 in range(0, n, 4096):
        a, b = pair_rmsd(*(x[s0:s0 + 4096] for x in P), *Ps)
        mt_s.append(a[:, 0]); tt_s.append(b[:, 0])
    mt_s, tt_s = np.concatenate(mt_s), np.concatenate(tt_s)

    stats = []
    for c in range(1, k + 1):
        m = np.where(lab_r == c)[0]
        if len(m) > 1:
            smt = stt = 0.0; npair = 0
            for s0 in range(0, len(m), 1024):
                a, b = pair_rmsd(*(x[m[s0:s0 + 1024]] for x in P), *(x[m] for x in P))
                iu = np.arange(s0, min(s0 + 1024, len(m)))[:, None] < np.arange(len(m))[None, :]
                smt += a[iu].sum(); stt += b[iu].sum(); npair += iu.sum()
            mmt, mtt = smt / npair, stt / npair
        else:
            mmt = mtt = 0.0
        stats.append((c, len(m), len(m) / n, *rows[med_r[c - 1]], mmt, mtt, sil[m].mean()))
    np.savez_compressed(os.path.join(od, "clusters.npz"), rows=rows, label=lab_r, medoid=med_r, silhouette=sil,
                        mt_start=mt_s, tt_start=tt_s, td=td, passes=passes, swaps=swaps, k=k, burn=burn)
    with open(os.path.join(od, "clusters.tsv"), "w") as fh:
        fh.write("cluster\tframes\tfraction\tmedoid_rep\tmedoid_frame\tmean_main_tail_rmsd\tmean_tail_tail_rmsd\tmean_silhouette\n")
        for c, nn, f, r, fr, a, b, s in stats:
            fh.write(f"{c}\t{nn}\t{f:.17g}\t{r}\t{fr}\t{a:.17g}\t{b:.17g}\t{s:.17g}\n")
    with open(os.path.join(od, "frames.tsv"), "w") as fh:
        fh.write("rep\tframe\tcluster\tmain_tail_rmsd_start\ttail_tail_rmsd_start\tsilhouette\n")
        for (r, fr), c, a, b, s in zip(rows, lab_r, mt_s, tt_s, sil):
            fh.write(f"{r}\t{fr}\t{c}\t{a:.17g}\t{b:.17g}\t{s:.17g}\n")
    with open(os.path.join(od, "check.txt"), "a") as fh:
        fh.write(f"k {k}\npasses {passes}\nswaps {swaps}\nTD {td:.1f}\nmean silhouette {sil.mean():.4f}\n"
                 f"top-{top_count} fraction {size[order[:top_count]].sum() / n:.4f}\n")

    if on_partition is not None:
        on_partition(topology=top, trajectories=tdir, system=system, reference=reference, output=od,
                     rows=rows, labels=lab_r, medoids=med_r)
    print(f"CTAILCLUST_DONE {system} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
