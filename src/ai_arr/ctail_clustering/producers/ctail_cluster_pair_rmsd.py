"""Within-cluster pairwise C-tail RMSDs of three clusterings of the same frames: RMSD k-medoids (fig1-2),
PCA k-means (fig3-4) and the TAE draft's HDBSCAN partition (noise frames in no cluster).

Every pair of frames in the same cluster, frames pooled over replicas 37-46, for the whole tail (Cα 357-418) and
its proximal (357-383), chameleon (384-396) and distal (397-418) segments (Asher et al. 2022). main-tail: the pair
superposed on the main-body Cα 7-356, RMSD of the segment; tail-tail: the pair superposed on the segment itself;
d = sqrt(main-tail² + tail-tail²). The whole-tail values are those of ctail_rmsd_cluster.pair_rmsd.

Run (compute node): python3 ctail_cluster_pair_rmsd.py <system> <traj_dir> <burnin> <in_dir> <out_dir> [ncpu] [methods_csv]
methods_csv defaults to rmsd,pcakm,tae; tae alone computes only the TAE summaries.
in_dir holds rmsd_<system>.npz, pcakm_<system>.npz and tae_<system>.npz, each with rows (rep, frame) and label
(0 = no cluster, 1..k). Writes <out_dir>/<system>/pair_rmsd.npz (per method: pooled pair counts per BIN-Å bin, the
mean of the clusters' own normalized histograms, per-cluster pair means and SDs; axes segment x metric x bin) and
check.txt. Companions: ctail_rmsd_cluster.py, run_ctail_cluster_pair_rmsd_biowulf.sh.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

METHODS = ("rmsd", "pcakm", "tae")
SEGMENTS = (("ctail", 357, 418), ("proximal", 357, 383), ("chameleon", 384, 396), ("distal", 397, 418))
METRICS = ("mt", "tt", "d")
BIN, NBIN = 0.05, 2000          # 0-100 Å
CHUNK = 256
NCHECK = 40                     # pairs checked against an explicit SVD superposition
_G = {}


def selected_methods(value=None):
    """Validate an optional subset before importing trajectory dependencies."""
    if value is None:
        return METHODS
    methods = tuple(method.strip() for method in value.split(","))
    if not methods or any(method not in METHODS for method in methods):
        raise ValueError(f"methods_csv must list methods from {METHODS}; got {value!r}")
    if len(set(methods)) != len(methods):
        raise ValueError(f"methods_csv contains duplicate methods: {value!r}")
    return methods


def prep(ca, segments=None):
    """ca (n, 412, 3), residues 7-418 -> main body centered on its centroid, and per segment its coordinates in
    that frame, centered on itself, and both squared norms."""
    from . import ctail_rmsd_cluster as rc
    nm = rc.MAIN[1] - rc.MAIN[0] + 1
    M = ca[:, :nm].astype(np.float64)
    c = M.mean(1, keepdims=True)
    M -= c
    segs = []
    for _, a, b in SEGMENTS if segments is None else segments:
        Tm = ca[:, nm + a - rc.TAIL[0]:nm + b - rc.TAIL[0] + 1].astype(np.float64) - c
        Tt = Tm - Tm.mean(1, keepdims=True)
        segs.append((Tm, Tt, np.einsum("ika,ika->i", Tm, Tm), np.einsum("ika,ika->i", Tt, Tt)))
    return M, segs


def pairs(P, i, j):
    """(segment, metric, len(i), len(j)) RMSDs, as ctail_rmsd_cluster.pair_rmsd per segment."""
    from . import ctail_rmsd_cluster as rc
    M, segs = P
    _, v = np.linalg.eigh(rc.horn(rc.cross(M[i], M[j])))
    R = rc.quat_rot(v[..., :, 3])                                   # rotation taking frame i onto frame j
    out = np.empty((len(segs), 3, len(i), len(j)))
    for k, (Tm, Tt, gm, gt) in enumerate(segs):
        n = Tm.shape[1]
        s_mt = np.einsum("ijab,ijba->ij", R, rc.cross(Tm[i], Tm[j]))
        lam = np.linalg.eigvalsh(rc.horn(rc.cross(Tt[i], Tt[j])))[..., 3]
        out[k, 0] = np.sqrt(np.clip((gm[i][:, None] + gm[j][None, :] - 2 * s_mt) / n, 0, None))
        out[k, 1] = np.sqrt(np.clip((gt[i][:, None] + gt[j][None, :] - 2 * lam) / n, 0, None))
    out[:, 2] = np.sqrt(out[:, 0] ** 2 + out[:, 1] ** 2)
    return out


def svd_check(ca, P, rng):
    """Largest |pairs - explicit SVD superposition| over NCHECK random pairs, every segment and metric."""
    from . import ctail_rmsd_cluster as rc
    nm = rc.MAIN[1] - rc.MAIN[0] + 1

    def fit(X, Y):
        X0, Y0 = X - X.mean(0), Y - Y.mean(0)
        U, _, Vt = np.linalg.svd(X0.T @ Y0)
        return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt, X.mean(0), Y.mean(0)

    err = 0.0
    for i, j in rng.integers(len(ca), size=(NCHECK, 2)):
        A, B = ca[i].astype(np.float64), ca[j].astype(np.float64)
        got = pairs(P, np.array([i]), np.array([j]))[:, :2, 0, 0]
        R, pa, pb = fit(A[:nm], B[:nm])
        for k, (_, a, b) in enumerate(SEGMENTS):
            sa, sb = A[nm + a - rc.TAIL[0]:nm + b - rc.TAIL[0] + 1], B[nm + a - rc.TAIL[0]:nm + b - rc.TAIL[0] + 1]
            mt = np.sqrt((((sa - pa) @ R + pb - sb) ** 2).sum(1).mean())
            Rs, qa, qb = fit(sa, sb)
            tt = np.sqrt((((sa - qa) @ Rs + qb - sb) ** 2).sum(1).mean())
            err = max(err, abs(got[k, 0] - mt), abs(got[k, 1] - tt))
    return err


def _init(P):
    _G["P"] = P


def _cluster(m):
    """Histograms (segment, metric, bin) and sums over the pairs i < j of the frames m."""
    h = np.zeros((len(SEGMENTS), 3, NBIN), np.int64)
    s = np.zeros((len(SEGMENTS), 3, 2))
    over = 0
    for s0 in range(0, len(m), CHUNK):
        v = pairs(_G["P"], m[s0:s0 + CHUNK], m)
        iu = np.arange(s0, min(s0 + CHUNK, len(m)))[:, None] < np.arange(len(m))[None, :]
        v = v[:, :, iu]                                             # (segment, metric, pairs)
        q = (v / BIN).astype(np.int64)
        over += int((q >= NBIN).sum())
        q = np.minimum(q, NBIN - 1)
        for a in range(len(SEGMENTS)):
            for b in range(3):
                h[a, b] += np.bincount(q[a, b], minlength=NBIN)
        s[..., 0] += v.sum(2); s[..., 1] += (v * v).sum(2)
    return h, s, over


def main():
    if not 6 <= len(sys.argv) <= 8:
        raise ValueError("Expected system traj_dir burnin in_dir out_dir [ncpu] [methods_csv]")
    system, tdir, burn, ind, out = sys.argv[1:6]
    burn = int(burn)
    ncpu = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    methods = selected_methods(sys.argv[7] if len(sys.argv) > 7 else None)
    if burn < 0 or ncpu < 1:
        raise ValueError("burnin must be nonnegative and ncpu must be positive")
    from ..native_io import load_ca
    from ..raw_inputs import topology_path
    from . import ctail_rmsd_cluster as rc
    t0 = time.time()
    top = topology_path(system, tdir)
    with np.load(os.path.join(ind, f"{methods[0]}_{system}.npz"), allow_pickle=False) as first:
        partition_rows = np.array(first["rows"], copy=True)
    ca, rows = load_ca(system, tdir, top, burn, replicas=rc.REPS, rows=partition_rows)
    P = prep(ca)
    rng = np.random.default_rng(rc.SEED)
    e_svd = svd_check(ca, P, rng)
    i, j = rng.integers(len(ca), size=(2, 64))
    Q = rc.prep(ca[np.r_[i, j]])
    a, b = rc.pair_rmsd(*(x[:64] for x in Q), *(x[64:] for x in Q))
    e_rc = np.abs(pairs(P, i, j)[0, :2] - np.stack([a, b])).max()
    del ca
    assert e_svd < 1e-3 and e_rc < 1e-4, (e_svd, e_rc)
    lines = [f"frames {len(rows)}; bins {BIN} Å x {NBIN}; segments " +
             ", ".join(f"{n} {x}-{y}" for n, x, y in SEGMENTS),
             f"check: max |RMSD - explicit SVD| over {NCHECK} pairs {e_svd:.1e} Å; whole tail vs "
             f"ctail_rmsd_cluster.pair_rmsd over 64 x 64 pairs {e_rc:.1e} Å"]
    print("\n".join(lines), f"{time.time() - t0:.0f} s", flush=True)

    res = {"bin": BIN, "nbin": NBIN, "rows": rows, "segments": np.array([n for n, _, _ in SEGMENTS]),
           "segment_range": np.array([(x, y) for _, x, y in SEGMENTS]), "metrics": np.array(METRICS)}
    with Pool(ncpu, initializer=_init, initargs=(P,)) as pool:
        for meth in methods:
            with np.load(os.path.join(ind, f"{meth}_{system}.npz"), allow_pickle=False) as z:
                if not np.array_equal(z["rows"], rows):
                    raise ValueError(f"{meth} frames differ from the trajectories")
                labels = z["label"]
            if labels.ndim != 1 or len(labels) != len(rows) or not np.issubdtype(labels.dtype, np.integer) or (labels < 0).any():
                raise ValueError(f"{meth}: labels must be one nonnegative integer per trajectory frame")
            lab = labels.astype(np.int64)
            k = int(lab.max())
            if k == 0:
                raise ValueError(f"{meth}: no non-noise clusters to summarize")
            members = [np.flatnonzero(lab == c) for c in range(1, k + 1)]
            assert all(len(m) for m in members), f"{meth}: an empty cluster"
            n = np.array([len(m) for m in members])
            npair = n * (n - 1) // 2
            pooled = np.zeros((len(SEGMENTS), 3, NBIN), np.int64)
            cw = np.zeros((len(SEGMENTS), 3, NBIN))
            S = np.zeros((k, len(SEGMENTS), 3, 2))
            over = 0
            order = np.argsort(-n)                                  # largest first, for load balance
            for c, (h, s, o) in zip(order, pool.imap(_cluster, [members[c] for c in order])):
                assert (h.sum(2) == npair[c]).all(), f"{meth} cluster {c + 1}: pair counts"
                pooled += h; S[c] = s; over += o
                if npair[c]:
                    cw += h / npair[c]
            ok = npair > 0
            cw /= ok.sum()                                          # clusters weighted equally
            np_ = np.maximum(npair, 1)[:, None, None]
            mean = np.where(ok[:, None, None], S[..., 0] / np_, np.nan)
            sd = np.sqrt(np.maximum(S[..., 1] / np_ - mean ** 2, 0))
            res.update({f"{meth}_label": lab, f"{meth}_n": n, f"{meth}_npair": npair, f"{meth}_pooled": pooled,
                        f"{meth}_cluster_weighted": cw, f"{meth}_mean": mean, f"{meth}_sd": sd})
            pm = S[..., 0].sum(0) / npair.sum()
            lines.append(f"{meth}: {k} clusters, {n.sum()} frames ({len(rows) - n.sum()} in none), {npair.sum()} "
                         f"pairs, {over} values past {BIN * NBIN:.0f} Å; pooled mean main-tail / tail-tail (Å) " +
                         ", ".join(f"{name} {pm[q, 0]:.3f} / {pm[q, 1]:.3f}" for q, (name, _, _) in enumerate(SEGMENTS)))
            print(lines[-1], f"{time.time() - t0:.0f} s", flush=True)
    od = os.path.join(out, system); os.makedirs(od, exist_ok=True)
    np.savez_compressed(os.path.join(od, "pair_rmsd.npz"), **res)
    with open(os.path.join(od, "check.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"CTAILPAIR_DONE {system} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
