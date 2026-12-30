#!/usr/bin/env python3
"""DBCV (Moulavi et al. 2014) as hdbscan.validity.validity_index computes it (hdbscan 0.8,
metric euclidean, d = the data's dimension), without its dense per-cluster matrices, so a
cluster of 10^5 frames fits in memory: core distances summed in row chunks, the internal MST
by Prim's algorithm on the fly, the separations as chunked minima.

Run: imported by crevice_tae_cluster.py; `dbcv.py` alone runs the self-check against
     dense(), a line-for-line transcription of the hdbscan code on small data.
Companions: crevice_tae_cluster.py
"""
import numpy as np

CHUNK = 2048


def _d(a, b):
    """Euclidean distances, a (m, D) by b (n, D)."""
    return np.sqrt(np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T, 0.0))


def core(Xc, d):
    """hdbscan's all_points_core_distance: (sum over the cluster's other points of
    dist^-d / (n - 1))^(-1/d), zero distances left out."""
    n = len(Xc)
    s = np.zeros(n)
    for i in range(0, n, CHUNK):
        D = _d(Xc[i:i + CHUNK], Xc)
        # the dot-product form leaves ~1e-8 on the diagonal, which would dominate the sum
        r = np.arange(len(D))
        D[r, i + r] = 0.0
        # hdbscan leaves exact zeros (the point itself and duplicates) out of the sum
        with np.errstate(divide="ignore"):
            inv = np.where(D != 0, D ** -d, 0.0)
        s[i:i + CHUNK] = inv.sum(1)
    s /= n - 1
    return np.zeros(n) if s.sum() == 0 else s ** (-1.0 / d)


def mst(Xc, cd):
    """hdbscan's mst_linkage_core (Prim from node 0, the lowest index on a tie) with
    internal_minimum_spanning_tree's parent rule (the lowest-index tree node whose mutual
    reachability to the new node isclose to the edge weight), computed on the fly:
    (parent, child, weight). The MR distances tie often, so the rule decides the tree."""
    n = len(Xc)
    mr = lambda k: np.maximum(np.sqrt(((Xc - Xc[k]) ** 2).sum(1)), np.maximum(cd, cd[k]))
    best = np.full(n, np.inf)
    done = np.zeros(n, dtype=bool)
    cur, edges = 0, []
    for _ in range(n - 1):
        done[cur] = True
        best = np.minimum(best, mr(cur))
        nxt = int(np.argmin(np.where(done, np.inf, best)))
        w = best[nxt]
        cand = np.where(done & np.isclose(mr(nxt), w))[0]
        edges.append((cand[0], nxt, w))
        cur = nxt
    return np.array(edges, dtype=float).reshape(-1, 3)


def internal(E, n):
    """hdbscan's internal_minimum_spanning_tree: vertices of degree > 1, and the edges joining
    two of them (all edges when there are none)."""
    deg = np.bincount(E[:, :2].ravel().astype(np.intp), minlength=n)
    v = np.where(deg > 1)[0]
    if not len(v):
        v = np.array([0])
    sel = np.isin(E[:, 0], v) & np.isin(E[:, 1], v)
    return v, (E[sel] if sel.any() else E)


def separation(A, ca, B, cb):
    """Minimum mutual reachability between the points A (cores ca) and B (cores cb)."""
    m = np.inf
    for i in range(0, len(A), CHUNK):
        D = _d(A[i:i + CHUNK], B)
        m = min(m, np.maximum(np.maximum(D, ca[i:i + CHUNK, None]), cb[None, :]).min())
    return m


def validity(X, labels):
    """hdbscan.validity.validity_index(X, labels) for metric euclidean; noise (-1) counts in
    the sample size and nowhere else."""
    X = np.asarray(X, dtype=np.float64)
    d = X.shape[1]
    ids = [c for c in range(labels.max() + 1) if (labels == c).any()]
    cd, nodes, sparse = {}, {}, {}
    for c in ids:
        Xc = X[labels == c]
        cd[c] = core(Xc, d)
        E = mst(Xc, cd[c])
        nodes[c], e = internal(E, len(Xc))
        sparse[c] = e[:, 2].max() if len(e) else 0.0
    sep = {c: np.inf for c in ids}
    for a, i in enumerate(ids):
        for j in ids[a + 1:]:
            s = separation(X[labels == i][nodes[i]], cd[i][nodes[i]],
                           X[labels == j][nodes[j]], cd[j][nodes[j]])
            sep[i], sep[j] = min(sep[i], s), min(sep[j], s)
    n = float(len(X))
    return sum((labels == c).sum() / n * (sep[c] - sparse[c]) / max(sep[c], sparse[c]) for c in ids)


def dense(X, labels):
    """hdbscan 0.8's validity_index, transcribed with dense matrices (small data only)."""
    from scipy.spatial.distance import cdist
    X = np.asarray(X, dtype=np.float64)
    d = X.shape[1]
    ids = [c for c in range(labels.max() + 1) if (labels == c).any()]
    cd, nodes, sparse = {}, {}, {}
    for c in ids:
        Xc = X[labels == c]
        D = cdist(Xc, Xc)
        M = D.copy()
        M[M != 0] = (1.0 / M[M != 0]) ** d
        r = M.sum(1) / (len(Xc) - 1)
        cd[c] = np.zeros(len(Xc)) if r.sum() == 0 else r ** (-1.0 / d)
        MR = np.dstack([D, np.tile(cd[c], (len(Xc), 1)), np.tile(cd[c], (len(Xc), 1)).T]).max(-1)
        # mst_linkage_core, then internal_minimum_spanning_tree's parent fix, verbatim
        E = np.zeros((len(Xc) - 1, 3))
        cur, labs, dist = 0, np.arange(len(Xc)), np.inf * np.ones(len(Xc))
        for i in range(1, len(Xc)):
            f = labs != cur
            labs, left = labs[f], dist[f]
            right = MR[cur][labs]
            dist = np.where(left < right, left, right)
            k = np.argmin(dist)
            E[i - 1] = cur, labs[k], dist[k]
            cur = labs[k]
        for i, row in enumerate(E[1:], 1):
            cand = np.intersect1d(np.where(np.isclose(MR[int(row[1])], row[2]))[0], E[:i, :2].astype(int))
            row[0] = cand[cand != row[1]][0]
        nodes[c], e = internal(E, len(Xc))
        sparse[c] = e[:, 2].max()
    n = float(len(X))
    out = 0.0
    for i in ids:
        s = min(np.dstack([cdist(X[labels == i][nodes[i]], X[labels == j][nodes[j]]),
                           np.tile(cd[i][nodes[i]], (len(nodes[j]), 1)).T,
                           np.tile(cd[j][nodes[j]], (len(nodes[i]), 1))]).max(-1).min()
                for j in ids if j != i)
        out += (labels == i).sum() / n * (s - sparse[i]) / max(s, sparse[i])
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for D in (2, 3, 4):
        X = np.vstack([rng.normal(m, 0.3, (300, D)) for m in (0.0, 3.0, 6.0)])
        lab = np.repeat([0, 1, 2], 300)
        lab[rng.choice(len(X), 40, replace=False)] = -1
        shuf = rng.permutation(np.where(lab >= 0, lab, 0))
        for name, l in (("true", lab), ("shuffled", shuf)):
            a, b = validity(X, l), dense(X, l)
            print(f"DBCV_CHECK D={D} {name}: chunked {a:.6f} dense {b:.6f}")
            assert abs(a - b) < 1e-9, "chunked and dense DBCV differ"
        assert validity(X, lab) > 0.5 > validity(X, shuf), "DBCV does not separate true from shuffled labels"
    print("DBCV_SELFCHECK_OK")
