"""Layout of the exported cluster DCDs of a run (``<run folder>/dcd/``).

``analyze_frame_clusters.py`` exports, for every HDBSCAN cluster (ranked by size,
0 = largest) and every replica with frames in it, one DCD of those frames:

    dcd/hdbscan/cluster0042/rep41.dcd

One folder per cluster keeps the trajectories together while retaining replica
identity. The all-pairs RMSD analysis uses frames from every replica in that
folder.
"""

from __future__ import annotations

import re
from pathlib import Path

METHOD_DIR = "hdbscan"
_CLUSTER = re.compile(r"^cluster(\d{4})$")
_REP = re.compile(r"^rep(\d+)\.dcd$")


def cluster_dcd_path(dcd_dir, cluster: int, rep: int) -> Path:
    """Path of the DCD of HDBSCAN cluster ``cluster`` (size rank) in replica ``rep``."""
    if cluster < 0 or cluster > 9999:
        raise ValueError(f"cluster rank {cluster} outside 0-9999")
    return Path(dcd_dir) / METHOD_DIR / f"cluster{cluster:04d}" / f"rep{rep}.dcd"


def cluster_dcds(dcd_dir, cluster: int, reps) -> list[Path]:
    """The DCDs of ``cluster`` in ``reps``; a missing file is an error."""
    paths = [cluster_dcd_path(dcd_dir, cluster, rep) for rep in reps]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"cluster DCDs not found: {missing}")
    return paths


def discover_cluster_dcds(dcd_dir) -> list[tuple[str, int, str, int, str]]:
    """Every exported cluster DCD as ``(path, rep, "HDBSCAN", cluster, name)``, sorted by replica and
    cluster; ``name`` is the path relative to ``dcd_dir``. A file outside the layout (for example a
    DCD of the former flat layout) is an error, so stale exports cannot be mixed in."""
    root = Path(dcd_dir)
    stray = [str(path) for path in root.glob("*.dcd")]
    if stray:
        raise ValueError(f"DCDs outside the {METHOD_DIR}/cluster<NNNN>/rep<N>.dcd layout in {root}: {stray[:3]}")
    items = []
    method_dir = root / METHOD_DIR
    if not method_dir.is_dir():
        return items
    for folder in sorted(method_dir.iterdir()):
        match = _CLUSTER.match(folder.name)
        if not folder.is_dir() or not match:
            raise ValueError(f"unexpected entry in {method_dir}: {folder.name}")
        for path in sorted(folder.iterdir()):
            rep = _REP.match(path.name)
            if not rep:
                raise ValueError(f"unexpected file in {folder}: {path.name}")
            items.append((str(path), int(rep.group(1)), "HDBSCAN", int(match.group(1)),
                          f"{METHOD_DIR}/{folder.name}/{path.name}"))
    items.sort(key=lambda t: (t[1], t[3]))
    return items
