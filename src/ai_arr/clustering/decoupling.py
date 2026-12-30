"""Segmental decoupling of tail clusters: representative clusters and segment coupling.

A situation is an ordered pair of tail segments (low segment A, high segment B):
A well placed relative to the main body while B is dispersed. Every quantity is
the main-body-aligned RMSD of a segment (``mean_body_align_A`` of the pooled
tables of ``compute_cluster_tail_rmsd.py``) over the analyzed clusters of a state.

A cluster is eligible for a situation when
1. A is low: its RMSD of A is within the lowest ``low_quantile`` (20%) of A, and
   A also passes the low-RMSD rule of ``compute_cluster_tail_rmsd.py``
   (tail-aligned < 4 A and main-body-aligned < 10 A, or their sum < 12 A); and
2. B is high: its RMSD of B is above the median of B, and B fails the low-RMSD
   rule (a segment that passes it is not dispersed); and
3. the contrast z(B) - z(A) is at least ``MIN_CONTRAST`` (2.0), where z is the
   log RMSD of a segment standardized over the analyzed clusters (mean 0, sample
   SD 1), so segments of different length and typical anchoring are comparable.

Eligible clusters are ranked by contrast; the highest is the representative. A
situation may have none, and one cluster may represent several situations.
``group_leaders`` takes the highest-ranked clusters of a group of situations (a
figure panel, for example a distal segment low with the proximal segment high).
"""

from __future__ import annotations

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from ai_arr.config import plot_dir
from ai_arr.model_paths import collection_for_target, resolve_run_directory
from ai_arr.residue_modules.segments import SEGMENT_NAMES, STATE_TARGETS

TAIL_A, BODY_A, SUM_A = 4.0, 10.0, 12.0  # the low-RMSD rule of compute_cluster_tail_rmsd.py
LOW_QUANTILE = 0.2
MIN_CONTRAST = 2.0
# Optional explicit analyzed-cluster counts, keyed by run ID. An empty map uses the coverage rule.
ANALYZED_CLUSTER_COUNTS: dict[str, int] = {}


def situation_segments(state: str) -> tuple[str, ...]:
    """Segments compared in a state, in sequence order; the basal middle segment, anchored
    in the N-domain groove in every cluster, is left out."""
    return tuple(s for s in SEGMENT_NAMES[state] if not (state == "basal" and s == "middle"))


def _table(pooled: dict, column: str) -> pd.DataFrame:
    keys = [key for key in pooled if key != "all"]
    return pd.DataFrame({key: pooled[key].set_index("cluster")[column] for key in keys})


def pair_representatives(pooled: dict, pairs, *, low_quantile: float = LOW_QUANTILE,
                         min_contrast: float = MIN_CONTRAST) -> pd.DataFrame:
    """Eligible clusters of each situation in ``pairs`` (``(low, high)`` segment keys), ranked.

    ``pooled`` maps a segment key to its pooled table (``cluster``,
    ``mean_tail_align_A``, ``mean_body_align_A``) over the analyzed clusters;
    ``"all"`` is ignored. One row per situation and eligible cluster: ``low_segment``,
    ``high_segment``, ``rank`` (1 = representative), ``cluster``, ``contrast``, the
    tail- and main-body-aligned RMSDs of the low and the high segment, and ``n_eligible``. A situation without eligible clusters has no rows.
    """
    body, tail = _table(pooled, "mean_body_align_A"), _table(pooled, "mean_tail_align_A")
    if body.isna().any().any() or tail.isna().any().any():
        raise ValueError("segments cover different clusters or lack RMSDs")
    log_body = np.log(body)
    z = (log_body - log_body.mean()) / log_body.std()
    rule = ((tail < TAIL_A) & (body < BODY_A)) | (tail + body < SUM_A)  # the low-RMSD rule, per segment
    rows = []
    for lo, hi in pairs:
        if lo == hi or lo not in body or hi not in body:
            raise ValueError(f"invalid situation ({lo!r}, {hi!r})")
        contrast = z[hi] - z[lo]
        eligible = ((body[lo] <= body[lo].quantile(low_quantile)) & rule[lo]
                    & (body[hi] > body[hi].median()) & ~rule[hi] & (contrast >= min_contrast))
        contrast = contrast[eligible]
        ranked = sorted(contrast.index, key=lambda c: (-contrast[c], c))
        for rank, cluster in enumerate(ranked, start=1):
            rows.append({"low_segment": lo, "high_segment": hi, "rank": rank, "cluster": int(cluster),
                         "contrast": float(contrast[cluster]), "low_tail_A": float(tail.loc[cluster, lo]),
                         "low_body_A": float(body.loc[cluster, lo]), "high_tail_A": float(tail.loc[cluster, hi]),
                         "high_body_A": float(body.loc[cluster, hi]), "n_eligible": len(ranked)})
    return pd.DataFrame(rows, columns=["low_segment", "high_segment", "rank", "cluster", "contrast", "low_tail_A",
                                       "low_body_A", "high_tail_A", "high_body_A", "n_eligible"])


def group_leaders(table: pd.DataFrame, lows, highs, n: int) -> pd.DataFrame:
    """The ``n`` highest-ranked eligible clusters over the situations of ``table`` (rows of
    ``pair_representatives``) whose low segment is in ``lows`` and high segment in ``highs``,
    ordered by each cluster's largest contrast over those situations (ties: the lower cluster
    rank). Returns their rows, with ``order`` (1 = first). The first cluster is always the
    representative of the situation with the largest contrast; fewer than ``n`` eligible
    clusters is an error."""
    part = table[table.low_segment.isin(list(lows)) & table.high_segment.isin(list(highs))]
    best = part.groupby("cluster").contrast.max()
    ranked = sorted(best.index, key=lambda c: (-best[c], c))
    if len(ranked) < n:
        raise ValueError(f"{len(ranked)} eligible clusters for lows {tuple(lows)} and highs {tuple(highs)}, "
                         f"{n} needed")
    order = {int(c): k for k, c in enumerate(ranked[:n], start=1)}
    chosen = part[part.cluster.isin(order)].assign(order=lambda t: t.cluster.map(order))
    return chosen.sort_values(["order", "low_segment", "high_segment"], kind="stable").reset_index(drop=True)


def analyzed_count(run) -> int:
    """Number of largest HDBSCAN clusters the figures analyze (``analyzed_cluster_count``: covering
    more than 30% of the clustered frames, rounded up to a multiple of 5), from the run's cluster
    statistics (``cluster_stats/<prefix>_hdbscan_cluster_statistics.csv``), or the count set by
    decision in ``ANALYZED_CLUSTER_COUNTS``. Accepts a run record or a run folder."""
    from ai_arr.clustering.statistics import (ANALYZED_CLUSTER_COVERAGE, ANALYZED_CLUSTER_ROUNDING,
                                              analyzed_cluster_count, read_hdbscan_cluster_statistics)

    folder = run if isinstance(run, Path) else run.folder
    stats = read_hdbscan_cluster_statistics(folder).sort_index().to_dict(orient="records")
    count = analyzed_cluster_count(stats, ANALYZED_CLUSTER_COVERAGE, round_up_to=ANALYZED_CLUSTER_ROUNDING)
    run_id = folder.name.removeprefix("protein_tae_") if isinstance(run, Path) else run.run_id
    decided = ANALYZED_CLUSTER_COUNTS.get(run_id)
    if decided is not None:
        if not count <= decided <= len(stats):
            raise ValueError(f"{folder}: decided count {decided} outside {count}-{len(stats)}")
        return decided
    return count


PAIRS = "all"  # the RMSD definition of the figures (the user, October 11, 2026)


def run_pooled(run, segment_names, *, method: str = "hdbscan", all_clusters: bool = False,
               pairs: str = PAIRS) -> dict:
    """Per-segment intra-cluster RMSD tables of a run (``rmsd/`` of its folder), restricted to the
    analyzed largest clusters (``analyzed_count``) unless ``all_clusters``. The run exports every
    cluster, so the restriction keeps the populations of the figures' rules (quantiles, medians,
    z-scores, and the special-cluster rules) at the analyzed clusters; a table missing an analyzed
    cluster is an error.

    ``pairs="all"`` (the figures): the mean RMSD over all pairs of a cluster's frames from all
    replicas (``scripts/residue_token/compute_cluster_tail_rmsd_all_pairs.py``), with
    ``se_*`` the standard error of that mean, the standard deviation over the pairs divided by the
    square root of the number of pairs (a rough comparison between clusters; the user, October 11,
    2026). ``pairs="within"``: the mean over pairs of frames within each replica, pooled over the
    replicas (``compute_cluster_tail_rmsd.py``; the definition before October 11, 2026, kept for the
    comparison check). Both give ``cluster``, ``mean_tail_align_A``, ``se_tail_align_A``,
    ``mean_body_align_A``, ``se_body_align_A``, and ``n_replicas``."""
    if pairs not in ("all", "within"):
        raise ValueError(f"pairs must be 'all' or 'within', not {pairs!r}")
    folder = run if isinstance(run, Path) else run.folder
    prefix = folder.name if isinstance(run, Path) else run.prefix
    stem = f"{prefix}_compute_cluster_tail_rmsd"
    count = None if all_clusters else analyzed_count(run)
    pooled = {}
    for key in segment_names:
        suffix = "all_pairs" if pairs == "all" else "pooled"
        path = folder / "rmsd" / f"{stem}_{key}_{method}_{suffix}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"no {pairs}-pairs RMSD table for segment {key!r}: {path}")
        table = pd.read_csv(path)
        if pairs == "all":
            root = table.pairs ** 0.5
            table = table.assign(se_tail_align_A=table.sd_tail_align_A / root,
                                 se_body_align_A=table.sd_body_align_A / root)
        if count is not None:
            table = table[table.cluster < count].reset_index(drop=True)
            if sorted(table.cluster) != list(range(count)):
                raise ValueError(f"{path.name}: the {count} analyzed clusters are not all present")
        pooled[key] = table
    return pooled


def rank_segments_main(state: str, default_run_id: str, argv=None) -> None:
    """Run the state-specific numerical ranking using a run folder or the reference run."""
    parser = argparse.ArgumentParser(description=f"Rank decoupled tail clusters in the {state} state")
    parser.add_argument("run_folder", type=Path, nargs="?", help="Run folder with cluster statistics and all-pairs RMSDs")
    parser.add_argument("--output", type=Path, help="Write full-precision rankings to this CSV")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    target = STATE_TARGETS[state]
    folder = args.run_folder
    if folder is None:
        prefix = f"protein_tae_{default_run_id}"
        folder = resolve_run_directory(prefix, target, plot_root=root / plot_dir, existing_only=True)
        if folder is None:
            parser.error(f"Reference run {prefix} not found. Pass its run folder explicitly.")
    segments = situation_segments(state)
    pairs = list(permutations(segments, 2))
    table = pair_representatives(run_pooled(folder, segments), pairs)
    output = args.output or root / "docs" / collection_for_target(target) / "data" / "decoupled_clusters.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False, float_format=None if args.output else "%.3f")
    for low, high in pairs:
        rows = table[(table.low_segment == low) & (table.high_segment == high)].head(2)
        picks = ", ".join(f"{r.cluster} ({r.contrast:.2f}; low {r.low_body_A:.1f}, high {r.high_body_A:.1f} A)"
                          for r in rows.itertuples()) or "none"
        print(f"low {low}, high {high}: {picks}")


def segment_coupling(pooled: dict, *, low_quantile: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coupling of the segments' placement relative to the main body across clusters.

    ``pooled`` as in ``pair_representatives`` (``"all"`` ignored). Returns the Spearman
    correlation matrix of the main-body-aligned RMSDs between segments, and the
    cross-placement table: for row segment ``lo`` and column segment ``hi``, the
    share of the clusters in the lowest ``low_quantile`` of ``lo`` whose ``hi`` RMSD
    is above the median of ``hi`` (diagonal 0). Clusters without frame pairs in the
    RMSD replicas (no RMSD in any segment) are left out; a cluster with RMSDs in only
    some segments is an error.
    """
    keys = [key for key in pooled if key != "all"]
    body = pd.DataFrame({key: pooled[key].set_index("cluster")["mean_body_align_A"] for key in keys})
    missing = body.isna()
    if (missing.any(axis=1) & ~missing.all(axis=1)).any():
        raise ValueError("segments cover different clusters")
    body = body[~missing.all(axis=1)]
    low = body <= body.quantile(low_quantile)
    high = body > body.median()
    cross = pd.DataFrame({hi: {lo: float((low[lo] & high[hi]).sum() / low[lo].sum()) for lo in keys}
                          for hi in keys}).loc[keys, keys]
    return body.corr(method="spearman"), cross
