"""Build the conventional seeded clusters c1-c3 of the earlier Figure 1 from the deposited inputs.

Run from the repository root. Two steps (``ai_arr.conf_analysis.seeded_clusters``):

``python scripts/conventional/build_seeded_clusters.py replicas --replicas 46-49 --export-replicas 46``
    For each listed replica (``all`` for 0-199): the seed distances and frames, the alignment on the
    stable main body, and the expansion of each cluster in the ``statistics`` and ``clean`` variants
    (``--variants``); for the ``--export-replicas``, also the aligned trajectory and the cluster DCDs
    of the clean variant. About 10 s per replica on an Apple M-series
    core (most of it the alignment) and 0.8 GB of memory per worker process (``--workers``).

``python scripts/conventional/build_seeded_clusters.py distributions``
    From the results of all 200 replicas: the seed index files and the block distributions of the
    seeds and of the expanded clusters of ``--variant`` (default ``clean``, which Figure 1 uses since
    October 17, 2026; ``statistics`` for the earlier figure); a missing replica is an error.

Outputs are written below ``--out-dir`` (default ``OUTPUT_DIR/seeded_clusters`` of
``ai_arr.conf_analysis.conventional``) in the layout of the deposited ``clustering_results`` folder:
``<pair>_dist/``, ``seeds/``, ``aligned_traj/`` (``.rmsf`` of every replica, ``.dcd`` of the exported
ones), ``replica_index/`` (statistics), ``replica_index_clean/``, ``expansion_log/``, the
``*_15A.index`` and ``*_15A_acc[_normalized].csv`` files, and
``v2rpp_arr2dp_hmr_rep<r>_wrapped_cluster<n>p.dcd``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from ai_arr.conf_analysis.conventional import REPLICAS
from ai_arr.conf_analysis.seeded_clusters import (SEEDED_DIR, VARIANTS, process_replica, replica_index_file,
                                                  rmsf_file, seed_file, write_distributions)


def parse_replicas(text: str) -> list[int]:
    """``all`` or a comma-separated list of replicas and ranges (``46-49,52``)."""
    if text == "all":
        return list(REPLICAS)
    replicas = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        replicas += list(range(int(first), int(last or first) + 1))
    outside = [r for r in replicas if r not in REPLICAS]
    if outside or len(set(replicas)) != len(replicas):
        raise argparse.ArgumentTypeError(f"replicas must be distinct and within 0-{REPLICAS.stop - 1}: {text}")
    return replicas


def _done(out_dir: Path, replica: int, variants, export: bool) -> bool:
    files = [seed_file(out_dir, replica), rmsf_file(out_dir, replica)]
    files += [replica_index_file(out_dir, replica, v) for v in variants]
    return not export and all(path.is_file() for path in files)


def _run(replica: int, out_dir: Path, variants, export_replicas) -> dict:
    return process_replica(replica, out_dir=out_dir, variants=variants, export=replica in export_replicas)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=SEEDED_DIR)
    steps = parser.add_subparsers(dest="step", required=True)
    rep = steps.add_parser("replicas", help="seeds, alignment, and expansion of each replica")
    rep.add_argument("--replicas", type=parse_replicas, required=True, help="'all' or for example 46-49,52")
    rep.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    rep.add_argument("--export-replicas", type=parse_replicas, default=[],
                     help="replicas whose aligned trajectory and clean cluster DCDs are written")
    rep.add_argument("--workers", type=int, default=1, help="replicas processed at the same time")
    rep.add_argument("--skip-existing", action="store_true",
                     help="skip replicas whose seed, RMSF, and index files of all variants exist (not exported ones)")
    dist = steps.add_parser("distributions", help="index files and block distributions over all 200 replicas")
    dist.add_argument("--variant", choices=VARIANTS, default="clean",
                      help="expansion variant whose clusters are counted (default: %(default)s)")
    args = parser.parse_args()

    if args.step == "distributions":
        for path in write_distributions(args.out_dir, variant=args.variant):
            print(f"wrote {path}")
        return

    if args.workers < 1:
        parser.error("--workers must be at least 1")
    missing = sorted(set(args.export_replicas) - set(args.replicas))
    if missing:
        parser.error(f"export replicas {missing} are not among --replicas")
    if args.export_replicas and "clean" not in args.variants:
        parser.error("the cluster DCDs are made from the clean variant; include it in --variants")
    replicas = [r for r in args.replicas
                if not (args.skip_existing and _done(args.out_dir, r, args.variants, r in args.export_replicas))]
    print(f"{len(replicas)} replicas to process ({len(args.replicas) - len(replicas)} skipped), "
          f"{args.workers} worker(s), output {args.out_dir}", flush=True)
    run = partial(_run, out_dir=args.out_dir, variants=args.variants, export_replicas=set(args.export_replicas))
    if args.workers == 1:
        for replica in replicas:
            print(json.dumps(run(replica)), flush=True)
        return
    # VMD in forked workers crashes on Linux; spawn, as on macOS
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for summary in pool.map(run, replicas):
            print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
