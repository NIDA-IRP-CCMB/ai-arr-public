"""Cluster saved frame embeddings with UMAP, HDBSCAN, and KMeans."""

import logging
import os
import time
from pathlib import Path

import pandas as pd

import ai_arr.config as config
from ai_arr.clustering.artifacts import save_cluster_assignments
from ai_arr.clustering.boundary_expansion import (
    expansion_metadata,
    mark_boundary_expansion_finalized,
    require_grid_selection_policy,
)
from ai_arr.clustering.distributed import (
    boundary_expansion_state,
    carried_into_grid_extension,
    distributed_scan_plan,
    finalize_distributed_scan,
    load_distributed_candidate,
    prepare_distributed_boundary_expansion,
    prepare_distributed_scan,
    prune_distributed_candidates,
    recover_distributed_candidate,
    run_distributed_shard,
)
from ai_arr.clustering.diagnostic_archive import (
    SCAN_STAGE,
    archive_completed_clustering,
    preserve_archives_for_rescan,
    retire_stale_stability_selection,
)
from ai_arr.clustering.metrics import (
    DEFAULT_SELECTION_POLICY,
    SELECTION_POLICIES,
    activate_selection_policy,
)
from ai_arr.clustering.preprocessing import normalize_frame_embeddings
from ai_arr.clustering.search import compute_kmeans, umap_clustering
from ai_arr.clustering.stability import (
    STABILITY_DIRECTORY_NAME,
    complete_stability_selection,
    prepare_stability_selection,
    require_consistent_walker_mapping,
    reset_stability_selection,
    run_pending_stability_shards,
    run_stability_selection,
    stability_selection_state,
)
from ai_arr.clustering.timing import ClusteringTimingCollector, timing_record
from ai_arr.config import dynamic_config
from ai_arr.config import seed as config_seed
from ai_arr.utils.utils_io import check_move_files, parse_common_args, set_path
from ai_arr.utils.utils_logging import setup_logging
from ai_arr.utils.utils_tae import load_embeddings_from_csv


STABILITY_STAGES = (
    "stability-plan",
    "stability",
    "stability-prepare",
    "stability-shard",
    "stability-finalize",
)
SHARDED_STAGES = ("scan", "stability-shard")


def add_clustering_array_arguments(parser):
    parser.add_argument(
        "--no-exchange-history",
        dest="map_walkers",
        action="store_false",
        help=(
            "export assignments by sorted replica and frame without reading "
            "exchange histories. Leave the unsorted_traj (walker ID) column blank"
        ),
    )
    parser.add_argument(
        "--clustering-array-stage",
        choices=(
            "plan",
            "boundary-plan",
            "prepare",
            "scan",
            "expand",
            "finalize",
            "archive",
            *STABILITY_STAGES,
        ),
        default=None,
        help=(
            "internal Biowulf array stage; omit for the ordinary local workflow. "
            "The stability stages add repeated-seed robust selection to a "
            "completed run without modifying its broad-scan outputs: "
            "stability runs it locally; stability-prepare, stability-shard, "
            "and stability-finalize are its Biowulf array stages"
        ),
    )
    parser.add_argument(
        "--clustering-policy",
        choices=tuple(SELECTION_POLICIES),
        default=DEFAULT_SELECTION_POLICY.name,
        help=(
            "selection policy that fixes the clustering resolution: floors "
            "(default; no cluster-count limit, HDBSCAN min_cluster_size >= 30 "
            "and min_samples >= 25) or cluster-cap (at most 1,250 clusters, "
            "boundary expansion down to 5, and the earlier grid template). "
            "A new search records the policy in the run grid, and every later "
            "stage must pass the same policy"
        ),
    )
    parser.add_argument(
        "--clustering-shard-index",
        type=int,
        default=None,
        help=(
            "zero-based shard for --clustering-array-stage scan (UMAP group) "
            "or stability-shard (seed and UMAP group)"
        ),
    )
    parser.add_argument(
        "--clustering-round",
        type=int,
        choices=range(6),
        default=0,
        help="internal search round (initial round 0 or expansion rounds 1-5)",
    )
    parser.add_argument(
        "--extend-clustering-grid",
        action="store_true",
        help=(
            "start a new search from the current parameter-grid template while "
            "keeping every existing full-parameter result: completed rows are "
            "reused, incomplete rows in the new grid are rescored, and rows "
            "outside it are kept; valid only for the plan and prepare stages"
        ),
    )
    parser.add_argument(
        "--recover-missing-clustering-candidate",
        action="store_true",
        help=(
            "explicitly rebuild completed array results from their shards and "
            "recover an exact winner; valid only for the finalize stage"
        ),
    )


def _validate_worker_budget(worker_count):
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocated is None:
        return
    try:
        allocated_count = int(allocated)
    except ValueError as error:
        raise ValueError(f"Invalid SLURM_CPUS_PER_TASK value: {allocated}") from error
    if worker_count > allocated_count:
        raise ValueError(
            f"--clustering-workers={worker_count} exceeds the Slurm allocation "
            f"of {allocated_count} CPUs"
        )


def _load_normalized_embeddings(embedding_filename, timing):
    start = time.perf_counter()
    frame_embeddings, metadata = load_embeddings_from_csv(embedding_filename)
    timing.add(timing_record(
        "load_frame_embeddings",
        time.perf_counter() - start,
        task="input",
    ))

    # L2-normalize latent embeddings so clustering reflects directional
    # (cosine) similarity rather than raw vector magnitude, which is not
    # meaningful in a reconstruction-trained autoencoder.
    start = time.perf_counter()
    frame_embeddings = normalize_frame_embeddings(frame_embeddings, metadata)
    timing.add(timing_record(
        "normalize_frame_embeddings",
        time.perf_counter() - start,
        task="preprocessing",
    ))
    return frame_embeddings, metadata


def _run_final_clustering(
        args,
        model_path_prefix,
        frame_embeddings,
        metadata,
        timing,
        retained_candidate=None,
):
    start = time.perf_counter()
    hdb_labels, umap_embeddings, _score, _modified_score, _dbcv, n_clusters = (
        umap_clustering(
            frame_embeddings,
            metadata,
            model_path_prefix,
            apply_pca=False,
            re_scan=args.re_scan,
            seed=config_seed,
            clustering_workers=args.clustering_workers,
            timing=timing,
            retained_candidate=retained_candidate,
        )
    )
    timing.add(timing_record(
        "umap_hdbscan_stage",
        time.perf_counter() - start,
        task="stage",
    ))

    start = time.perf_counter()
    kmeans_labels, _kmeans_score = compute_kmeans(
        umap_embeddings,
        n_clusters=n_clusters,
        random_state=config_seed,
        clustering_workers=args.clustering_workers,
        timing=timing,
    )
    timing.add(timing_record(
        "kmeans_stage",
        time.perf_counter() - start,
        task="stage",
    ))

    start = time.perf_counter()
    save_cluster_assignments(
        umap_embeddings,
        {"HDBSCAN": hdb_labels, "KMeans": kmeans_labels},
        metadata,
        model_path_prefix,
        args.target,
        map_walkers=args.map_walkers,
    )
    timing.add(timing_record(
        "save_cluster_assignments",
        time.perf_counter() - start,
        task="output",
    ))


def main():
    job_name = "cluster_frame_embedding"
    args = parse_common_args(
        job_name,
        configure_parser=add_clustering_array_arguments,
    )
    recover_missing_candidate = getattr(
        args,
        "recover_missing_clustering_candidate",
        False,
    )
    if (
            recover_missing_candidate
            and args.clustering_array_stage != "finalize"
    ):
        raise ValueError(
            "--recover-missing-clustering-candidate requires "
            "--clustering-array-stage finalize"
        )
    extend_grid = getattr(args, "extend_clustering_grid", False)
    if extend_grid:
        if args.re_scan:
            raise ValueError("--extend-clustering-grid cannot be combined with --re_scan")
        if args.clustering_array_stage not in ("plan", "prepare"):
            raise ValueError(
                "--extend-clustering-grid requires --clustering-array-stage plan "
                "or prepare"
            )
    if args.model_prefix is None:
        raise ValueError("--model_prefix is required")
    if args.re_scan and args.clustering_array_stage in STABILITY_STAGES:
        raise ValueError("--re_scan cannot be combined with a stability stage")
    model_path_prefix = set_path(args)
    # Check before replacing scan state or reusing a completed selection. Array
    # workers that only score candidates do not need to open either table.
    if args.clustering_array_stage in (
        None, "boundary-plan", "prepare", "finalize", "stability", "stability-plan",
        "stability-prepare", "stability-finalize",
    ):
        require_consistent_walker_mapping(model_path_prefix, map_walkers=args.map_walkers)
    embedding_filename = f"{model_path_prefix}_frame_embeddings.csv.gz"
    policy_name = getattr(args, "clustering_policy", DEFAULT_SELECTION_POLICY.name)
    activate_selection_policy(policy_name)
    starts_new_search = (
        (args.re_scan or extend_grid)
        and args.clustering_array_stage in (None, "plan", "prepare")
    )
    if not starts_new_search:
        require_grid_selection_policy(
            f"{model_path_prefix}_umap_hdbscan_full_params.json",
            policy_name,
        )

    if args.re_scan and args.clustering_array_stage in (None, "prepare"):
        # Robust selection is derived from the scan being replaced; archives of
        # the replaced scan are kept under a dated name instead of merged into.
        reset_stability_selection(model_path_prefix)
        preserve_archives_for_rescan(model_path_prefix)
    elif extend_grid and args.clustering_array_stage == "prepare":
        # An extension keeps every scanned row, so the robust selection stays until
        # finalization shows whether its ten-seed shortlist changed
        # (retire_stale_stability_selection); only the scan archive is renamed.
        preserve_archives_for_rescan(model_path_prefix, stages=(SCAN_STAGE,))

    if args.clustering_array_stage == "plan":
        shard_count, run_dir, hdbscan_combinations = distributed_scan_plan(
            model_path_prefix,
            re_scan=args.re_scan,
            extend_grid=extend_grid,
        )
        print(f"{shard_count}\t{run_dir}\t{hdbscan_combinations}")
        return
    if args.clustering_array_stage == "boundary-plan":
        print(boundary_expansion_state(model_path_prefix))
        return
    if args.clustering_array_stage == "archive":
        # Inside a Slurm job, that job's own output and resource samples are
        # still being written and stay loose until a later archive call.
        for result in archive_completed_clustering(
                model_path_prefix,
                live_job_id=os.environ.get("SLURM_JOB_ID"),
        ):
            print(
                f"{result.stage}\t{result.archive_path}\t{result.file_count}\t"
                f"{result.uncompressed_bytes}\t{result.archived_new_files}"
            )
        return
    if args.clustering_array_stage == "stability-plan":
        frame_embeddings, _metadata = load_embeddings_from_csv(embedding_filename)
        print(stability_selection_state(
            model_path_prefix,
            embedding_filename,
            len(frame_embeddings),
        ))
        return
    if args.clustering_array_stage == "stability-prepare":
        frame_embeddings, _metadata = load_embeddings_from_csv(embedding_filename)
        n_points = len(frame_embeddings)
        if stability_selection_state(
                model_path_prefix,
                embedding_filename,
                n_points,
        ) == "complete":
            print("complete")
            return
        plan = prepare_stability_selection(model_path_prefix, embedding_filename, n_points)
        pending = ",".join(str(index) for index in plan.pending_indices)
        print(f"{plan.shard_count}\t{plan.max_shard_configurations}\t{pending}")
        return

    _validate_worker_budget(args.clustering_workers)

    stage_tag = job_name
    if args.clustering_array_stage is not None:
        stage_tag = f"{job_name}_{args.clustering_array_stage}"
    if args.clustering_array_stage in SHARDED_STAGES:
        if args.clustering_shard_index is None or args.clustering_shard_index < 0:
            raise ValueError(
                f"{args.clustering_array_stage} stage requires a non-negative "
                "--clustering-shard-index"
            )
        stage_tag = f"{stage_tag}_{args.clustering_shard_index:03d}"

    log_path = os.path.join(config.plot_dir, f"{config.model_prefix}_{stage_tag}.log")
    # A distributed --re_scan removes accumulated results and snapshots the
    # current tracked analysis/template_umap_hdbscan_full_params.json. A new
    # distributed run also snapshots that template. Without --re_scan, a saved
    # best-parameter file is reused; if the best file is absent, accumulated
    # results resume with their run-specific grid JSON.
    # A distributed --extend-clustering-grid also snapshots the template but
    # keeps the accumulated results, evaluating only missing or incomplete
    # combinations of the new grid. In the ordinary local workflow, extend a
    # scan by keeping the full-results CSV, adding values to its adjacent
    # parameter-grid JSON, and removing the best-parameters CSV.
    # A resumed best-parameter reconstruction gets a distinct log file.
    if (
            args.clustering_array_stage is None
            and not args.re_scan
            and Path(log_path).exists()
    ):
        log_path = os.path.join(
            config.plot_dir,
            f"{config.model_prefix}_{job_name}_best.log",
        )
    setup_logging(log_path)

    timing_detail_path = None
    if getattr(args, "clustering_timing_details", False):
        if args.clustering_array_stage == "scan":
            array_directory = (
                "clustering_array"
                if args.clustering_round == 0
                else f"clustering_array_round_{args.clustering_round}"
            )
            timing_detail_path = os.path.join(
                config.plot_dir,
                array_directory,
                f"shard_{args.clustering_shard_index:03d}",
                "timings.csv",
            )
        elif args.clustering_array_stage == "stability":
            timing_detail_path = os.path.join(
                config.plot_dir,
                STABILITY_DIRECTORY_NAME,
                "timings.csv",
            )
        elif args.clustering_array_stage == "stability-shard":
            timing_detail_path = os.path.join(
                config.plot_dir,
                STABILITY_DIRECTORY_NAME,
                f"shard_{args.clustering_shard_index:03d}",
                "timings.csv",
            )
        elif args.clustering_array_stage == "stability-finalize":
            timing_detail_path = os.path.join(
                config.plot_dir,
                STABILITY_DIRECTORY_NAME,
                "finalize_timings.csv",
            )
        elif args.clustering_array_stage is not None:
            array_directory = (
                "clustering_array"
                if args.clustering_round == 0
                else f"clustering_array_round_{args.clustering_round}"
            )
            timing_detail_path = os.path.join(
                config.plot_dir,
                array_directory,
                f"{args.clustering_array_stage}_timings.csv",
            )
        else:
            timing_detail_path = f"{model_path_prefix}_clustering_timings.csv"
    timing = ClusteringTimingCollector(
        detail_path=timing_detail_path,
        worker_count=args.clustering_workers,
    )

    dynamic_config.real_target = args.target

    if args.clustering_array_stage == "prepare":
        check_move_files(model_path_prefix)
    frame_embeddings, metadata = _load_normalized_embeddings(
        embedding_filename,
        timing,
    )

    if args.clustering_array_stage == "prepare":
        start = time.perf_counter()
        manifest = prepare_distributed_scan(
            model_path_prefix,
            embedding_filename,
            len(frame_embeddings),
            re_scan=args.re_scan,
            extend_grid=extend_grid,
            round_index=args.clustering_round,
        )
        timing.add(timing_record(
            "prepare_clustering_array",
            time.perf_counter() - start,
            task="array",
            shard_count=len(manifest["shards"]),
        ))
        timing.finalize()
        return

    if args.clustering_array_stage == "stability":
        run_stability_selection(
            model_path_prefix,
            embedding_filename,
            frame_embeddings,
            metadata,
            args.target,
            clustering_workers=args.clustering_workers,
            map_walkers=args.map_walkers,
            timing=timing,
        )
        timing.finalize()
        # As in the ordinary local workflow, archive after closing the log.
        logging.shutdown()
        archive_completed_clustering(model_path_prefix)
        return

    if args.clustering_array_stage == "stability-shard":
        run_pending_stability_shards(
            model_path_prefix,
            embedding_filename,
            frame_embeddings,
            shard_indices=(args.clustering_shard_index,),
            n_workers=1,
            hdbscan_workers=args.clustering_workers,
            timing=timing,
        )
        timing.finalize()
        return

    if args.clustering_array_stage == "stability-finalize":
        complete_stability_selection(
            model_path_prefix,
            embedding_filename,
            frame_embeddings,
            metadata,
            args.target,
            clustering_workers=args.clustering_workers,
            map_walkers=args.map_walkers,
            timing=timing,
        )
        timing.finalize()
        return

    if args.clustering_array_stage == "scan":
        run_distributed_shard(
            model_path_prefix,
            embedding_filename,
            frame_embeddings,
            args.clustering_shard_index,
            seed=config_seed,
            n_workers=args.clustering_workers,
            timing=timing,
            round_index=args.clustering_round,
        )
        timing.finalize()
        return

    if args.clustering_array_stage == "expand":
        start = time.perf_counter()
        expansion = prepare_distributed_boundary_expansion(
            model_path_prefix,
            embedding_filename,
            len(frame_embeddings),
        )
        timing.add(timing_record(
            "prepare_boundary_expansion",
            time.perf_counter() - start,
            task="array",
        ))
        timing.finalize()
        if expansion is None:
            raise RuntimeError("Boundary-expansion planning returned no action")
        if expansion.action == "scan":
            print(
                f"scan\t{expansion.round_index}\t"
                f"{len(expansion.manifest['shards'])}\t"
                f"{expansion.hdbscan_combinations}\t"
                f"{','.join(str(index) for index in expansion.shard_indices)}"
            )
        else:
            print(f"{expansion.action}\t{expansion.round_index}")
        return

    retained_candidate = None
    if args.clustering_array_stage == "finalize":
        start = time.perf_counter()
        grid_path = f"{model_path_prefix}_umap_hdbscan_full_params.json"
        boundary_metadata = expansion_metadata(grid_path)
        terminal_expansion = (
            boundary_metadata is not None
            and boundary_metadata.get("status") in ("exhausted", "capped")
        )
        no_change_round = (
            args.clustering_round == 0
            and boundary_metadata is not None
            and not boundary_metadata.get("changes")
        )
        if not terminal_expansion and not no_change_round:
            finalize_distributed_scan(
                model_path_prefix,
                embedding_filename,
                len(frame_embeddings),
                round_index=args.clustering_round,
            )
        elif terminal_expansion:
            logging.info(
                "Boundary expansion is terminal; reusing persisted scan results"
            )
        timing.add(timing_record(
            "merge_clustering_array",
            time.perf_counter() - start,
            task="array",
        ))
        best_path = f"{model_path_prefix}_umap_hdbscan_best_params.csv"
        if not recover_missing_candidate:
            best_row = pd.read_csv(best_path).iloc[0]
            retained_candidate = load_distributed_candidate(
                model_path_prefix,
                best_row,
                n_points=len(frame_embeddings),
            )
            if retained_candidate is None:
                if not carried_into_grid_extension(
                        model_path_prefix,
                        best_row,
                        n_points=len(frame_embeddings),
                ):
                    raise RuntimeError(
                        "The selected distributed-scan row has no retained exact "
                        "UMAP/HDBSCAN candidate. Start a replacement scan with "
                        "--re_scan, or explicitly recover a legacy completed scan "
                        "with --recover-missing-clustering-candidate."
                    )
                # Its shard reused the row without recomputing its arrays.
                logging.info(
                    "The selected row was carried over from the scan before the "
                    "grid extension; reevaluating its UMAP group"
                )
        if retained_candidate is None:
            retained_candidate = recover_distributed_candidate(
                model_path_prefix,
                embedding_filename,
                frame_embeddings,
                seed=config_seed,
                n_workers=args.clustering_workers,
                timing=timing,
            )
        best_row = pd.read_csv(best_path).iloc[0]
        prune_distributed_candidates(
            model_path_prefix,
            best_row=best_row,
            n_points=len(frame_embeddings),
        )
        args.re_scan = False

    _run_final_clustering(
        args,
        model_path_prefix,
        frame_embeddings,
        metadata,
        timing,
        retained_candidate=retained_candidate,
    )
    if args.clustering_array_stage == "finalize":
        prune_distributed_candidates(model_path_prefix)
    timing.finalize()
    mark_boundary_expansion_finalized(
        f"{model_path_prefix}_umap_hdbscan_full_params.json"
    )
    follows = retire_stale_stability_selection(model_path_prefix, n_points=len(frame_embeddings))
    if follows is not None:
        logging.info("Robust selection %s", "kept: its shortlist is unchanged" if follows
                     else "removed: the scan changed its shortlist; run the ten-seed stage again")
    if args.clustering_array_stage is None:
        logging.shutdown()
        archive_completed_clustering(model_path_prefix)


if __name__ == "__main__":
    main()
