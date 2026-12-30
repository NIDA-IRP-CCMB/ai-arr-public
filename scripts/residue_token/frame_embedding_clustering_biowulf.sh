#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  ./scripts/residue_token/frame_embedding_clustering_biowulf.sh \
      MODEL_PREFIX TARGET EMBEDDING_MODEL_INDEX TRAJ_START TRAJ_END EXCLUSION

Submit frame-embedding generation, a sharded UMAP/HDBSCAN scan, and final
selection/KMeans as one dependency-linked Biowulf Slurm workflow. When a stage
completes, its working directories, logs, Slurm output, resource samples, and
timings are moved into one checksum-manifested archive per stage
(<model>_clustering_scan.tar.gz or <model>_clustering_stability.tar.gz). The
final job of a stage archives on its own node, and this wrapper archives any
completed stage directly on the interactive node; no archive job is queued.
With CLUSTER_STABILITY=1, submit only repeated-seed robust selection for a
model whose broad clustering is already complete: one array task per pending
seed/UMAP-group shard, whose HDBSCAN configurations run in parallel, and a
dependent selection/KMeans job. These jobs
read the broad-scan outputs and write separate clustering_stability/,
*_stability_*, and *_robust_* artifacts; they do not modify the broad scan or
its assignments.
Detailed clustering timings and one-minute Slurm CPU/memory samples are always
enabled for every computational stage.

Example:
  ./scripts/residue_token/frame_embedding_clustering_biowulf.sh \
      protein_tae_20260916_125635 v2rpp_arr2dp_hmr 0 37 46 1000

Optional environment variables:
  CLUSTER_POLICY=floors            Selection policy: floors (default; no cluster-count
                                   limit, min_cluster_size >= 30, min_samples >= 25) or
                                   cluster-cap (at most 1,250 clusters, expansion down
                                   to 5, earlier grid template). A new search records
                                   it; every later submission for the run must match
  CLUSTER_RESCAN=1                 Replace scan state from the current template (default: 0)
  CLUSTER_NO_EXCHANGE_HISTORY=1    Leave walker IDs blank in both assignment tables
                                   without reading exchange histories (default: 0)
  CLUSTER_EXTEND_GRID=1            Search the current template while keeping every
                                   existing full-parameter result; only missing or
                                   incomplete combinations are scanned, and robust
                                   selection is reset (default: 0)
  CLUSTER_RECOVER_MISSING_CANDIDATE=1
                                   Recover a completed legacy scan from its array shards
  CLUSTER_OVERWRITE_FRAME_EMBEDDINGS=1
                                   Regenerate frame embeddings (default: 0)
  CLUSTER_EMBEDDING_CPUS=8         CPUs for embedding/preparation (default: 8)
  CLUSTER_EMBEDDING_MEM=32G        Memory for embedding/preparation (default: 32G)
  CLUSTER_EMBEDDING_TIME=12:00:00  Embedding/preparation time (default: 12:00:00)
  CLUSTER_ARRAY_CONSTRAINT=e9454   Biowulf CPU feature (default: e9454)
  CLUSTER_ARRAY_CPUS=N             CPUs per UMAP group (default: worker count; max: 16)
  CLUSTER_ARRAY_WORKERS=N          HDBSCAN workers (default: min(grid count, 16); max: 16)
  CLUSTER_ARRAY_MEM=SIZE           Memory per group (default: max(8G, 3G per worker))
  CLUSTER_ARRAY_TIME=5-00:00:00    Time per UMAP group (default: 5 days)
  CLUSTER_MAX_RUNNING=N            Optional concurrent-array-task limit (default: none)
  CLUSTER_COORDINATOR_CPUS=4       CPUs for expansion preparation (default: 4)
  CLUSTER_COORDINATOR_MEM=16G      Memory for expansion preparation (default: 16G)
  CLUSTER_COORDINATOR_TIME=04:00:00 Expansion coordinator time (default: 4 hours)
  CLUSTER_FINAL_CPUS=16            CPUs for selection/KMeans (default: 16)
  CLUSTER_FINAL_WORKERS=16         Python workers for selection/KMeans (default: 16)
  CLUSTER_FINAL_MEM=32G            Memory for selection/KMeans (default: 32G)
  CLUSTER_FINAL_TIME=2-00:00:00    Finalization time (default: 2 days)
  CLUSTER_STABILITY=1              Submit only robust selection for a completed run (default: 0)
  CLUSTER_STABILITY_SHARD_WORKERS=N HDBSCAN workers per seed/UMAP-group task
                                   (default: configurations per shard, at most 3)
  CLUSTER_STABILITY_SHARD_CPUS=N   CPUs per seed/UMAP-group task (default: workers)
  CLUSTER_STABILITY_SHARD_MEM=SIZE Memory per task (default: max(8G, 3G per worker))
  CLUSTER_STABILITY_SHARD_TIME=04:00:00
                                   Time per seed/UMAP-group array task (default: 4 hours)
  CLUSTER_STABILITY_FINAL_CPUS=16  CPUs for robust selection/KMeans (default: 16; max: 16)
  CLUSTER_STABILITY_FINAL_WORKERS=16
                                   Python workers for robust KMeans (default: CPUs)
  CLUSTER_STABILITY_FINAL_MEM=32G  Memory for robust selection/KMeans (default: 32G)
  CLUSTER_STABILITY_FINAL_TIME=08:00:00
                                   Robust selection/KMeans time (default: 8 hours)
  CLUSTER_MAX_RUNNING and CLUSTER_ARRAY_CONSTRAINT also apply to stability arrays.
EOF
}

die() {
    echo "$*" >&2
    exit 2
}

positive_integer() {
    [[ $1 =~ ^[1-9][0-9]*$ ]]
}

# Selection policy passed to every clustering stage; sbatch jobs inherit it.
clustering_policy=${CLUSTER_POLICY:-floors}
[[ $clustering_policy == floors || $clustering_policy == cluster-cap ]] || \
    die "CLUSTER_POLICY must be floors or cluster-cap."
history_args=()
case ${CLUSTER_NO_EXCHANGE_HISTORY:-0} in
    0) ;;
    1) history_args+=(--no-exchange-history) ;;
    *) die "CLUSTER_NO_EXCHANGE_HISTORY must be 0 or 1." ;;
esac

require_compute_node() {
    local short_hostname
    [[ -n ${SLURM_JOB_ID:-} ]] || \
        die "Run this wrapper from an allocated Biowulf compute node."
    short_hostname=$(hostname -s)
    [[ $short_hostname == cn* ]] || \
        die "Expected a Biowulf compute node (cn*), found: $short_hostname"
}

resolve_conda_python() {
    local executable
    [[ -n ${CONDA_PREFIX:-} ]] || die "CONDA_PREFIX is not set."
    executable=$CONDA_PREFIX/bin/python
    [[ -x $executable ]] || die "Conda Python is unavailable: $executable"
    printf '%s\n' "$executable"
}

array_worker_limit=16

resolve_worker_resources() {
    # Size one array task: workers default to its HDBSCAN configuration count,
    # capped at the safety limit; CPUs default to workers; memory defaults to
    # 3 GiB per worker with an 8 GiB floor. PREFIX names the override variables.
    local task_count=$1 prefix=$2 count_label=$3
    local workers_var=${prefix}_WORKERS cpus_var=${prefix}_CPUS memory_var=${prefix}_MEM
    local default_workers=$task_count
    local workers cpus memory memory_gib

    positive_integer "$task_count" || die "$count_label count must be positive."
    if (( default_workers > array_worker_limit )); then
        default_workers=$array_worker_limit
    fi
    workers=${!workers_var:-$default_workers}
    cpus=${!cpus_var:-$workers}
    positive_integer "$cpus" || die "$cpus_var must be positive."
    positive_integer "$workers" || die "$workers_var must be positive."
    (( workers <= array_worker_limit )) || \
        die "$workers_var exceeds the safety limit of $array_worker_limit."
    (( workers <= task_count )) || \
        die "$workers_var exceeds the $4."
    (( workers <= cpus )) || \
        die "$workers_var exceeds $cpus_var."
    (( cpus <= array_worker_limit )) || \
        die "$cpus_var exceeds the safety limit of $array_worker_limit."

    memory=${!memory_var:-}
    if [[ -z $memory ]]; then
        memory_gib=$((3 * workers))
        if (( memory_gib < 8 )); then
            memory_gib=8
        fi
        memory=${memory_gib}G
    fi
    printf '%s\t%s\t%s\n' "$workers" "$cpus" "$memory"
}

resolve_array_resources() {
    resolve_worker_resources "$1" CLUSTER_ARRAY "HDBSCAN combination" \
        "HDBSCAN combinations per group"
}

resolve_stability_final_resources() {
    local final_cpus final_workers

    # Defaults match broad finalization (CLUSTER_FINAL_CPUS/WORKERS/MEM).
    final_cpus=${CLUSTER_STABILITY_FINAL_CPUS:-16}
    positive_integer "$final_cpus" || die "CLUSTER_STABILITY_FINAL_CPUS must be positive."
    final_workers=${CLUSTER_STABILITY_FINAL_WORKERS:-$final_cpus}
    positive_integer "$final_workers" || \
        die "CLUSTER_STABILITY_FINAL_WORKERS must be positive."
    (( final_cpus <= array_worker_limit )) || \
        die "CLUSTER_STABILITY_FINAL_CPUS exceeds the safety limit of $array_worker_limit."
    (( final_workers <= final_cpus )) || \
        die "CLUSTER_STABILITY_FINAL_WORKERS exceeds CLUSTER_STABILITY_FINAL_CPUS."
    printf '%s\t%s\t%s\t%s\n' \
        "$final_workers" "$final_cpus" \
        "${CLUSTER_STABILITY_FINAL_MEM:-32G}" \
        "${CLUSTER_STABILITY_FINAL_TIME:-08:00:00}"
}

resolve_stability_shard_resources() {
    # Each array task fits one seed's UMAP once and evaluates that shard's
    # HDBSCAN configurations in parallel, sized like a scan array task.
    resolve_worker_resources "$1" CLUSTER_STABILITY_SHARD \
        "Stability shard configuration" "HDBSCAN configurations per stability shard"
}

archive_completed_stages() {
    # Archive every completed clustering stage on the current node. Inside a
    # Slurm job, that job's own live output stays loose for a later call.
    local python_executable=$1 cluster_script=$2 model_prefix=$3 target=$4
    echo "[$(date --iso-8601=seconds)] archiving completed clustering stages on $(hostname -s)"
    "$python_executable" "$cluster_script" \
        --model_prefix "$model_prefix" \
        --target "$target" \
        --clustering-policy "$clustering_policy" \
        --clustering-array-stage archive
}

submit_stability_jobs() {
    local stability_plan=$1 script_path=$2 project_root=$3 run_dir=$4 model_prefix=$5
    local target=$6 embedding_model_index=$7 traj_start=$8 traj_end=$9 exclusion=${10}
    local constraint=${11} max_running=${12:-}
    local shard_count shard_configurations pending array_spec
    local shard_workers shard_cpus shard_mem shard_time
    local final_workers final_cpus final_mem final_time
    local array_id= final_id
    local log_dir=$run_dir/slurm
    local dependency=()

    stability_plan=$(printf '%s\n' "$stability_plan" | tail -n 1)
    if [[ $stability_plan == "complete" ]]; then
        echo "Robust clustering selection is already complete for $model_prefix."
        return 0
    fi
    IFS=$'\t' read -r shard_count shard_configurations pending <<< "$stability_plan"
    positive_integer "$shard_count" || \
        die "Could not determine robust-selection shards: $stability_plan"
    # Validate in this shell so a resource error stops submission.
    resolve_stability_shard_resources "$shard_configurations" >/dev/null
    resolve_stability_final_resources >/dev/null
    IFS=$'\t' read -r shard_workers shard_cpus shard_mem <<< \
        "$(resolve_stability_shard_resources "$shard_configurations")"
    shard_time=${CLUSTER_STABILITY_SHARD_TIME:-04:00:00}
    IFS=$'\t' read -r final_workers final_cpus final_mem final_time <<< \
        "$(resolve_stability_final_resources)"

    if [[ -n $pending ]]; then
        [[ $pending =~ ^[0-9]+(,[0-9]+)*$ ]] || \
            die "Invalid pending robust-selection shards: $stability_plan"
        array_spec=$pending
        if [[ -n $max_running ]]; then
            array_spec+="%${max_running}"
        fi
        array_id=$(sbatch --parsable \
            --array="$array_spec" \
            --partition=norm \
            --constraint="$constraint" \
            --ntasks=1 \
            --cpus-per-task="$shard_cpus" \
            --ntasks-per-core=1 \
            --mem="$shard_mem" \
            --time="$shard_time" \
            --job-name="cluster_stab_shard_${model_prefix#protein_tae_}" \
            --output="$log_dir/stability_shard_%A_%a.out" \
            --error="$log_dir/stability_shard_%A_%a.err" \
            "$script_path" __worker__ stability-shard "$project_root" "$model_prefix" \
            "$target" "$embedding_model_index" "$traj_start" "$traj_end" "$exclusion" \
            "$shard_workers" 0 0 0 0)
        dependency=(--dependency="afterok:$array_id" --kill-on-invalid-dep=yes)
    fi
    final_id=$(sbatch --parsable \
        ${dependency[@]+"${dependency[@]}"} \
        --partition=norm \
        --constraint="$constraint" \
        --ntasks=1 \
        --cpus-per-task="$final_cpus" \
        --ntasks-per-core=1 \
        --mem="$final_mem" \
        --time="$final_time" \
        --job-name="cluster_stab_final_${model_prefix#protein_tae_}" \
        --output="$log_dir/stability_final_%j.out" \
        --error="$log_dir/stability_final_%j.err" \
        "$script_path" __worker__ stability-finalize "$project_root" "$model_prefix" \
        "$target" "$embedding_model_index" "$traj_start" "$traj_end" "$exclusion" \
        "$final_workers" 0 0 0 0)
    echo "Submitted robust clustering selection for $model_prefix."
    if [[ -n $array_id ]]; then
        echo "Stability shard array: $array_id (tasks $pending of $shard_count; $shard_cpus CPUs, $shard_workers HDBSCAN workers, $shard_mem, $shard_time each)"
        echo "Dependent robust selection/KMeans job: $final_id"
    else
        echo "All $shard_count stability shards are complete."
        echo "Robust selection/KMeans job: $final_id"
    fi
    echo "Selection resources: $final_cpus CPUs, $final_workers workers, $final_mem, $final_time"
    echo "The selection job archives the robust-selection stage when it completes."
}

initialize_resource_monitor() {
    local output_path=$1
    local job_id=$2
    {
        printf '# job_id=%s host=%s cpus=%s mem_per_node_mb=%s mem_per_cpu_mb=%s\n' \
            "$job_id" "$(hostname)" "${SLURM_CPUS_PER_TASK:-unknown}" \
            "${SLURM_MEM_PER_NODE:-unset}" "${SLURM_MEM_PER_CPU:-unset}"
        printf 'timestamp\tJobID\tAveCPU\tAveRSS\tMaxRSS\tMaxVMSize\n'
    } > "$output_path"
}

sample_resource_usage() {
    local output_path=$1
    local job_id=$2
    local timestamp sample sstat_output

    resource_monitor_rows=0
    resource_monitor_diagnostic=
    timestamp=$(date '+%Y-%m-%dT%H:%M:%S%z')
    if ! command -v sstat >/dev/null 2>&1; then
        resource_monitor_diagnostic="sstat is unavailable"
        return 1
    fi
    if ! sstat_output=$(sstat --noheader --parsable2 \
        --jobs="${job_id}.batch" \
        --format=JobID,AveCPU,AveRSS,MaxRSS,MaxVMSize 2>&1); then
        sstat_output=${sstat_output//$'\n'/'; '}
        sstat_output=${sstat_output//$'\t'/' '}
        resource_monitor_diagnostic="sstat failed for ${job_id}.batch: $sstat_output"
        return 1
    fi
    while IFS= read -r sample; do
        if [[ -n $sample ]]; then
            sample=${sample//|/$'\t'}
            printf '%s\t%s\n' "$timestamp" "$sample" >> "$output_path"
            (( resource_monitor_rows += 1 ))
        fi
    done <<< "$sstat_output"
    if (( resource_monitor_rows == 0 )); then
        resource_monitor_diagnostic="sstat returned no data for ${job_id}.batch"
        return 1
    fi
    return 0
}

start_resource_monitor() {
    local output_path=$1
    initialize_resource_monitor "$output_path" "$SLURM_JOB_ID"
    resource_monitor_output=$output_path
    (
        local warning_written=0
        local sample_count=0
        trap 'printf "# monitor_summary samples=%d\n" "$sample_count" >> "$output_path"; exit 0' TERM INT
        while true; do
            if sample_resource_usage "$output_path" "$SLURM_JOB_ID"; then
                (( sample_count += resource_monitor_rows ))
            elif (( warning_written == 0 )); then
                printf '# monitor_warning %s\n' "$resource_monitor_diagnostic" >> "$output_path"
                printf 'Resource monitor warning: %s\n' "$resource_monitor_diagnostic" >&2
                warning_written=1
            fi
            sleep 60
        done
    ) &
    resource_monitor_pid=$!
}

stop_resource_monitor() {
    if [[ -n ${resource_monitor_pid:-} ]]; then
        kill "$resource_monitor_pid" 2>/dev/null || true
        wait "$resource_monitor_pid" 2>/dev/null || true
    fi
    if [[ -n ${resource_monitor_output:-} ]] && ! awk -F '\t' \
        '$1 ~ /^[0-9][0-9][0-9][0-9]-/ { found = 1 } END { exit !found }' \
        "$resource_monitor_output"; then
        echo "WARNING: resource monitor recorded no samples in $resource_monitor_output" >&2
    fi
}

if [[ ${1:-} == "__resource_plan__" ]]; then
    (( $# == 2 )) || die "Internal error: invalid resource-plan arguments."
    resolve_array_resources "$2"
    exit 0
fi

if [[ ${1:-} == "__stability_resource_plan__" ]]; then
    (( $# == 2 )) || die "Internal error: invalid stability resource-plan arguments."
    resolve_stability_shard_resources "$2" >/dev/null
    resolve_stability_final_resources >/dev/null
    printf '%s\t%s\n' \
        "$(resolve_stability_shard_resources "$2")" \
        "$(resolve_stability_final_resources)"
    exit 0
fi

if [[ ${1:-} == "__stability_submission_probe__" ]]; then
    (( $# == 3 )) || die "Internal error: invalid stability submission-probe arguments."
    submit_stability_jobs "$2" /probe/wrapper.sh /probe/project "$3" \
        protein_tae_20250101_000000 probe_target 35 37 46 1000 e9454 \
        "${CLUSTER_MAX_RUNNING:-}"
    exit 0
fi

if [[ ${1:-} == "__resource_monitor_probe__" ]]; then
    (( $# == 3 )) || die "Internal error: invalid resource-monitor probe arguments."
    initialize_resource_monitor "$2" "$3"
    if sample_resource_usage "$2" "$3"; then
        printf '# monitor_summary samples=%d\n' "$resource_monitor_rows" >> "$2"
    else
        printf '# monitor_warning %s\n' "$resource_monitor_diagnostic" >> "$2"
        printf '# monitor_summary samples=0\n' >> "$2"
        printf 'Resource monitor warning: %s\n' "$resource_monitor_diagnostic" >&2
        exit 1
    fi
    exit 0
fi

if [[ ${1:-} == "__submission_context_probe__" ]]; then
    (( $# == 1 )) || die "Internal error: invalid submission-context probe arguments."
    require_compute_node
    exit 0
fi

if [[ ${1:-} == "__conda_python_probe__" ]]; then
    (( $# == 1 )) || die "Internal error: invalid Conda-Python probe arguments."
    resolve_conda_python
    exit 0
fi

if [[ ${1:-} == "__worker__" ]]; then
    (( $# == 14 )) || die "Internal error: invalid clustering worker arguments."
    stage=$2
    project_root=$3
    model_prefix=$4
    target=$5
    embedding_model_index=$6
    traj_start=$7
    traj_end=$8
    exclusion=$9
    clustering_workers=${10}
    # Scan mode: 0 resumes, 1 replaces (--re_scan), 2 extends the grid.
    scan_mode=${11}
    overwrite_embeddings=${12}
    round_index=${13}
    recover_candidate=${14}
    [[ $scan_mode =~ ^[012]$ ]] || die "Invalid clustering scan mode."
    [[ $overwrite_embeddings == 0 || $overwrite_embeddings == 1 ]] || \
        die "Invalid frame-embedding overwrite flag."
    [[ $round_index =~ ^[0-5]$ ]] || die "Invalid clustering round."
    [[ $recover_candidate == 0 || $recover_candidate == 1 ]] || \
        die "Invalid clustering recovery flag."

    [[ -d $project_root ]] || die "Project root is unavailable: $project_root"
    project_root=$(realpath -- "$project_root")
    cluster_script=$project_root/scripts/residue_token/cluster_frame_embedding.py
    embedding_script=$project_root/scripts/residue_token/generate_frame_embedding.py
    [[ -f $cluster_script ]] || die "Clustering script not found: $cluster_script"
    [[ -f $embedding_script ]] || die "Embedding script not found: $embedding_script"
    positive_integer "${SLURM_CPUS_PER_TASK:-0}" || \
        die "SLURM_CPUS_PER_TASK is missing or invalid."
    positive_integer "$clustering_workers" || die "Invalid clustering worker count."
    (( clustering_workers <= SLURM_CPUS_PER_TASK )) || \
        die "Python workers exceed the allocated Slurm CPUs."

    source "$project_root/scripts/lib/biowulf_env.sh"
    aiarr_activate_biowulf_env
    python_executable=$(resolve_conda_python)
    export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"

    # CPU embedding inference is one Python process and may use its complete
    # Slurm CPU allocation. Scan/finalize multiprocessing workers remain
    # single-threaded so their aggregate use stays within that allocation.
    native_threads=1
    if [[ $stage == "prepare" ]]; then
        native_threads=$SLURM_CPUS_PER_TASK
    fi
    export OMP_NUM_THREADS=$native_threads
    export OPENBLAS_NUM_THREADS=$native_threads
    export MKL_NUM_THREADS=$native_threads
    export NUMEXPR_NUM_THREADS=$native_threads
    export NUMBA_NUM_THREADS=$native_threads
    export VECLIB_MAXIMUM_THREADS=$native_threads
    export MALLOC_ARENA_MAX=2

    cd -- "$project_root"
    worker_plan_args=(
        --model_prefix "$model_prefix"
        --target "$target"
        --clustering-policy "$clustering_policy"
        --clustering-array-stage plan
    )
    if [[ $scan_mode == 1 ]]; then
        worker_plan_args+=(--re_scan)
    elif [[ $scan_mode == 2 ]]; then
        worker_plan_args+=(--extend-clustering-grid)
    fi
    worker_plan=$("$python_executable" "$cluster_script" "${worker_plan_args[@]}")
    IFS=$'\t' read -r _shard_count run_dir _hdbscan_combinations <<< "$worker_plan"
    if [[ $run_dir != /* ]]; then
        run_dir=$project_root/$run_dir
    fi
    run_dir=$(realpath -m -- "$run_dir")
    mkdir -p -- "$run_dir/slurm"
    if [[ $stage == "scan" ]]; then
        resource_file=$run_dir/slurm/resources_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.tsv
    elif [[ $stage == "stability-shard" ]]; then
        # The stage name lets archiving tell robust-selection samples apart.
        resource_file=$run_dir/slurm/resources_${SLURM_ARRAY_JOB_ID}_stability-shard_${SLURM_ARRAY_TASK_ID}.tsv
    else
        resource_file=$run_dir/slurm/resources_${SLURM_JOB_ID}_${stage}.tsv
    fi
    start_resource_monitor "$resource_file"
    trap stop_resource_monitor EXIT

    echo "[$(date --iso-8601=seconds)] stage=$stage host=$(hostname)"
    echo "Slurm job: $SLURM_JOB_ID CPUs: $SLURM_CPUS_PER_TASK"
    echo "Native threads per process: $native_threads"
    echo "Python: $python_executable"

    common_args=(
        --target "$target"
        --model_prefix "$model_prefix"
        --clustering-policy "$clustering_policy"
        ${history_args[@]+"${history_args[@]}"}
        --clustering-workers "$clustering_workers"
        --clustering-timing-details
        --clustering-round "$round_index"
    )
    if [[ $recover_candidate == 1 ]]; then
        common_args+=(--recover-missing-clustering-candidate)
    fi
    if [[ $stage == "prepare" ]]; then
        embedding_args=(
            --target "$target"
            --model_prefix "$model_prefix"
            --embedding_model_index "$embedding_model_index"
            --trajs "$traj_start" "$traj_end"
            --exclusion "$exclusion"
            --use_sorted
        )
        if [[ $overwrite_embeddings == 1 ]]; then
            embedding_args+=(--overwrite_frame_embeddings)
        fi
        "$python_executable" "$embedding_script" "${embedding_args[@]}"
        prepare_args=("${common_args[@]}" --clustering-array-stage prepare)
        if [[ $scan_mode == 1 ]]; then
            prepare_args+=(--re_scan)
        elif [[ $scan_mode == 2 ]]; then
            prepare_args+=(--extend-clustering-grid)
        fi
        "$python_executable" "$cluster_script" "${prepare_args[@]}"
    elif [[ $stage == "scan" ]]; then
        "$python_executable" "$cluster_script" "${common_args[@]}" \
            --clustering-array-stage scan \
            --clustering-shard-index "$SLURM_ARRAY_TASK_ID"
    elif [[ $stage == "expand" ]]; then
        expansion=$("$python_executable" "$cluster_script" "${common_args[@]}" \
            --clustering-array-stage expand)
        IFS=$'\t' read -r expansion_kind expansion_round shard_count \
            hdbscan_combinations shard_indices <<< \
            "$(printf '%s\n' "$expansion" | tail -n 1)"
        script_path=$(realpath -- "${BASH_SOURCE[0]}")
        constraint=${CLUSTER_ARRAY_CONSTRAINT:-e9454}
        array_time=${CLUSTER_ARRAY_TIME:-5-00:00:00}
        max_running=${CLUSTER_MAX_RUNNING:-}
        final_cpus=${CLUSTER_FINAL_CPUS:-16}
        final_workers=${CLUSTER_FINAL_WORKERS:-16}
        final_mem=${CLUSTER_FINAL_MEM:-32G}
        final_time=${CLUSTER_FINAL_TIME:-2-00:00:00}

        if [[ $expansion_kind == "scan" ]]; then
            [[ $expansion_round =~ ^[1-5]$ ]] || \
                die "Invalid expansion round: $expansion"
            positive_integer "$shard_count" || die "Invalid expansion shard count: $expansion"
            positive_integer "$hdbscan_combinations" || \
                die "Invalid expansion HDBSCAN count: $expansion"
            [[ $shard_indices =~ ^[0-9]+(,[0-9]+)*$ ]] || \
                die "Invalid expansion shard indices: $expansion"
            IFS=$'\t' read -r array_workers array_cpus array_mem <<< \
                "$(resolve_array_resources "$hdbscan_combinations")"
            array_spec=$shard_indices
            if [[ -n $max_running ]]; then
                positive_integer "$max_running" || \
                    die "CLUSTER_MAX_RUNNING must be a positive integer."
                array_spec+="%${max_running}"
            fi
            array_id=$(sbatch --parsable \
                --array="$array_spec" \
                --partition=norm \
                --constraint="$constraint" \
                --ntasks=1 \
                --cpus-per-task="$array_cpus" \
                --ntasks-per-core=1 \
                --mem="$array_mem" \
                --time="$array_time" \
                --job-name="cluster_scan${expansion_round}_${model_prefix#protein_tae_}" \
                --output="$run_dir/slurm/scan_round_${expansion_round}_%A_%a.out" \
                --error="$run_dir/slurm/scan_round_${expansion_round}_%A_%a.err" \
                "$script_path" __worker__ scan "$project_root" "$model_prefix" "$target" \
                "$embedding_model_index" "$traj_start" "$traj_end" "$exclusion" \
                "$array_workers" 0 0 "$expansion_round" 0)
            coordinator_id=$(sbatch --parsable \
                --dependency="afterok:$array_id" \
                --kill-on-invalid-dep=yes \
                --partition=norm \
                --constraint="$constraint" \
                --ntasks=1 \
                --cpus-per-task="${CLUSTER_COORDINATOR_CPUS:-4}" \
                --ntasks-per-core=1 \
                --mem="${CLUSTER_COORDINATOR_MEM:-16G}" \
                --time="${CLUSTER_COORDINATOR_TIME:-04:00:00}" \
                --job-name="cluster_expand_${model_prefix#protein_tae_}" \
                --output="$run_dir/slurm/expand_round_${expansion_round}_%j.out" \
                --error="$run_dir/slurm/expand_round_${expansion_round}_%j.err" \
                "$script_path" __worker__ expand "$project_root" "$model_prefix" "$target" \
                "$embedding_model_index" "$traj_start" "$traj_end" "$exclusion" \
                1 0 0 "$expansion_round" 0)
            echo "Boundary expansion round: $expansion_round"
            echo "Scan array: $array_id"
            echo "Dependent expansion coordinator: $coordinator_id"
        elif [[ $expansion_kind == "finalize" ]]; then
            [[ $expansion_round =~ ^[0-5]$ ]] || \
                die "Invalid final expansion round: $expansion"
            final_id=$(sbatch --parsable \
                --partition=norm \
                --constraint="$constraint" \
                --ntasks=1 \
                --cpus-per-task="$final_cpus" \
                --ntasks-per-core=1 \
                --mem="$final_mem" \
                --time="$final_time" \
                --job-name="cluster_final_${model_prefix#protein_tae_}" \
                --output="$run_dir/slurm/finalize_%j.out" \
                --error="$run_dir/slurm/finalize_%j.err" \
                "$script_path" __worker__ finalize "$project_root" "$model_prefix" "$target" \
                "$embedding_model_index" "$traj_start" "$traj_end" "$exclusion" \
                "$final_workers" 0 0 "$expansion_round" 0)
            echo "Boundary expansion reached its stopping condition."
            echo "Finalization job: $final_id (archives the scan stage when it completes)"
        elif [[ $expansion_kind == "complete" ]]; then
            echo "Boundary expansion is complete; existing final assignments remain current."
            archive_completed_stages "$python_executable" "$cluster_script" "$model_prefix" "$target"
        elif [[ $expansion_kind == "no_eligible" ]]; then
            echo "No scanned configuration passes the selection requirements; the search" \
                "is complete without final assignments (summary in the run grid JSON)."
            archive_completed_stages "$python_executable" "$cluster_script" "$model_prefix" "$target"
        else
            die "Could not determine boundary-expansion plan: $expansion"
        fi
    elif [[ $stage == "finalize" ]]; then
        "$python_executable" "$cluster_script" "${common_args[@]}" \
            --clustering-array-stage finalize
        archive_completed_stages "$python_executable" "$cluster_script" "$model_prefix" "$target"
    elif [[ $stage == "stability-shard" ]]; then
        "$python_executable" "$cluster_script" "${common_args[@]}" \
            --clustering-array-stage stability-shard \
            --clustering-shard-index "$SLURM_ARRAY_TASK_ID"
    elif [[ $stage == "stability-finalize" ]]; then
        "$python_executable" "$cluster_script" "${common_args[@]}" \
            --clustering-array-stage stability-finalize
        archive_completed_stages "$python_executable" "$cluster_script" "$model_prefix" "$target"
    else
        die "Unknown worker stage: $stage"
    fi
    exit 0
fi

(( $# == 6 )) || {
    usage >&2
    exit 2
}
require_compute_node
command -v sbatch >/dev/null 2>&1 || \
    die "sbatch is unavailable on this Biowulf compute node."

model_prefix=$1
target=$2
embedding_model_index=$3
traj_start=$4
traj_end=$5
exclusion=$6
[[ $model_prefix =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "Invalid model prefix."
[[ $target =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "Invalid target."
[[ $embedding_model_index =~ ^[0-9]+$ ]] || die "EMBEDDING_MODEL_INDEX must be non-negative."
[[ $traj_start =~ ^[0-9]+$ && $traj_end =~ ^[0-9]+$ ]] || \
    die "TRAJ_START and TRAJ_END must be non-negative integers."
(( traj_start <= traj_end )) || die "TRAJ_START must not exceed TRAJ_END."
[[ $exclusion =~ ^[0-9]+$ ]] || die "EXCLUSION must be non-negative."

constraint=${CLUSTER_ARRAY_CONSTRAINT:-e9454}
embedding_cpus=${CLUSTER_EMBEDDING_CPUS:-8}
embedding_mem=${CLUSTER_EMBEDDING_MEM:-32G}
embedding_time=${CLUSTER_EMBEDDING_TIME:-12:00:00}
array_time=${CLUSTER_ARRAY_TIME:-5-00:00:00}
max_running=${CLUSTER_MAX_RUNNING:-}
coordinator_cpus=${CLUSTER_COORDINATOR_CPUS:-4}
coordinator_mem=${CLUSTER_COORDINATOR_MEM:-16G}
coordinator_time=${CLUSTER_COORDINATOR_TIME:-04:00:00}
final_cpus=${CLUSTER_FINAL_CPUS:-16}
final_workers=${CLUSTER_FINAL_WORKERS:-16}
final_mem=${CLUSTER_FINAL_MEM:-32G}
final_time=${CLUSTER_FINAL_TIME:-2-00:00:00}
re_scan=${CLUSTER_RESCAN:-0}
extend_grid=${CLUSTER_EXTEND_GRID:-0}
recover_candidate=${CLUSTER_RECOVER_MISSING_CANDIDATE:-0}
overwrite_embeddings=${CLUSTER_OVERWRITE_FRAME_EMBEDDINGS:-0}
stability=${CLUSTER_STABILITY:-0}
positive_integer "$embedding_cpus" || die "CLUSTER_EMBEDDING_CPUS must be positive."
positive_integer "$coordinator_cpus" || die "CLUSTER_COORDINATOR_CPUS must be positive."
positive_integer "$final_cpus" || die "CLUSTER_FINAL_CPUS must be positive."
positive_integer "$final_workers" || die "CLUSTER_FINAL_WORKERS must be positive."
(( final_workers <= final_cpus )) || die "CLUSTER_FINAL_WORKERS exceeds CLUSTER_FINAL_CPUS."
if [[ -n $max_running ]]; then
    positive_integer "$max_running" || die "CLUSTER_MAX_RUNNING must be a positive integer."
fi
[[ $re_scan == 0 || $re_scan == 1 ]] || die "CLUSTER_RESCAN must be 0 or 1."
[[ $extend_grid == 0 || $extend_grid == 1 ]] || die "CLUSTER_EXTEND_GRID must be 0 or 1."
if [[ $extend_grid == 1 ]]; then
    [[ $re_scan == 0 && $recover_candidate == 0 && $overwrite_embeddings == 0 ]] || \
        die "CLUSTER_EXTEND_GRID cannot be combined with rescan, recovery, or embedding regeneration."
fi
[[ $recover_candidate == 0 || $recover_candidate == 1 ]] || \
    die "CLUSTER_RECOVER_MISSING_CANDIDATE must be 0 or 1."
[[ $overwrite_embeddings == 0 || $overwrite_embeddings == 1 ]] || \
    die "CLUSTER_OVERWRITE_FRAME_EMBEDDINGS must be 0 or 1."
if [[ $recover_candidate == 1 && $re_scan == 1 ]]; then
    die "CLUSTER_RECOVER_MISSING_CANDIDATE and CLUSTER_RESCAN are mutually exclusive."
fi
if [[ $overwrite_embeddings == 1 && $re_scan != 1 ]]; then
    die "Regenerating frame embeddings also requires CLUSTER_RESCAN=1."
fi
[[ $stability == 0 || $stability == 1 ]] || die "CLUSTER_STABILITY must be 0 or 1."
if [[ $stability == 1 ]]; then
    [[ $re_scan == 0 && $extend_grid == 0 && $recover_candidate == 0 && $overwrite_embeddings == 0 ]] || \
        die "CLUSTER_STABILITY cannot be combined with rescan, grid extension, recovery, or embedding regeneration."
    resolve_stability_final_resources >/dev/null
fi

script_path=$(realpath -- "${BASH_SOURCE[0]}")
script_dir=$(dirname -- "$script_path")
project_root=$(realpath -- "$script_dir/../..")
cluster_script=$project_root/scripts/residue_token/cluster_frame_embedding.py

source "$project_root/scripts/lib/biowulf_env.sh"
aiarr_activate_biowulf_env
python_executable=$(resolve_conda_python)
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
scan_mode=0
if [[ $re_scan == 1 ]]; then
    scan_mode=1
elif [[ $extend_grid == 1 ]]; then
    scan_mode=2
fi
plan_args=(
    --model_prefix "$model_prefix"
    --target "$target"
    --clustering-policy "$clustering_policy"
    --clustering-array-stage plan
)
if [[ $scan_mode == 1 ]]; then
    plan_args+=(--re_scan)
elif [[ $scan_mode == 2 ]]; then
    plan_args+=(--extend-clustering-grid)
fi
plan=$("$python_executable" "$cluster_script" "${plan_args[@]}")
IFS=$'\t' read -r shard_count run_dir hdbscan_combinations <<< "$plan"
positive_integer "$shard_count" || die "Could not determine clustering shard count: $plan"
positive_integer "$hdbscan_combinations" || \
    die "Could not determine HDBSCAN combinations per UMAP group: $plan"
IFS=$'\t' read -r array_workers array_cpus array_mem <<< \
    "$(resolve_array_resources "$hdbscan_combinations")"
if [[ $run_dir != /* ]]; then
    run_dir=$project_root/$run_dir
fi
run_dir=$(realpath -m -- "$run_dir")
log_dir=$run_dir/slurm
mkdir -p -- "$log_dir"
array_spec="0-$((shard_count - 1))"
if [[ -n $max_running ]]; then
    array_spec+="%${max_running}"
fi

if [[ $stability == 1 ]]; then
    # Validates the completed broad scan, then creates or revalidates the
    # stability manifest and reports the shards that lack valid checkpoints.
    stability_plan=$("$python_executable" "$cluster_script" \
        --model_prefix "$model_prefix" \
        --target "$target" \
        --clustering-policy "$clustering_policy" \
        ${history_args[@]+"${history_args[@]}"} \
        --clustering-array-stage stability-prepare)
    submit_stability_jobs "$stability_plan" \
        "$script_path" "$project_root" "$run_dir" "$model_prefix" "$target" \
        "$embedding_model_index" "$traj_start" "$traj_end" "$exclusion" \
        "$constraint" "$max_running"
    if [[ $(printf '%s\n' "$stability_plan" | tail -n 1) == "complete" ]]; then
        archive_completed_stages "$python_executable" "$cluster_script" "$model_prefix" "$target"
    fi
    echo "Run directory: $run_dir"
    echo "Scheduler/resource logs: $log_dir"
    exit 0
fi

boundary_state=unavailable
if [[ $scan_mode == 0 ]]; then
    boundary_state=$("$python_executable" "$cluster_script" \
        --model_prefix "$model_prefix" \
        --target "$target" \
        --clustering-policy "$clustering_policy" \
        ${history_args[@]+"${history_args[@]}"} \
        --clustering-array-stage boundary-plan)
fi
if [[ $boundary_state == "complete" ]]; then
    if [[ $recover_candidate == 1 ]]; then
        final_id=$(sbatch --parsable \
            --partition=norm \
            --constraint="$constraint" \
            --ntasks=1 \
            --cpus-per-task="$final_cpus" \
            --ntasks-per-core=1 \
            --mem="$final_mem" \
            --time="$final_time" \
            --job-name="cluster_recover_${model_prefix#protein_tae_}" \
            --output="$log_dir/recover_%j.out" \
            --error="$log_dir/recover_%j.err" \
            "$script_path" __worker__ finalize "$project_root" "$model_prefix" "$target" \
            "$embedding_model_index" "$traj_start" "$traj_end" "$exclusion" \
            "$final_workers" 0 0 1 1)
        echo "Submitted explicit legacy clustering recovery for $model_prefix."
        echo "Recovery/finalization job: $final_id (archives the scan stage when it completes)"
    else
        echo "Boundary-expanded clustering is already complete for $model_prefix."
        archive_completed_stages "$python_executable" "$cluster_script" "$model_prefix" "$target"
    fi
    echo "Run directory: $run_dir"
    exit 0
fi

if [[ $boundary_state == "no_eligible" ]]; then
    [[ $recover_candidate == 0 ]] || \
        die "No configuration of $model_prefix is eligible; there is no candidate to recover."
    echo "Clustering of $model_prefix is complete without an eligible configuration."
    archive_completed_stages "$python_executable" "$cluster_script" "$model_prefix" "$target"
    echo "Run directory: $run_dir"
    exit 0
fi

if [[ $recover_candidate == 1 ]]; then
    die "CLUSTER_RECOVER_MISSING_CANDIDATE requires a completed boundary expansion."
fi

if [[ $boundary_state == "needed" || $boundary_state == "prepared" ]]; then
    coordinator_id=$(sbatch --parsable \
        --partition=norm \
        --constraint="$constraint" \
        --ntasks=1 \
        --cpus-per-task="$coordinator_cpus" \
        --ntasks-per-core=1 \
        --mem="$coordinator_mem" \
        --time="$coordinator_time" \
        --job-name="cluster_expand_${model_prefix#protein_tae_}" \
        --output="$log_dir/expand_%j.out" \
        --error="$log_dir/expand_%j.err" \
        "$script_path" __worker__ expand "$project_root" "$model_prefix" "$target" \
        "$embedding_model_index" "$traj_start" "$traj_end" "$exclusion" 1 0 0 0 0)
    echo "Submitted cached boundary expansion for $model_prefix."
    echo "Expansion coordinator job: $coordinator_id"
    echo "The coordinator will continue expansion rounds and finalize when needed."
    echo "Run directory: $run_dir"
    echo "Scheduler/resource logs: $log_dir"
    exit 0
fi

embedding_id=$(sbatch --parsable \
    --partition=norm \
    --constraint="$constraint" \
    --ntasks=1 \
    --cpus-per-task="$embedding_cpus" \
    --ntasks-per-core=1 \
    --mem="$embedding_mem" \
    --time="$embedding_time" \
    --job-name="embed_prepare_${model_prefix#protein_tae_}" \
    --output="$log_dir/embedding_prepare_%j.out" \
    --error="$log_dir/embedding_prepare_%j.err" \
    "$script_path" __worker__ prepare "$project_root" "$model_prefix" "$target" \
    "$embedding_model_index" "$traj_start" "$traj_end" "$exclusion" 1 "$scan_mode" \
    "$overwrite_embeddings" 0 0)

array_id=$(sbatch --parsable \
    --dependency="afterok:$embedding_id" \
    --kill-on-invalid-dep=yes \
    --array="$array_spec" \
    --partition=norm \
    --constraint="$constraint" \
    --ntasks=1 \
    --cpus-per-task="$array_cpus" \
    --ntasks-per-core=1 \
    --mem="$array_mem" \
    --time="$array_time" \
    --job-name="cluster_scan_${model_prefix#protein_tae_}" \
    --output="$log_dir/scan_%A_%a.out" \
    --error="$log_dir/scan_%A_%a.err" \
    "$script_path" __worker__ scan "$project_root" "$model_prefix" "$target" \
    "$embedding_model_index" "$traj_start" "$traj_end" "$exclusion" \
    "$array_workers" "$scan_mode" "$overwrite_embeddings" 0 0)

coordinator_id=$(sbatch --parsable \
    --dependency="afterok:$array_id" \
    --kill-on-invalid-dep=yes \
    --partition=norm \
    --constraint="$constraint" \
    --ntasks=1 \
    --cpus-per-task="$coordinator_cpus" \
    --ntasks-per-core=1 \
    --mem="$coordinator_mem" \
    --time="$coordinator_time" \
    --job-name="cluster_expand_${model_prefix#protein_tae_}" \
    --output="$log_dir/expand_%j.out" \
    --error="$log_dir/expand_%j.err" \
    "$script_path" __worker__ expand "$project_root" "$model_prefix" "$target" \
    "$embedding_model_index" "$traj_start" "$traj_end" "$exclusion" 1 0 0 0 0)

echo "Submitted clustering workflow for $model_prefix."
echo "Selection policy: $clustering_policy"
echo "CPU feature: $constraint (norm partition)"
echo "Embedding/prepare job: $embedding_id"
echo "UMAP groups: $shard_count; HDBSCAN combinations per group: $hdbscan_combinations"
echo "Scan resources per group: $array_cpus CPUs, $array_workers workers, $array_mem, $array_time"
if [[ -n $max_running ]]; then
    echo "Scan array: $array_id (0-$((shard_count - 1)), maximum $max_running concurrent)"
else
    echo "Scan array: $array_id (0-$((shard_count - 1)), no user concurrency cap)"
fi
echo "Expansion coordinator job: $coordinator_id"
echo "The coordinator will continue expansion rounds and finalize when needed."
echo "Run directory: $run_dir"
echo "Scheduler/resource logs: $log_dir"
