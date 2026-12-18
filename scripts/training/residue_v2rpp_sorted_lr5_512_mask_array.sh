#!/usr/bin/env bash
#SBATCH --job-name=residue-mask
#SBATCH --partition=gpu
#SBATCH --time=10-00:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G

set -euo pipefail

ensemble_size=66

usage() {
    cat <<'EOF'
Usage:
  ./scripts/training/residue_v2rpp_sorted_lr5_512_mask_array.sh \
      MODEL_START MODEL_END MAX_RUNNING MASK_PROBABILITY [MAX_EPOCHS]

Submit deterministic residue-TAE ensemble members as a Biowulf GPU Slurm array.
The complete 66-member ensemble uses MODEL_START=0 and MODEL_END=65.

Optional environment variables:
  RESIDUE_RUN_ID  Reuse an ensemble run ID, primarily when resubmitting failed members.
  RESIDUE_STATE   Training profile: active (default; v2rpp_arr2dp_hmr, exclusion
                  1000, PMA r 5, batch 512, learning rate 5e-4) or basal
                  (basal_arr2_hmr, exclusion 400, PMA r 3, batch 256, learning
                  rate 4e-4), both the deposited fixed-split settings; or the
                  basal comparison profiles basal_batch512 (basal with batch 512)
                  and basal_active_model (basal data and exclusion 400 with the
                  active model settings: PMA r 5, batch 512, learning rate 5e-4);
                  or basal_arr3 (beta-arrestin 2, basal_arr3_hmr, with the basal
                  settings and its 60-residue tail). Every profile sets the tail
                  token count, which the training checks against the target's
                  first tail residue.

MAX_EPOCHS defaults to 250. A mask probability of 0 selects the established
unmasked decoder-input and full-reconstruction-loss path.

Examples:
  ./scripts/training/residue_v2rpp_sorted_lr5_512_mask_array.sh 0 65 66 0.3
  ./scripts/training/residue_v2rpp_sorted_lr5_512_mask_array.sh 0 65 66 0.3 200
  RESIDUE_RUN_ID=20260913_120000 ./scripts/training/residue_v2rpp_sorted_lr5_512_mask_array.sh 17 17 1 0.3 200
  RESIDUE_STATE=basal ./scripts/training/residue_v2rpp_sorted_lr5_512_mask_array.sh 0 65 66 0.1 200
EOF
}

die() {
    echo "$*" >&2
    exit 2
}

require_compute_node() {
    local short_hostname
    [[ -n ${SLURM_JOB_ID:-} ]] || \
        die "Run this wrapper from an allocated Biowulf compute node."
    short_hostname=$(hostname -s)
    [[ $short_hostname == cn* ]] || \
        die "Expected a Biowulf compute node (cn*), found: $short_hostname"
}

validate_mask_probability() {
    local probability=$1
    [[ $probability =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]] || \
        die "MASK_PROBABILITY must be a decimal between 0 and 1."
    awk -v probability="$probability" \
        'BEGIN { exit !(probability >= 0 && probability <= 1) }' || \
        die "MASK_PROBABILITY must be between 0 and 1."
}

validate_max_epochs() {
    [[ $1 =~ ^[1-9][0-9]*$ ]] || die "MAX_EPOCHS must be a positive integer."
}

# Per-state target and hyperparameters; everything else is shared.
resolve_state_profile() {
    case $1 in
        active)
            state_args=(--target v2rpp_arr2dp_hmr --exclusion 1000 --r 5
                        --batch_size 512 --lr 5e-4 --num_residues 62)
            ;;
        basal)
            state_args=(--target basal_arr2_hmr --exclusion 400 --r 3
                        --batch_size 256 --lr 4e-4 --num_residues 62)
            ;;
        basal_batch512)
            state_args=(--target basal_arr2_hmr --exclusion 400 --r 3
                        --batch_size 512 --lr 4e-4 --num_residues 62)
            ;;
        basal_active_model)
            state_args=(--target basal_arr2_hmr --exclusion 400 --r 5
                        --batch_size 512 --lr 5e-4 --num_residues 62)
            ;;
        basal_arr3)
            # beta-arrestin 2, basal: the basal settings with its 60-residue tail (350-409)
            state_args=(--target basal_arr3_hmr --exclusion 400 --r 3
                        --batch_size 256 --lr 4e-4 --num_residues 60)
            ;;
        *)
            die "RESIDUE_STATE must be active, basal, basal_batch512, basal_active_model, or basal_arr3, found: $1"
            ;;
    esac
}

positive_mask_probability() {
    awk -v probability="$1" 'BEGIN { exit !(probability > 0) }'
}

resolve_masked_training_args() {
    training_mode_args=(
        --decoder_input_mode masked_input
        --decoder_mask_prob "$1"
        --decoder_mask_granularity feature
        --reconstruction_loss masked_only
        --masked_loss_factor 1.0
    )
}

if [[ ${1:-} == "__mask_probability_probe__" ]]; then
    (( $# == 2 )) || die "Internal error: invalid mask-probability probe arguments."
    validate_mask_probability "$2"
    printf '%s\n' "$2"
    exit 0
fi

if [[ ${1:-} == "__max_epochs_probe__" ]]; then
    (( $# == 2 )) || die "Internal error: invalid max-epochs probe arguments."
    validate_max_epochs "$2"
    printf '%s\n' "$2"
    exit 0
fi

if [[ ${1:-} == "__training_mode_probe__" ]]; then
    (( $# == 2 )) || die "Internal error: invalid training-mode probe arguments."
    validate_mask_probability "$2"
    if positive_mask_probability "$2"; then
        resolve_masked_training_args "$2"
        printf '%s\n' "${training_mode_args[@]}"
    fi
    exit 0
fi

if [[ ${1:-} == "__state_profile_probe__" ]]; then
    (( $# == 2 )) || die "Internal error: invalid state-profile probe arguments."
    resolve_state_profile "$2"
    printf '%s\n' "${state_args[@]}"
    exit 0
fi

if [[ ${1:-} == "__submission_context_probe__" ]]; then
    (( $# == 1 )) || die "Internal error: invalid submission-context probe arguments."
    require_compute_node
    exit 0
fi

if [[ -z ${SLURM_ARRAY_TASK_ID:-} ]]; then
    (( $# == 4 || $# == 5 )) || {
        usage >&2
        exit 2
    }
    require_compute_node
    command -v sbatch >/dev/null 2>&1 || \
        die "sbatch is unavailable in this Biowulf allocation."

    script_path=$(realpath -- "${BASH_SOURCE[0]}")
    script_dir=$(dirname -- "$script_path")
    project_root=$(realpath -- "$script_dir/../..")
    training_script=$project_root/scripts/training/train_tae_residue_tokens.py
    [[ -f $training_script ]] || die "Training script not found: $training_script"

    model_start=$1
    model_end=$2
    max_running=$3
    mask_probability=$4
    max_epochs=${5:-250}
    [[ $model_start =~ ^[0-9]+$ && $model_end =~ ^[0-9]+$ ]] || \
        die "MODEL_START and MODEL_END must be non-negative integers."
    [[ $max_running =~ ^[1-9][0-9]*$ ]] || \
        die "MAX_RUNNING must be a positive integer."
    (( model_start <= model_end )) || die "MODEL_START must not exceed MODEL_END."
    (( model_end < ensemble_size )) || \
        die "MODEL_END must be less than $ensemble_size."
    validate_mask_probability "$mask_probability"
    validate_max_epochs "$max_epochs"
    state=${RESIDUE_STATE:-active}
    resolve_state_profile "$state"

    run_id=${RESIDUE_RUN_ID:-$(date +%Y%m%d_%H%M%S)}
    [[ $run_id =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || \
        die "RESIDUE_RUN_ID contains unsupported characters: $run_id"
    log_dir=$project_root/models/residue_array_logs/$run_id
    mkdir -p -- "$log_dir"

    submission_id=$(sbatch --parsable \
        --array="${model_start}-${model_end}%${max_running}" \
        --job-name="residue_${run_id}" \
        --output="$log_dir/residue_%A_%a.out" \
        --error="$log_dir/residue_%A_%a.err" \
        "$script_path" "$run_id" "$project_root" "$mask_probability" "$max_epochs" "$state")

    echo "Submitted GPU array $submission_id for ensemble members $model_start-$model_end."
    echo "Run ID: $run_id"
    echo "State profile: $state"
    echo "Decoder mask probability: $mask_probability"
    echo "Maximum epochs: $max_epochs"
    echo "Maximum concurrent A100 jobs: $max_running"
    echo "Scheduler logs: $log_dir"
    echo "Model prefix: $project_root/models/protein_tae_${run_id}_<index>"
    exit 0
fi

(( $# == 5 )) || \
    die "Internal error: the shared run ID, project root, mask probability, maximum epochs, and state were not passed to the array task."
model_index=$SLURM_ARRAY_TASK_ID
run_id=$1
project_root=$2
mask_probability=$3
max_epochs=$4
state=$5
resolve_state_profile "$state"
[[ $model_index =~ ^[0-9]+$ ]] || die "Invalid Slurm array index: $model_index"
(( model_index < ensemble_size )) || die "Array index must be less than $ensemble_size."
[[ $run_id =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || \
    die "Invalid shared run ID: $run_id"
validate_mask_probability "$mask_probability"
validate_max_epochs "$max_epochs"
[[ -d $project_root ]] || die "Project root is unavailable on this node: $project_root"
project_root=$(realpath -- "$project_root")
training_script=$project_root/scripts/training/train_tae_residue_tokens.py
[[ -f $training_script ]] || die "Training script not found: $training_script"

source "$project_root/scripts/lib/biowulf_env.sh"
aiarr_activate_biowulf_env

export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
cd -- "$project_root"

echo "[$(date --iso-8601=seconds)] Starting model $model_index on $(hostname)"
echo "Run ID: $run_id"
echo "State profile: $state ${state_args[*]}"
echo "Decoder mask probability: $mask_probability"
echo "Maximum epochs: $max_epochs"
echo "Python: $(command -v python)"
python -c "import sys, torch; print(sys.version); print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); raise SystemExit(0 if torch.cuda.is_available() else 'CUDA is unavailable in this GPU array task')"

training_command=(
    python "$training_script"
    "${state_args[@]}"
    --use_sorted
    --d_model 128
    --num_layers_s 4
    --readout pma
    --num_models "$ensemble_size"
    --model_index "$model_index"
    --run_id "$run_id"
    --train_shuffle
    --max_epochs "$max_epochs"
)
if positive_mask_probability "$mask_probability"; then
    resolve_masked_training_args "$mask_probability"
    training_command+=("${training_mode_args[@]}")
fi
exec "${training_command[@]}"
