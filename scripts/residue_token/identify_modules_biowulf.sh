#!/usr/bin/env bash
# Submit identify_modules for one run as an A100 Slurm job. Run on the Biowulf
# interactive node from the repository root.
#
# Usage: ./scripts/residue_token/identify_modules_biowulf.sh RUN_ID TARGET EXCLUSION [PREPARE_JOB_ID]
#
# With PREPARE_JOB_ID (printed by frame_embedding_clustering_biowulf.sh), the job
# starts after that prepare job has moved the checkpoints into
# analysis/temp_models/<condition>/protein_tae_<RUN_ID>/; without it, the run folder must
# already hold checkpoints/. The job script is written to the run's slurm/
# folder and passed as a file, not with --wrap. Prints the job ID.
set -euo pipefail
(( $# >= 3 )) || { sed -n '2,11p' "$0"; exit 2; }
run=$1; target=$2; exclusion=$3; prepare=${4:-}
root=$(realpath -- "$(dirname -- "${BASH_SOURCE[0]}")/../..")
cd -- "$root"
source "$root/scripts/lib/biowulf_env.sh"
aiarr_activate_biowulf_env
python_executable=$CONDA_PREFIX/bin/python
folder=$("$python_executable" "$root/scripts/model_artifacts/resolve_run_path.py" \
    --model-prefix "protein_tae_$run" --target "$target")
[[ $folder == /* ]] || folder=$root/$folder
mkdir -p "$folder/slurm"
{
    cat <<'SCRIPT'
#!/bin/bash
set -euo pipefail
SCRIPT
    printf 'source %q\n' "$root/scripts/lib/biowulf_env.sh"
    printf 'aiarr_activate_biowulf_env\n'
    printf 'export PYTHONPATH=%q\n' "$root/src"
    printf 'cd -- %q\n' "$root"
    printf 'python scripts/residue_token/identify_modules.py --target %q --model_prefix %q --trajs 37 46 --exclusion %q\n' \
        "$target" "protein_tae_$run" "$exclusion"
} > "$folder/slurm/identify_modules.sbatch"
dependency=(); [[ -n $prepare ]] && dependency=(--dependency="afterok:$prepare")
sbatch --parsable ${dependency[@]+"${dependency[@]}"} --partition=gpu --gres=gpu:a100:1 --cpus-per-task=8 \
    --mem=24g --time=02:00:00 --job-name="identify_modules_$run" \
    --output="$folder/slurm/identify_modules_%j.out" --error="$folder/slurm/identify_modules_%j.err" \
    "$folder/slurm/identify_modules.sbatch"
