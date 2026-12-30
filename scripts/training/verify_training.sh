#!/usr/bin/env bash
# Check that residue-TAE training arrays completed cleanly. Run on the Biowulf
# interactive node from the repository root, before or after the clustering
# prepare job moves a run into analysis/temp_models/.
#
# Usage: ./scripts/training/verify_training.sh RUN_ID...
#
# A run is "ok" when it has 66 checkpoint .pth/.json pairs (in models/ or in its
# run folder's checkpoints/) and, for every member 0-65, its latest training
# attempt (the highest job ID among residue_<job>_<member>.out, so that members
# resubmitted with RESIDUE_RUN_ID replace their failed attempts) COMPLETED with
# no traceback in its .err log. Prints one line per run; exits 1 if any run is
# not ok.
set -uo pipefail
(( $# )) || { sed -n '2,11p' "$0"; exit 2; }
root=$(realpath -- "$(dirname -- "${BASH_SOURCE[0]}")/../..")
cd -- "$root" || exit 2
source "$root/scripts/lib/biowulf_env.sh" || exit 2
aiarr_activate_biowulf_env || exit $?
python_executable=$CONDA_PREFIX/bin/python
shopt -s nullglob
status=0
for run in "$@"; do
    logs=models/residue_array_logs/$run
    folder=$("$python_executable" "$root/scripts/model_artifacts/resolve_run_path.py" \
        --model-prefix "protein_tae_$run" --existing-only) || exit 2
    pth_files=(models/protein_tae_"${run}"_*.pth)
    json_files=(models/protein_tae_"${run}"_*.json)
    if [[ -n $folder ]]; then
        pth_files+=("$folder"/checkpoints/protein_tae_"${run}"_*.pth)
        json_files+=("$folder"/checkpoints/protein_tae_"${run}"_*.json)
    fi
    pth=${#pth_files[@]}
    json=${#json_files[@]}
    # latest attempt of each member: job_member with the highest job ID
    latest=
    out_files=("$logs"/residue_*_*.out)
    if (( ${#out_files[@]} )); then
        latest=$(printf '%s\n' "${out_files[@]}" | sed 's/.*residue_\([0-9]*\)_\([0-9]*\)[.]out$/\2 \1/' |
                 sort -k1,1n -k2,2n | awk '{job[$1] = $2} END {for (m in job) print job[m] "_" m}' | sort -t_ -k2,2n)
    fi
    attempts=$(grep -c . <<< "$latest")
    tracebacks=0
    for task in $latest; do
        grep -q -i traceback "$logs/residue_$task.err" 2>/dev/null && tracebacks=$((tracebacks + 1))
    done
    states=$( (( attempts )) && sacct -X -n -P -j "$(paste -sd, <<< "$latest")" -o State | sort | uniq -c | tr -s ' ' | tr '\n' ';' )
    verdict=ok
    [[ $pth == 66 && $json == 66 && $attempts == 66 && $tracebacks == 0 && $states == " 66 COMPLETED;" ]] ||
        { verdict=INCOMPLETE; status=1; }
    echo "$run pth=$pth json=$json tracebacks=$tracebacks states=[$states] $verdict"
done
exit $status
