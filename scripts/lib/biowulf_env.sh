#!/usr/bin/env bash
# Source this file, then call aiarr_activate_biowulf_env in the job's shell.
# AIARR_CONDA_SH selects a nonstandard Miniforge installation explicitly.

aiarr_conda_sh() {
    if [[ -n ${AIARR_CONDA_SH:-} ]]; then
        printf '%s\n' "$AIARR_CONDA_SH"
        return
    fi
    local username
    username=$(id -un) || {
        echo "Cannot determine the Biowulf OS username with id -un." >&2
        return 2
    }
    printf '/vf/users/%s/softs/miniforge3/etc/profile.d/conda.sh\n' "$username"
}

aiarr_activate_biowulf_env() {
    local conda_sh
    conda_sh=$(aiarr_conda_sh) || return
    if [[ ! -f $conda_sh || ! -r $conda_sh ]]; then
        printf 'Conda initialization script is missing or unreadable: %s\nSet AIARR_CONDA_SH to the installed conda.sh path.\n' "$conda_sh" >&2
        return 2
    fi
    source "$conda_sh" || {
        printf 'Failed to initialize Conda from: %s\n' "$conda_sh" >&2
        return 2
    }
    conda activate aiarrenv || {
        printf 'Failed to activate aiarrenv using: %s\n' "$conda_sh" >&2
        return 2
    }
}
