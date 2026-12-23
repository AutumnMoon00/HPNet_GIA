#!/usr/bin/env bash
# Dedicated E3-01 entry point; the checksummed E3-00 launcher is unchanged.
set -euo pipefail
if [[ -z ${SLURM_JOB_ID:-} ]]; then cd "$(dirname "$0")"; fi
[[ -f configs/e3/e3_01_topology_smoothness.yaml ]] || { echo "Run E3-01 from the repository root." >&2; exit 2; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python_bin=${E3_PYTHON:-/data/users/wm-sharath/conda/envs/hpnet_l40s/bin/python}
stage=${1:?expected test, smoke, sweep, evaluate, replay or compare}
shift
case "$stage" in test|smoke|sweep|evaluate|replay|compare) ;; *) echo "Unknown E3-01 stage: $stage" >&2; exit 2 ;; esac
workers=${E3_01_WORKERS:-1}
args=()
dry=false
local_run=false
for arg in "$@"; do
    case "$arg" in
        --dry-run) dry=true ;;
        --local) local_run=true ;;
        *) args+=("$arg") ;;
    esac
done
export E2_PYTHON="$python_bin" E3_PYTHON="$python_bin"
command=("$python_bin" -m scripts.sweep_sp_e3 "$stage" --workers "$workers" "${args[@]}")
# Validate arguments in Python before submitting anything, including the test split guard.
if [[ $stage == sweep || $stage == evaluate || $stage == replay ]] && [[ -z ${SLURM_JOB_ID:-} ]] && ! "$local_run"; then
    "${command[@]}" --dry-run
    log=logs/e3/e3_01_topology_smoothness
    job=(sbatch --parsable --chdir="$PWD" --partition="${E3_01_PARTITION:-gpu}" --qos="${E3_01_QOS:-research}"
         --cpus-per-task="$workers" --mem="${E3_01_MEM:-12G}" --time="${E3_01_TIME:-01:00:00}"
         --job-name="E3-01-$stage" --output="$log/%j.out" --error="$log/%j.err" -- "$PWD/run_e3_01.sh" "$stage" "${args[@]}")
    # Propagate explicit CPU worker count to the spool copy through the environment.
    export E3_01_WORKERS="$workers"
    if "$dry"; then printf '%q ' "${job[@]}"; printf '\n'; exit 0; fi
    mkdir -p "$log"
    exec "${job[@]}"
fi
if "$dry"; then exec "${command[@]}" --dry-run; fi
exec "${command[@]}"
