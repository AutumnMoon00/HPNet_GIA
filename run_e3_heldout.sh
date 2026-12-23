#!/usr/bin/env bash
set -euo pipefail
if [[ -z ${SLURM_JOB_ID:-} ]]; then cd "$(dirname "$0")"; fi
[[ -f configs/e3/e3_00_boundary_graph_audit.yaml ]] || { echo "Run E3 from repository root" >&2; exit 2; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python_bin=${E3_PYTHON:-/data/users/wm-sharath/conda/envs/hpnet_l40s/bin/python}
stage=${1:?expected freeze, evaluate or finalize}; shift
case "$stage" in freeze|evaluate|finalize) ;; *) exit 2;; esac
export E3_TEST_WORKERS="${E3_TEST_WORKERS:-8}"
args=(); dry=false; local_run=false
for arg in "$@"; do
    case "$arg" in --dry-run) dry=true;; --local) local_run=true;; *) args+=("$arg");; esac
done
command=("$python_bin" -m scripts.e3_heldout "$stage" --workers "$E3_TEST_WORKERS" "${args[@]}")
if [[ $stage == evaluate && -z ${SLURM_JOB_ID:-} ]] && ! "$local_run"; then
    "${command[@]}" --dry-run
    log=logs/e3/held_out
    job=(sbatch --parsable --chdir="$PWD" --partition="${E3_TEST_PARTITION:-gpu}" --qos="${E3_TEST_QOS:-research}"
         --cpus-per-task="$E3_TEST_WORKERS" --mem="${E3_TEST_MEM:-12G}" --time="${E3_TEST_TIME:-01:00:00}"
         --job-name="E3-heldout" --output="$log/%j.out" --error="$log/%j.err" -- "$PWD/run_e3_heldout.sh" "$stage" "${args[@]}")
    if "$dry"; then printf '%q ' "${job[@]}"; printf '\n'; exit 0; fi
    mkdir -p "$log"; exec "${job[@]}"
fi
if "$dry"; then exec "${command[@]}" --dry-run; fi
exec "${command[@]}"
