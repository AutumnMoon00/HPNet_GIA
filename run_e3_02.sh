#!/usr/bin/env bash
set -euo pipefail
if [[ -z ${SLURM_JOB_ID:-} ]]; then cd "$(dirname "$0")"; fi
[[ -f configs/e3/e3_02_boundary_normal_smoothness.yaml ]] || { echo "Run E3-02 from repository root" >&2; exit 2; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python_bin=${E3_PYTHON:-/data/users/wm-sharath/conda/envs/hpnet_l40s/bin/python}
stage=${1:?expected test, evaluate, replay or compare}
shift
case "$stage" in test|evaluate|replay|compare) ;; *) exit 2;; esac
export E3_02_WORKERS="${E3_02_WORKERS:-8}"
args=(); dry=false; local_run=false
for arg in "$@"; do
    case "$arg" in --dry-run) dry=true;; --local) local_run=true;; *) args+=("$arg");; esac
done
command=("$python_bin" -m scripts.complete_sp_e3 "$stage" --workers "$E3_02_WORKERS" "${args[@]}")
if [[ $stage == evaluate || $stage == replay ]] && [[ -z ${SLURM_JOB_ID:-} ]] && ! "$local_run"; then
    "${command[@]}" --dry-run
    log=logs/e3/e3_02_boundary_normal_smoothness
    job=(sbatch --parsable --chdir="$PWD" --partition="${E3_02_PARTITION:-gpu}" --qos="${E3_02_QOS:-research}"
         --cpus-per-task="$E3_02_WORKERS" --mem="${E3_02_MEM:-12G}" --time="${E3_02_TIME:-01:00:00}"
         --job-name="E3-02-$stage" --output="$log/%j.out" --error="$log/%j.err" -- "$PWD/run_e3_02.sh" "$stage" "${args[@]}")
    if "$dry"; then printf '%q ' "${job[@]}"; printf '\n'; exit 0; fi
    mkdir -p "$log"; exec "${job[@]}"
fi
if "$dry"; then exec "${command[@]}" --dry-run; fi
exec "${command[@]}"
