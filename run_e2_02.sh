#!/usr/bin/env bash
# Slurm executes a spool copy from the submitted repository working directory.
set -euo pipefail
if [[ -z ${SLURM_JOB_ID:-} ]]; then cd "$(dirname "$0")"; fi
[[ -f configs/e2/e2_02_member_mean_affinity.yaml ]] || { echo "Run E2-02 from the repository root." >&2; exit 2; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python_bin=${E2_PYTHON:-/data/users/wm-sharath/conda/envs/hpnet_l40s/bin/python}
stage=${1:?expected test, smoke, sweep, replay or compare}
shift
if [[ $stage == test ]]; then
    "$python_bin" -m unittest discover -s tests/e2_02 -v
    exec bash run_e2_01.sh test
fi
case "$stage" in smoke|sweep|replay|compare) ;; *) exit 2 ;; esac
args=()
dry=false
for arg in "$@"; do
    if [[ $arg == --dry-run ]]; then dry=true; else args+=("$arg"); fi
done
workers=${E2_02_WORKERS:-1}
command=("$python_bin" -m scripts.sweep_sp_e2_members "$stage" --workers "$workers" "${args[@]}")
if [[ $stage != smoke && -z ${SLURM_JOB_ID:-} ]]; then
    log=logs/e2/e2_02_member_mean_affinity
    job=(sbatch --parsable --chdir="$PWD" --partition=gpu --qos=research --cpus-per-task="$workers"
         --mem="${E2_02_MEM:-12G}" --time="${E2_02_TIME:-01:00:00}" --job-name="E2-02-$stage"
         --output="$log/%j.out" --error="$log/%j.err" -- "$PWD/run_e2_02.sh" "$stage" "${args[@]}")
    if "$dry"; then printf '%q ' "${job[@]}"; printf '\n'; exit 0; fi
    mkdir -p "$log"
    exec "${job[@]}"
fi
if "$dry"; then printf '%q ' "${command[@]}"; printf '\n'; exit 0; fi
exec "${command[@]}"
