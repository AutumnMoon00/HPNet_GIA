#!/usr/bin/env bash
# Slurm executes a spool copy from the submitted repository working directory.
set -euo pipefail
if [[ -z ${SLURM_JOB_ID:-} ]]; then cd "$(dirname "$0")"; fi
[[ -f configs/e2/e2_05_oracle_analytic.yaml ]] || { echo "Run E2-05 from the repository root." >&2; exit 2; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python_bin=${E2_PYTHON:-/data/users/wm-sharath/conda/envs/hpnet_l40s/bin/python}
stage=${1:?expected test, smoke, evaluate or replay}
shift
if [[ $stage == test ]]; then
    "$python_bin" -m unittest discover -s tests/e2_05 -v
    exec bash run_e2_04.sh test
fi
case "$stage" in smoke|evaluate|replay) ;; *) exit 2 ;; esac
args=()
dry=false
for arg in "$@"; do
    if [[ $arg == --dry-run ]]; then dry=true; else args+=("$arg"); fi
done
oracle=false
split_val=false
for ((i=0; i<${#args[@]}; i++)); do
    if [[ ${args[i]} == --oracle ]]; then oracle=true; fi
    if [[ ${args[i]} == --split && ${args[i+1]:-} == val ]]; then split_val=true; fi
done
if ! "$oracle" || ! "$split_val"; then
    echo "E2-05 requires --oracle --split val." >&2
    exit 2
fi
workers=${E2_05_WORKERS:-1}
command=("$python_bin" -m scripts.sweep_sp_e2_oracle "$stage" --workers "$workers" "${args[@]}")
if [[ $stage != smoke && -z ${SLURM_JOB_ID:-} ]]; then
    log=logs/e2/e2_05_oracle_analytic
    job=(sbatch --parsable --chdir="$PWD" --partition=gpu --qos=research --cpus-per-task="$workers"
         --mem="${E2_05_MEM:-12G}" --time="${E2_05_TIME:-01:00:00}" --job-name="E2-05-$stage"
         --output="$log/%j.out" --error="$log/%j.err" -- "$PWD/run_e2_05.sh" "$stage" "${args[@]}")
    if "$dry"; then printf '%q ' "${job[@]}"; printf '\n'; exit 0; fi
    mkdir -p "$log"
    exec "${job[@]}"
fi
if "$dry"; then printf '%q ' "${command[@]}"; printf '\n'; exit 0; fi
exec "${command[@]}"
