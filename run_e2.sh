#!/usr/bin/env bash
# CPU tests run locally in the parent environment.
set -euo pipefail
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    cd "$(dirname "$0")"
fi
# Slurm runs a copy of this script from its spool. Use the job's working directory.
if [[ ! -f configs/e2/e2_00_prediction_geometry_audit.yaml ]]; then
    echo "E2-00 must run from the HPNet_GIA repository root." >&2
    exit 2
fi
stage=${1:?expected test, replay, smoke, cache or audit}
shift
python_bin=${E2_PYTHON:-/data/users/wm-sharath/conda/envs/hpnet_l40s/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
if [[ $stage == test ]]; then
    "$python_bin" -m unittest discover -s tests/e2 -v
    for pattern in 'test_sp_*.py' 'test_e1_*.py' test_e0_02.py test_e0_00_audit.py test_early_geom_fusion.py test_local_surface_variation.py test_multiscale_fusion.py; do
        "$python_bin" -m unittest discover -s tests -p "$pattern" -v
    done
    exit 0
fi
case "$stage" in replay|smoke|audit|cache) ;; *) exit 2 ;; esac
args=()
dry=false
for arg in "$@"; do
    if [[ $arg == --dry-run ]]; then dry=true; else args+=("$arg"); fi
done
command=("$python_bin" -m scripts.cache_sp_e2_predictions "$stage" "${args[@]}")
log=logs/e2/e2_00_prediction_geometry_audit
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    mkdir -p "$log"
    job=(sbatch --parsable --chdir="$PWD" --partition=gpu --qos=research --gres=gpu:nvidia_l40s:1 --cpus-per-task=2
         --mem="${E2_MEM:-12G}" --time="${E2_TIME:-00:20:00}" --job-name="E2-00-$stage"
         --output="$log/%j.out" --error="$log/%j.err")
    if [[ -n ${AFTER_JOB:-} ]]; then job+=(--dependency="afterok:$AFTER_JOB" --kill-on-invalid-dep=yes); fi
    job+=(-- "$PWD/run_e2.sh" "$stage" "${args[@]}")
    if "$dry"; then printf '%q ' "${job[@]}"; printf '\n'; exit 0; fi
    exec "${job[@]}"
fi
if "$dry"; then printf '%q ' "${command[@]}"; printf '\n'; exit 0; fi
exec "${command[@]}"
