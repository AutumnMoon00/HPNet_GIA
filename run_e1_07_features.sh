#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=research
#SBATCH --ntasks=1
set -eo pipefail
mode=${1:?Specify test, smoke, or full}
[[ $# == 1 ]] || exit 2
case "$mode" in
    test|smoke) cpus=2; limit=00:20:00; mem=5G ;;
    full) cpus=${E1_07_WORKERS:-8}; limit=${E1_07_TIME:-01:00:00}; mem=${E1_07_MEM:-12G} ;;
    *) exit 2 ;;
esac
cd "$(dirname "$0")"
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    log=logs/e1_07_feature_audit
    mkdir -p "$log"
    deps=()
    if [[ -n ${AFTER_JOB:-} ]]; then deps+=(--dependency="afterok:$AFTER_JOB" --kill-on-invalid-dep=yes); fi
    exec sbatch --chdir="$PWD" --job-name="e1-07-features-$mode" --output="$log/%j.out" --error="$log/%j.err" \
        --mem="$mem" --cpus-per-task="$cpus" --time="$limit" "${deps[@]}" "$PWD/run_e1_07_features.sh" "$mode"
fi
cd "${SLURM_SUBMIT_DIR:?}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hpnet_l40s
set -u
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
if [[ $mode == test ]]; then
    exec srun python -m unittest discover -s tests -p test_local_surface_variation.py -v
fi
srun python -u -m scripts.prepare_sp_e1_07_features --mode "$mode" --run-id "$mode-$SLURM_JOB_ID" --workers "$SLURM_CPUS_PER_TASK"
audit="results/e1/e1_07_feature_audit/$mode-$SLURM_JOB_ID"
exec srun python -m scripts.verify_sp_e1_07_audit --audit "$audit" --output "$audit/verification"
