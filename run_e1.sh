#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=research
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -eo pipefail
variant=${1:?Specify E1-01, E1-04, or E1-05}
mode=${2:?Specify stage}
shift 2
case "$variant" in
    E1-01) name=e1_01_pca_late ;;
    E1-04) name=e1_04_allgeom_late ;;
    E1-05) name=e1_05_fusion_control ;;
    *) exit 2 ;;
esac
if [[ ${1:-} == --seed ]]; then
    [[ ${2:-} == 42 ]] || { echo "Frozen protocol requires seed 42" >&2; exit 2; }
    shift 2
fi
resources=(--mem=8G)
case "$mode" in
    test) resources+=(--time=00:30:00) ;;
    overfit-one|overfit-ten|smoke) resources+=(--gres=gpu:1 --time=01:00:00) ;;
    evaluate|pilot|full) resources=(--mem=24G --gres=gpu:1 --time=2-00:00:00) ;;
    *) exit 2 ;;
esac
if [[ $mode != evaluate && $# != 0 ]]; then exit 2; fi
log="logs/$name"
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    cd "$(dirname "$0")"
    mkdir -p "$log"
    if [[ -n ${AFTER_JOB:-} ]]; then resources+=(--dependency="afterok:$AFTER_JOB" --kill-on-invalid-dep=yes); fi
    exec sbatch --chdir="$PWD" --job-name="$name-$mode" --output="$log/%j.out" --error="$log/%j.err" \
        "${resources[@]}" "$PWD/run_e1.sh" "$variant" "$mode" "$@"
fi
cd "${SLURM_SUBMIT_DIR:?}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hpnet_l40s
set -u
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
out="results/e1/$name/seed_42/$mode-$SLURM_JOB_ID"
if [[ $mode == test ]]; then
    for pattern in 'test_sp_*.py' 'test_e1_*.py' test_e0_02.py test_e0_00_audit.py; do
        srun python -m unittest discover -s tests -p "$pattern" -v
    done
    exit 0
fi
if [[ $mode == evaluate ]]; then
    srun python -m experiments.e1.evaluate --output "$out" --expect-experiment "$name" "$@"
    exit 0
fi
srun python -u -m experiments.e1.train --config "configs/e1/$name.yaml" --mode "$mode" --output "$out"
eval_args=(--checkpoint "$out/best_checkpoint.pt" --expect-experiment "$name")
srun python -u -m experiments.e1.evaluate "${eval_args[@]}" --split selection --output "$out/reproduction"
if [[ $mode == full || $mode == pilot ]]; then
    srun python -u -m experiments.e1.evaluate "${eval_args[@]}" --split val --output "$out/full_validation"
fi
if [[ $mode == full ]]; then
    srun python -u -m experiments.e1.evaluate "${eval_args[@]}" --split val --parent-bandwidth --output "$out/parent_bandwidth_validation"
fi
