#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=research
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -eo pipefail

mode=${1:?Specify test, compatibility, overfit-one, overfit-ten, smoke, pilot, full, evaluate, or compare}
shift
if [[ ${1:-} == --seed ]]; then
    [[ ${2:-} == 42 ]] || { echo "Frozen protocol requires seed 42" >&2; exit 2; }
    shift 2
fi

name=e1_06_allgeom_early
resources=(--mem=8G --time=00:20:00)
case "$mode" in
    test) ;;
    compatibility|smoke|evaluate|compare) resources+=(--gres=gpu:nvidia_l40s:1) ;;
    overfit-one|overfit-ten) resources=(--mem=8G --time=01:00:00 --gres=gpu:nvidia_l40s:1) ;;
    pilot|full) resources=(--mem=24G --time=2-00:00:00 --gres=gpu:nvidia_l40s:1) ;;
    *) echo "Unknown E1-06 stage $mode" >&2; exit 2 ;;
esac
if [[ "$mode" != evaluate && "$mode" != compare && $# != 0 ]]; then
    echo "Unexpected arguments for $mode" >&2
    exit 2
fi

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    cd "$(dirname "$0")"
    log="logs/$name"
    mkdir -p "$log"
    if [[ -n ${AFTER_JOB:-} ]]; then
        resources+=(--dependency="afterok:$AFTER_JOB" --kill-on-invalid-dep=yes)
    fi
    exec sbatch --chdir="$PWD" --job-name="$name-$mode" --output="$log/%j.out" --error="$log/%j.err" \
        "${resources[@]}" "$PWD/run_e1_06.sh" "$mode" "$@"
fi

cd "${SLURM_SUBMIT_DIR:?}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hpnet_l40s
set -u
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
out="results/e1/$name/seed_42/$mode-$SLURM_JOB_ID"
case "$mode" in
    test)
        bash -n run_e1.sh
        for pattern in 'test_sp_*.py' 'test_e1_*.py' test_early_geom_fusion.py test_e0_02.py test_e0_00_audit.py; do
            srun python -m unittest discover -s tests -p "$pattern" -v
        done
        exit 0 ;;
    compatibility)
        for archived in e1_01_pca_late/seed_42/full-4972 e1_04_allgeom_late/seed_42/full-6634 e1_05_fusion_control/seed_42/full-4973; do
            srun python -m experiments.e1.evaluate --checkpoint "results/e1/$archived/best_checkpoint.pt" \
                --expect-experiment "${archived%%/*}" --split selection --output "$out/${archived%%/*}"
        done
        exit 0 ;;
    evaluate|compare)
        srun python -u -m "experiments.e1_06.$mode" "$@" --output "$out"
        exit 0 ;;
esac

srun python -u -m experiments.e1_06.train --mode "$mode" --output "$out"
checkpoint="$out/best_checkpoint.pt"
srun python -u -m experiments.e1_06.evaluate --checkpoint "$checkpoint" --split selection --output "$out/reproduction"
if [[ "$mode" == full || "$mode" == pilot ]]; then
    srun python -u -m experiments.e1_06.evaluate --checkpoint "$checkpoint" --split val --output "$out/full_validation"
fi
if [[ "$mode" == full ]]; then
    if python -c 'import json, sys; from pathlib import Path; sys.exit(json.loads(Path(sys.argv[1]).read_text())["bandwidth"] != 0.5)' "$out/selection.json"; then
        ln -s full_validation "$out/parent_bandwidth_validation"
    else
        srun python -u -m experiments.e1_06.evaluate --checkpoint "$checkpoint" --split val \
            --parent-bandwidth --output "$out/parent_bandwidth_validation"
    fi
    srun python -u -m experiments.e1_06.compare --run "$out" --split val --output "$out/vs_late_val"
fi
