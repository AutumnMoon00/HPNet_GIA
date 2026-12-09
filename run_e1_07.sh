#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=research
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
set -eo pipefail
variant=${1:?Specify E1-07 or E1-07-localoff}
mode=${2:?Specify stage}
shift 2
name=e1_07_allgeom_multiscale_late
case "$variant" in
    E1-07) ;;
    E1-07-localoff) name+=_localoff ;;
    *) exit 2 ;;
esac
if [[ ${1:-} == --seed ]]; then
    [[ ${2:-} == 42 ]] || exit 2
    shift 2
fi
resources=(--mem=8G --time=00:30:00)
case "$mode" in
    test) ;;
    compatibility|smoke|overfit-one|overfit-ten) resources+=(--gres=gpu:nvidia_l40s:1) ;;
    evaluate|compare|full|pilot) resources=(--gres=gpu:nvidia_l40s:1 --mem="${E1_07_MEM:-24G}" --time="${E1_07_TIME:-2-00:00:00}") ;;
    *) exit 2 ;;
esac
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    cd "$(dirname "$0")"
    log="logs/$name"
    mkdir -p "$log"
    if [[ -n ${AFTER_JOB:-} ]]; then resources+=(--dependency="afterok:$AFTER_JOB" --kill-on-invalid-dep=yes); fi
    exec sbatch --chdir="$PWD" --job-name="$variant-$mode" --output="$log/%j.out" --error="$log/%j.err" \
        "${resources[@]}" "$PWD/run_e1_07.sh" "$variant" "$mode" "$@"
fi
cd "${SLURM_SUBMIT_DIR:?}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hpnet_l40s
set -u
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
out="results/e1/$name/seed_42/$mode-$SLURM_JOB_ID"
case "$mode" in
    test)
        [[ $# == 0 ]] || exit 2
        for pattern in 'test_sp_*.py' 'test_e1_*.py' test_e0_02.py test_e0_00_audit.py test_early_geom_fusion.py test_local_surface_variation.py test_multiscale_fusion.py; do
            srun python -m unittest discover -s tests -p "$pattern" -v
        done
        exit 0 ;;
    compatibility)
        [[ $# == 0 ]] || exit 2
        runs=(e1_01_pca_late/seed_42/full-4972 e1_04_allgeom_late/seed_42/full-6634 e1_05_fusion_control/seed_42/full-4973)
        for run in "${runs[@]}"; do
            srun python -m experiments.e1.evaluate --checkpoint "results/e1/$run/best_checkpoint.pt" \
                --expect-experiment "${run%%/*}" --split selection --output "$out/${run%%/*}"
        done
        for run in results/e1/e1_06_allgeom_early/seed_42/{pilot,full}-*; do
            if [[ -f "$run/selection.json" ]]; then
                srun python -m experiments.e1_06.evaluate --checkpoint "$run/best_checkpoint.pt" \
                    --split selection --output "$out/e1_06_$(basename "$run")"
            fi
        done
        srun python -m experiments.e1_07.compatibility "$out"
        exit 0 ;;
    evaluate)
        exec srun python -m experiments.e1_07.evaluate --expect-experiment "$name" --output "$out" "$@" ;;
    compare)
        exec srun python -m experiments.e1_07.compare --expect-experiment "$name" --output "$out" "$@" ;;
esac
if [[ $# == 0 ]]; then
    if [[ -n ${E1_07_AUDIT:-} ]]; then
        set -- --local-audit "$E1_07_AUDIT"
    else
        shopt -s nullglob
        audits=(results/e1/e1_07_feature_audit/full-*/PASS)
        [[ ${#audits[@]} == 1 ]] || { echo "Specify --local-audit DIR for this run" >&2; exit 2; }
        set -- --local-audit "$(dirname "${audits[0]}")"
    fi
fi
[[ $# == 2 && $1 == --local-audit ]] || exit 2
srun python -u -m experiments.e1_07.train --config "configs/e1/$name.yaml" --mode "$mode" --output "$out" "$@"
args=(--expect-experiment "$name" --checkpoint "$out/best_checkpoint.pt")
srun python -m experiments.e1_07.evaluate "${args[@]}" --split selection --output "$out/reproduction"
if [[ $mode == pilot || $mode == full ]]; then
    srun python -m experiments.e1_07.evaluate "${args[@]}" --split val --output "$out/full_validation"
    if python -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["bandwidth"] != 0.5)' "$out/selection.json"; then
        ln -s full_validation "$out/parent_bandwidth_validation"
    else
        srun python -m experiments.e1_07.evaluate "${args[@]}" --parent-bandwidth --split val --output "$out/parent_bandwidth_validation"
    fi
fi
if [[ $mode == full ]]; then
    srun python -m experiments.e1_07.compare --run "$out" --split val --output "$out/vs_e1_04_val"
fi
