#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=research
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=logs/e0_02_xyz_n_k8_countweighted/%j.out
#SBATCH --error=logs/e0_02_xyz_n_k8_countweighted/%j.err
set -eo pipefail
name=e0_02_xyz_n_k8_countweighted
mode=${1:?Specify test, overfit-one, overfit-ten, smoke, pilot, full, or evaluate}
shift
case "$mode" in
    test) resources=(--time=00:30:00) ;;
    overfit-one|overfit-ten|smoke) resources=(--gres=gpu:1 --time=01:00:00) ;;
    evaluate) resources=(--gres=gpu:1 --time=08:00:00) ;;
    pilot|full) resources=(--gres=gpu:1 --time=3-00:00:00) ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
log="logs/$name"
base="results/e0/$name/seed_42"
event() {
    (
        flock -x 9
        printf '| %s | E0-02 | %s | %s | %s | [run](%s) | [out](%s/%s.out) · [err](%s/%s.err) |\n' \
            "$(date -u +%FT%TZ)" "$job" "$mode" "$1" "$base/$mode-$job" "$log" "$job" "$log" "$job" >> EXPERIMENTS.md
    ) 9>"$log/tracker.lock"
}
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    cd "$(dirname "$0")"
    mkdir -p "$log"
    if [[ -n ${AFTER_JOB:-} ]]; then
        [[ $AFTER_JOB =~ ^[0-9]+$ ]] || { echo "AFTER_JOB must be a Slurm job ID" >&2; exit 2; }
        resources+=(--dependency="afterok:$AFTER_JOB" --kill-on-invalid-dep=yes)
    fi
    job=$(sbatch --parsable --chdir="$PWD" --job-name="e002-$mode" "${resources[@]}" "$PWD/$(basename "$0")" "$mode" "$@")
    job=${job%%;*}
    event Queued
    echo "Submitted $mode job $job"
    exit 0
fi
cd "${SLURM_SUBMIT_DIR:?}"
job=$SLURM_JOB_ID
out="$base/$mode-$job"
event Running
finished=false
finish() {
    rc=$?
    if ((rc)); then event "Failed ($rc)"; elif [[ $finished == true ]]; then event Completed; else event Interrupted; fi
}
trap finish EXIT
trap 'exit 143' TERM
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hpnet_l40s
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
if [[ $mode == test ]]; then
    mkdir -p "$out"
    srun python -m unittest discover -s tests -p 'test_e0_00_audit.py' -v 2>&1 | tee "$out/audit-tests.log"
    srun python -m unittest discover -s tests -p 'test_sp_*.py' -v 2>&1 | tee "$out/baseline-tests.log"
    srun python -m unittest discover -s tests -p 'test_e0_02.py' -v 2>&1 | tee "$out/weighted-tests.log"
    finished=true
    exit 0
fi
srun python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'
if [[ $mode == evaluate ]]; then
    srun python -u -m experiments.e0_02.evaluate --output "$out" "$@"
    finished=true
    exit 0
fi
srun python -u -m experiments.e0_02.train --config "configs/e0/$name.yaml" --mode "$mode" --output "$out"
srun python -u -m experiments.e0_02.evaluate --checkpoint "$out/best_checkpoint.pt" --split selection --output "$out/reproduction"
if [[ $mode == pilot || $mode == full ]]; then
    srun python -u -m experiments.e0_02.evaluate --checkpoint "$out/best_checkpoint.pt" --split val --output "$out/full_validation"
fi
if [[ $mode == full ]]; then
    srun python -u -m experiments.e0_02.evaluate --checkpoint "$out/best_checkpoint.pt" --split test --output "$out/held_out_test"
    srun python -u -m experiments.e0_02.compare --run "$out"
fi
finished=true
