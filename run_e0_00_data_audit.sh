#!/bin/bash -l
#SBATCH --job-name=e0_00_data_audit
#SBATCH --output=logs/e0_00_data_audit/%j.out
#SBATCH --error=logs/e0_00_data_audit/%j.err
#SBATCH --qos=research
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -eo pipefail
name=e0_00_data_audit
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    # Slurm opens its log files before executing the job.
    cd "$(dirname "$0")"
    mkdir -p "logs/$name"
    exec sbatch --chdir="$PWD" "$PWD/run_e0_00_data_audit.sh" "$@"
fi
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
log_dir="logs/$name"
job=$SLURM_JOB_ID
mode=${1:-full}
case "$mode" in
    full)
        out="results/e0/$name"
        args=()
        ;;
    sample)
        out="results/e0/${name}_samples/$job"
        args=(--sample-per-split 34)
        ;;
    *) echo "Usage: bash run_e0_00_data_audit.sh [full|sample]" >&2; exit 2 ;;
esac
mkdir -p results/e0
# Reserve the standard location for the first full run. Keep reruns separate.
if [[ $mode == full ]] && ! mkdir "results/e0/.${name}_first_run" 2>/dev/null; then
    out="results/e0/${name}_runs/$job"
fi
event() {
    (
        flock -x 9
        printf '| %s | E0-00 | %s | %s | %s | [%s](%s) | [out](%s/%s.out) · [err](%s/%s.err) |\n' \
            "$(date -u +%FT%TZ)" "$job" "$mode" "$1" "$job" "$out" "$log_dir" "$job" "$log_dir" "$job" >> EXPERIMENTS.md
    ) 9>"$log_dir/tracker.lock"
}
finish() {
    rc=$?
    if (( rc == 0 )); then event "Audit finished"; else event "Failed (exit $rc)"; fi
}
event "Running"
trap finish EXIT

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-hpnet_l40s}"
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
echo "Job $job, $mode audit, output $out"
srun python -m unittest discover -s tests -p test_e0_00_audit.py -v
srun python -u -m scripts.audit_superpoint_dataset --output-dir "$out" "${args[@]}"
