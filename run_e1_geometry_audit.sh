#!/bin/bash
#SBATCH --qos=research
#SBATCH --ntasks=1
#SBATCH --output=logs/e1_00_geometry_audit/%j.out
#SBATCH --error=logs/e1_00_geometry_audit/%j.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mode=${1:?Specify test, smoke, or full}
shift
case "$mode" in test|smoke|full) ;; *) exit 2 ;; esac
workers=1
args=("$@")
while (($#)); do
    case "$1" in
        --workers) workers=${2:?}; shift 2 ;;
        --resume) shift 2 ;;
        *) echo "Unexpected option $1" >&2; exit 2 ;;
    esac
done
[[ $workers =~ ^[1-9][0-9]*$ ]]
logs=logs/e1_00_geometry_audit
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    mkdir -p "$logs"
    exec sbatch --chdir="$PWD" --job-name="e100-$mode" --cpus-per-task="$workers" \
        --mem="${E1_MEM:-8G}" --time="${E1_TIME:-04:00:00}" "$PWD/run_e1_geometry_audit.sh" "$mode" "${args[@]}"
fi
event() {
    (flock -x 9
     printf '| %s | E1-00 | %s | %s | %s | [stdout](%s/%s.out) · [stderr](%s/%s.err) |\n' \
        "$(date -u +%FT%TZ)" "$SLURM_JOB_ID" "$mode" "$1" "$logs" "$SLURM_JOB_ID" "$logs" "$SLURM_JOB_ID" >> EXPERIMENTS.md
    ) 9>"$logs/tracker.lock"
}
event Running
trap 'rc=$?; if ((rc)); then event "Failed ($rc)"; else event Completed; fi' EXIT
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hpnet_l40s
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
if [[ $mode == test ]]; then
    for pattern in 'test_sp_*.py' test_e0_00_audit.py test_e0_02.py; do
        srun python -m unittest discover -s tests -p "$pattern" -v
    done
else
    srun python -u -m scripts.prepare_sp_e1_features "$mode" --run-id "$mode-$SLURM_JOB_ID" "${args[@]}"
fi
