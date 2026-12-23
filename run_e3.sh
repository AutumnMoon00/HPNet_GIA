#!/usr/bin/env bash
# E3-00 runs locally on CPU; a Slurm spool copy uses the submitted cwd.
set -euo pipefail
if [[ -z ${SLURM_JOB_ID:-} ]]; then cd "$(dirname "$0")"; fi
[[ -f configs/e3/e3_00_boundary_graph_audit.yaml ]] || { echo "Run E3 from the repository root." >&2; exit 2; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python_bin=${E3_PYTHON:-/data/users/wm-sharath/conda/envs/hpnet_l40s/bin/python}
stage=${1:?expected test, audit, smoke or replay}
shift
case "$stage" in test|audit|smoke|replay) ;; *) echo "Unknown E3 stage: $stage" >&2; exit 2 ;; esac
export E2_PYTHON="$python_bin"
exec "$python_bin" -m scripts.audit_sp_e3 "$stage" --workers "${E3_WORKERS:-1}" "$@"
