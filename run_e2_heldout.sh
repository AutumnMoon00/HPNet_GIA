#!/usr/bin/env bash
set -euo pipefail
if [[ -z ${SLURM_JOB_ID:-} ]]; then cd "$(dirname "$0")"; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python_bin=${E2_PYTHON:-/data/users/wm-sharath/conda/envs/hpnet_l40s/bin/python}
exec "$python_bin" -m scripts.e2_heldout "$@"
