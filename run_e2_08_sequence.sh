#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 E2_08_WORKERS=8
root=results/e2/e2_08_legacy_kernel/e1_07_allgeom_multiscale_late_localoff/seed_42
selection="$root/sweep-7749-b36d54d6/selection.json"
case "$1" in
 replay) bash run_e2_08.sh replay --split val --selection "$selection" ;;
 compare) replay=("$root"/replay-"$2"-*/replay.json); [[ ${#replay[@]} == 1 && -f ${replay[0]} ]]; bash run_e2_08.sh compare --split val --selection "$selection" --replay "${replay[0]}" ;;
 test) comparison=("$root"/compare-"$2"-*/E2_08_HANDOFF.json); [[ ${#comparison[@]} == 1 && -f ${comparison[0]} ]]; /data/users/wm-sharath/conda/envs/hpnet_l40s/bin/python -m scripts.e2_08_heldout --handoff "${comparison[0]}" --output "results/e2/held_out/e2_08-$SLURM_JOB_ID" --workers 8 ;;
 *) exit 2 ;;
esac
