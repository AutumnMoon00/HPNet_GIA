# E2-07 · Plane-moment RMS optimization

E2-07 implementation and the 16-object CPU smoke passed. The approved full validation comparison is running as Slurm job 7496. Independent replay follows a successful evaluation. The method uses E2-03's locked sigma 0.3336180698571568, K 8, beta 0.25 and MeanShift bandwidth 0.7. [Implementation plan](E2-07_Implementation_Plan.md) · [Smoke receipt](../results/e2/e2_07_plane_moment_rms/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-f6ac86d8/smoke.json)

The standalone kernel constructs the original-row float64 population centroid and full covariance, then replaces each plane column's explicit mean squared residual with the exact normal-direction variance plus squared centroid distance. Non-plane columns use the existing E2-03 member RMS kernel on the same valid source rows. The Gaussian, graph, spectral and fusion policies are inherited. [Moment kernel](../utils/sp_plane_moment_rms.py) · [Adapter](../scripts/evaluate_sp_e2_plane_moments.py) · [Launcher](../run_e2_07.sh)

Four new E2-07 tests and 93 earlier regression tests passed. The preimplementation checksums matched for all earlier source, launcher, configuration and report files before the append-only tracker update.

## Smoke evidence

All 16 exact E2-03 and semantic control partitions and instance records matched their archived validation results. The moment path reproduced every E2-03 partition and mask, with mIoU 68.6103% on the fixtures. Non-plane q matched bit-for-bit. The maximum absolute mean-q and affinity error was 3.33e-16 for each. The maximum scaled geometry pair-distance error was 2.56e-13.

| Method | Smoke mIoU | Explicit point–candidate pairs | Plane node–candidate contractions | Standalone wall time |
|---|---:|---:|---:|---:|
| Exact E2-03 | 68.6103% | 6,037,007 | | 2.78 s |
| E2-07 moments | 68.6103% | 4,077,003 | 14,524 | 2.75 s |

The optimized path avoided 1,960,004 explicit point-to-plane evaluations. The standalone times include worker startup, warmup and cache reads, and the fixture is too small to establish a reliable end-to-end speedup. The paired diagnostics and fixed examples are saved with their digests. [Numerical comparison](../results/e2/e2_07_plane_moment_rms/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-f6ac86d8/diagnostic_summary.json) · [Examples](../results/e2/e2_07_plane_moment_rms/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-f6ac86d8/examples/)

## Commands

~~~bash
bash run_e2_07.sh test
E2_07_WORKERS=8 bash run_e2_07.sh smoke --split val
export E2_07_WORKERS=8 E2_07_MEM=12G E2_07_TIME=00:30:00
bash run_e2_07.sh evaluate --split val --dry-run
bash run_e2_07.sh evaluate --split val
bash run_e2_07.sh replay --split val --evaluation "$evaluation_json"
~~~

The proposed jobs use eight CPU workers and 12 GiB of RAM with a 30-minute time limit. The earlier held-out phase remains recorded separately.
