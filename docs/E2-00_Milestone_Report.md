# E2-00 · Frozen predictions and geometry audit

**E2-00 passed on 9 December 2026.** The cached replay matched all 3,999 archived validation partitions and all 67,738 ground-truth instance records. Validation mIoU was **64.418139%** and known-type point accuracy was **82.225001%**, both matching E1-07-localoff. [Verified handoff](../results/e2/E2_00_HANDOFF-audit-7046-20604b6a.json)

The E2-00 implementation is additive. The new launcher, configuration, prediction reader, geometry kernels, audit and tests use the archived E1-07-localoff model. Its validation mIoU was 64.418139% on 3,999 objects. The selected epoch was 70 with MeanShift bandwidth 0.5. The checkpoint SHA256 is `4f4681e22ee5ffdfdc145685e216174adc3ebcc13da5836fd8245c4d48f37d99`. The implementation started on `exp-02` at `5cebb2278ed12ac15f77245061b0c91372242a6b`. [Plan](E2-00_Implementation_Plan.md) · [Parent selection](../results/e1/e1_07_allgeom_multiscale_late_localoff/seed_42/full-6995/selection.json)

## CPU verification

Four E2 test groups exercised decoder policies, transformed surface distances, sidecar corruption and restart, singleton and variable-size inference, node/row permutations, and label isolation. All 55 original E0/E1 regression tests passed through their existing discovery patterns. E2 tests live in a separate directory. A separate replay of the five archived validation exports (`40000`–`40004`) matched every original point-type prediction, ordered partition hash and all 98 GT instance rows. [Test log](../results/e2/cpu-tests-final.log)

The real-data CPU smoke used the first 12 frozen selection IDs. It verified 1,133 nodes and 120,000 original member rows with the production scalers and the thirteen-slot localoff adapter. Native-precision predictions survived the sidecar round trip. All parameters and buffers had SHA256 `5f766cba850781fd688b582be8fa3d7ab3dc67c2796aefb89be30082d2b65783` before and after the run. The temporary sidecars used 842,776 bytes. The 12-object loop took 0.96 seconds, including member reads, inference, cache verification and geometry diagnostics. [Smoke evidence](../results/e2/cpu-smoke-v1/cpu_smoke.json)

| CPU fixture candidate status | Nodes | Original points |
|---|---:|---:|
| Valid analytic prediction | 709 | 88,324 |
| Unsupported spline | 352 | 28,142 |
| Unverified cone layout | 60 | 3,352 |
| Invalid predicted radius | 12 | 182 |

The validation fixture includes object `42418`, where just 26 of 10,000 points were represented by valid analytic candidates. All 10,000 remained available for semantic clustering. [Per-object coverage](../results/e2/cpu-smoke-v1/coverage.csv) · [Residual statistics](../results/e2/cpu-smoke-v1/residual_statistics.json)

## Decoder decision

The training-only layout audit used 100 IDs selected by the predeclared SHA256 rule. The largest coordinate extent of each object was within 1.2e-7 of one ABC unit. The audit found the following median point-to-target self-RMS over instances with a consistent analytic target.

| Target | Instances | Median self-RMS (ABC units) |
|---|---:|---:|
| Plane | 427 | 0.00005374 |
| Cylinder | 266 | 0.00009695 |
| Sphere | 7 | 0.00003039 |
| Cone, legacy apex then axis | 59 | 0.68893 |
| Same cones, diagnostic axis then apex | 59 | 0.00073627 |

The local model normalizes the first three cone values. The legacy distance routine treats them as the apex. The axis-first diagnostic fits these training targets much more closely. The production policy records `unverified_cone_layout` and excludes cones from analytic coverage while retaining their embeddings, types and points. Enabling a revised decoder requires a versioned comparison. Production calibration uses the frozen model's predicted surfaces. [Target evidence](../results/e2/evaluation/train-layout-v2/summary.json) · [Per-instance measurements](../results/e2/evaluation/train-layout-v2/target_surfaces.csv) · [Decoder](../utils/sp_primitive_geometry.py)

## Execution and handoff

The L40S reference replay reproduced 67.544497% selection mIoU and all 100 archived partitions. The GPU smoke verified the first 12 records and the cached replay matched all 100 partitions. The 100 training objects yielded a reference scale of 0.0834045175 ABC units from 6,756 valid nodes with positive self-RMS. The reference assets, 135 historical source files and completed cache file checksums were independently verified. [Reference lock](../results/e2/reference_lock.json) · [Preflight output](../logs/e2/e2_00_prediction_geometry_audit/7041.out)

Job 7042 exited before inference. Slurm ran a spool copy of the launcher, and the launcher changed directories using that copy's path. Python then failed to import `scripts`. The corrected launcher sets Slurm's working directory to the repository root and uses that directory in the batch process. A simulated spool copy reached the Python CLI successfully. [Failure log](../logs/e2/e2_00_prediction_geometry_audit/7042.err) · [Launcher](../run_e2.sh)

The retry reused 100 validation sidecars and generated 3,899, for 311,367,272 bytes of cache in total. The audit verified the frozen model-state hash before and after the run. An independent check verified all 3,999 cache file checksums and their manifest order, matched every archived per-object and per-instance result, and verified all 11 artifact digests in the handoff. [Cache log](../logs/e2/e2_00_prediction_geometry_audit/7045.out) · [Audit log](../logs/e2/e2_00_prediction_geometry_audit/7046.out)

| Job | Work and commands | Status on 9 December 2026 |
|---|---|---|
| 7040 | Fresh parent replay command in section A of the plan, with output `results/e2/reference-replay-7040` | Passed in 18 seconds |
| 7041 | `python -m scripts.e2_00_reference results/e2/reference-replay-7040`, then `bash run_e2.sh smoke --experiment E2-00`, `bash run_e2.sh replay`, `bash run_e2.sh cache --split train`, `bash run_e2.sh audit --split train` | Passed in 41 seconds |
| 7042 | `AFTER_JOB=7041 E2_TIME=01:00:00 bash run_e2.sh cache --split val` | Failed during CLI import |
| 7043 | `AFTER_JOB=7042 E2_TIME=01:00:00 bash run_e2.sh audit --split val` | Canceled by Slurm after 7042 failed |
| 7045 | `E2_TIME=01:00:00 bash run_e2.sh cache --split val` | Passed in 3 minutes 25 seconds |
| 7046 | `AFTER_JOB=7045 E2_TIME=01:00:00 bash run_e2.sh audit --split val` | Passed in 7 minutes 16 seconds |

## Full validation coverage

The analytic decoder accepted 243,683 of 424,476 nodes (57.41%), representing 27,305,948 of 39,990,000 original points (68.28%). Of the 3,999 objects, 187 had zero valid candidates, including 183 with only spline predictions. In total, 596 objects had less than 25% valid point coverage. All objects and original points remained available to the semantic evaluator. [Per-object coverage](../results/e2/e2_00_prediction_geometry_audit/e1_07_allgeom_multiscale_late_localoff/seed_42/audit-7046-20604b6a/coverage.csv)

| Candidate status | Nodes | Original points |
|---|---:|---:|
| Valid analytic prediction | 243,683 | 27,305,948 |
| Unsupported spline | 155,973 | 11,310,888 |
| Unverified cone layout | 18,185 | 1,121,234 |
| Invalid predicted radius | 6,635 | 251,930 |

Reproduce the CPU checks from the repository root in `hpnet_l40s`. For repeat smokes and target checks, use new output directories.

```bash
bash run_e2.sh test
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m scripts.e2_00_cpu_smoke results/e2/cpu-smoke-repeat
python -m scripts.e2_00_target_audit results/e2/evaluation/train-layout-repeat
sacct -j 7040,7041,7042,7043,7045,7046 --format=JobID,State,ExitCode,Elapsed
```

The cache and audit CLI accepts train and val. The held-out audit remains locked for the later E2 selection milestone. For interrupted cache generation, supply `--resume <cache-run-directory>`. For audit replay, supply `--cache-run <complete-cache-run-directory>` to pin the inventory. Per-stage outputs include the selected ID list, model state and checksums, cache sizes and times, and diagnostic tables. [Launcher](../run_e2.sh) · [Cache and audit runner](../scripts/cache_sp_e2_predictions.py)
