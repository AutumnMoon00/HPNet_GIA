# E2-06 · Deterministic member sampling

The E2-06 implementation, regression checks and 16-object CPU smoke passed. The full validation evaluation and independent replay passed as Slurm jobs 7489 and 7490. The three caps use E2-02's fixed sigma 0.3336180698571568, K 8, beta 0.25 and bandwidth 0.7. [Implementation plan](E2-06_Implementation_Plan.md) · [Smoke receipt](../results/e2/e2_06_member_sampled/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-f7793ea9/smoke.json)

## Implementation and compatibility

The separate E2-06 sampler ranks stable original member IDs once per node using SHA-256, version member_hash_v1 and seed 42. S8, S16 and S32 use nested subsets. The sampled affinity adapter reuses the E2-02 kernel with the selected points and their counts. All clustering and scoring use the complete original point partition. Sample index digests, membership digests and per-node original and sampled counts are recorded. The runner executes independent timed passes for each cap and exact reference, then an additional paired diagnostic pass to compare W, spectral distances and partitions. [Sampler](../utils/sp_member_sampling.py) · [Evaluator](../scripts/evaluate_sp_e2_sampled.py) · [Runner](../scripts/sweep_sp_e2_sampled.py)

Five targeted E2-06 tests and 88 earlier regression tests passed, including independent process hash-seed reproducibility and a reduced comparison and replay. The real smoke reproduced E2-02 exact and frozen parent outputs. Existing experiment files retain their preimplementation checksums. The E2-06 plan received a correction to the displayed affinity formula, and the tracker received an append-only entry.

## Smoke results

| Method | Instance mIoU | Residual pairs | Pair-weighted affinity MAE |
|---|---:|---:|---:|
| Exact E2-02 | 68.2381% | 6,037,007 | |
| S8 | 68.2381% | 439,048 | 0.005842 |
| S16 | 68.2381% | 863,354 | 0.003972 |
| S32 | 68.6288% | 1,623,679 | 0.002331 |

S8 and S16 reproduced all 16 exact partitions; S32 reproduced 15. All caps retained the same candidate and active-node masks on the smoke objects. The standalone timed passes took 2.73–2.77 seconds each using eight CPU workers, including pool startup and per-worker warmup. The sum of per-object residual computation time dropped from 0.241 seconds to 0.018, 0.027 and 0.068 seconds, respectively. Sampling added 0.183, 0.140 and 0.169 seconds of per-object time in the recorded passes. The small fixture demonstrates workload reduction and sampling overhead; the full validation timing will measure the practical postprocessing cost. [Smoke diagnostics](../results/e2/e2_06_member_sampled/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-f7793ea9/diagnostic_summary.json) · [Prediction and affinity examples](../results/e2/e2_06_member_sampled/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-f7793ea9/examples/)

## Commands

~~~bash
bash run_e2_06.sh test
E2_06_WORKERS=8 bash run_e2_06.sh smoke --split val
export E2_06_WORKERS=8 E2_06_MEM=12G E2_06_TIME=00:45:00
bash run_e2_06.sh evaluate --split val --dry-run
bash run_e2_06.sh evaluate --split val
bash run_e2_06.sh replay --split val --evaluation "$evaluation_json"
~~~

The proposed full jobs request 8 CPU workers, 12 GiB of RAM and 45 minutes each. Held-out scoring remains locked.

## Full validation and independent replay

Evaluation job 7489 completed in 12 minutes 10 seconds and replay job 7490 completed in 11 minutes 47 seconds, both with exit code 0. The replay matched the saved scores, ordered sample hashes, partitions, candidate and active masks, instance records and approximation diagnostics. The evaluation and replay artifact checksums independently verified. [Verified handoff](../results/e2/e2_06_member_sampled/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7490-4206f8e3/E2_06_HANDOFF.json)

| Method | Validation mIoU | Delta vs exact (pp) | Residual evaluations | Standalone pass wall time |
|---|---:|---:|---:|---:|
| Exact E2-02 | 64.053829% | — | 2,027,258,731 | 96.61 s |
| S8 | 64.036997% | −0.016832 | 184,163,640 | 90.43 s |
| S16 | 64.054738% | +0.000909 | 360,548,274 | 91.39 s |
| S32 | 64.049256% | −0.004573 | 651,561,320 | 92.57 s |

The standalone timings include worker startup, warmup, sample selection and cached-data reads. File system cache state can affect the comparison. The semantic parent scored 64.418139% mIoU. All results cover the same 3,999 validation objects. Held-out scoring remains locked.
