# E2-03 · Member RMS residual

E2-03 passed implementation, regression, smoke, the full validation sweep, independent replay and paired comparison. It scored **64.0487% instance mIoU** on all 3,999 validation objects, 0.0051 percentage points below E2-02 and 0.3694 points below the semantic parent. [Implementation plan](E2-03_Implementation_Plan.md) · [Smoke receipt](../results/e2/e2_03_member_rms_residual/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-c48fe6f7/smoke.json)

## Frozen inputs and compatibility

Implementation started on exp-02 at 5cebb2278ed12ac15f77245061b0c91372242a6b. E2-03 adds a separate kernel, evaluator adapter, runner, launcher, configuration and tests. The evaluator reuses the E2-00 frozen prediction cache, original point membership, decoder and calibration, the E2-02 search budget and the prior scorer. The RMS kernel averages squared distances before applying the Gaussian and computes the aggregate once per object for reuse across scales. It uses float64 arithmetic with chunks of 2,048 member points and 32 candidates. [Kernel](../utils/sp_member_rms.py) · [Evaluator](../scripts/evaluate_sp_e2_rms.py) · [Run provenance](../results/e2/e2_03_member_rms_residual/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-c48fe6f7/provenance.json)

The workspace file checksums taken before implementation matched through preflight. Existing experiment code, launchers, configs, tests and result artifacts retain their original identities. The frozen E2-00, E2-01 and E2-02 receipt checks ran as part of the E2-03 preflight. The historical tracker received an append-only E2-03 entry.

## Verified locally

Seven E2-03 tests and 72 earlier regression tests passed via the unchanged earlier test launchers. The new tests exercise RMS loop agreement and Gaussian units, Jensen's inequality, chunk and indexing invariance, mask and fallback behavior, label isolation, once-per-object residual reuse, the launcher dry run, and a reduced real-data sweep, replay and paired comparison.

The smoke reproduced the archived semantic parent and E2-02 mean-affinity partitions, scores and instance records on all 16 objects. The RMS and mean paths together took 3.91 seconds with eight workers before example exports. The peak worker RSS was about 494 MiB, and the largest fixture had 519 superpoints and the maximum observed per-object workload was 1,095,248 point–candidate pairs. A local 144-setting grid benchmark on the same fixtures took 21.61 seconds using eight workers. The fixed smoke settings were sigma = s0, K = 8, beta = 1 and bandwidth = 0.5.

| Smoke path | Instance mIoU | Known-type point accuracy |
|---|---:|---:|
| Locked semantic control | 65.3900% | 80.9644% |
| E2-02 mean member affinity | 48.4737% | 80.9644% |
| E2-03 member RMS residual | 49.6000% | 80.9644% |

The smoke confirms numerical behavior and real-input compatibility at fixed settings. The selected validation result comes from the staged sweep. [Smoke metrics](../results/e2/e2_03_member_rms_residual/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-c48fe6f7/rms/summary.json) · [Matrix and prediction examples](../results/e2/e2_03_member_rms_residual/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-c48fe6f7/examples/) · [Grid benchmark](../results/e2/e2_03_member_rms_residual/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-29c4b9aa/subset_benchmark.json)

## Validation commands

~~~bash
bash -n run_e2_03.sh
bash run_e2_03.sh test
E2_03_WORKERS=8 bash run_e2_03.sh smoke --split val
export E2_03_WORKERS=8 E2_03_MEM=12G E2_03_TIME=01:00:00
bash run_e2_03.sh sweep --split val --dry-run
bash run_e2_03.sh sweep --split val
bash run_e2_03.sh replay --split val --selection "$selection_json"
bash run_e2_03.sh compare --split val --selection "$selection_json" --replay "$replay_json"
~~~

The approved Slurm jobs request eight CPUs, 12 GiB of RAM and one hour each, with zero GPUs requested. Held-out scoring remains locked.

## Full validation and paired comparison

| Slurm job | Stage | Result |
|---|---|---|
| 7436 | Sweep | Exit 0 in 7m 39s. Five sigma-screen trials, 144 subset configurations with two reused trials, six semantic bandwidths and three full-validation finalists. |
| 7437 | Independent replay | Exit 0 in 1m 33s. Matched 3,999 ordered partitions and active-node masks and all 67,738 instance records. |
| 7438 | Paired comparison | Exit 0 in 11s. Verified both paired comparisons and the final handoff. |

The selected E2-03 settings were sigma 0.3336180698571568, K 8, beta 0.25 and bandwidth 0.7. E2-01 and E2-02 chose the same values. The shared-settings comparison reused the verified E2-03 replay. E2-03 at the parent bandwidth of 0.5 scored 61.8402%. The locked and retuned semantic controls both scored 64.4181% at bandwidth 0.5. [Sweep selection](../results/e2/e2_03_member_rms_residual/e1_07_allgeom_multiscale_late_localoff/seed_42/sweep-7436-e6744497/selection.json) · [Replay receipt](../results/e2/e2_03_member_rms_residual/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7437-d06b21cb/replay.json)

| Comparator | Instance mIoU | E2-03 difference (pp) | E2-03 wins / ties / losses |
|---|---:|---:|---:|
| E2-02 mean member affinity | 64.0538% | −0.0051 | 66 / 3,832 / 101 |
| E2-01 centroid | 64.0224% | +0.0263 | 204 / 3,636 / 159 |
| Semantic parent | 64.4181% | −0.3694 | 1,578 / 729 / 1,692 |
| E2-03 member RMS residual | 64.0487% | | |

All paths retained 82.2250% known-type point accuracy. E2-03 had the same active-node masks as E2-01 and E2-02 on all 3,999 objects, so the shared comparisons supply the common-active-set evidence. RMS admitted 243,683 candidate nodes and retained 243,642 active nodes representing 27,292,238 original points. Whole-object fallback occurred on 293 objects, including 221 with fewer than two active nodes and 72 with uniform affinity. The reported saturation denominator is the 23,020,455 scored directed candidate pairs, including diagonal entries before graph construction. No directed weights were exactly zero or one at the selected settings.

The final handoff binds 42 comparison artifacts. Its replay binding links the full per-object and per-instance metrics, active masks, timing breakdown and graph diagnostics. Held-out scoring remains locked. [Verified E2-03 handoff](../results/e2/e2_03_member_rms_residual/e1_07_allgeom_multiscale_late_localoff/seed_42/compare-7438-8671158f/E2_03_HANDOFF.json)
