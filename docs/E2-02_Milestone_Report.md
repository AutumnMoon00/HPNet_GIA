# E2-02 · Mean member affinity

E2-02 passed its implementation, smoke, validation sweep, independent replay and paired centroid comparison. At the shared selected settings, E2-02 scored 64.0538% mIoU and E2-01 scored 64.0224%, a paired gain of 0.0315 percentage points. The semantic parent scored 64.4181%. [Implementation plan](E2-02_Implementation_Plan.md) · [Smoke receipt](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-fa841677/smoke.json)

## Frozen inputs and execution

Implementation started on exp-02 at 5cebb2278ed12ac15f77245061b0c91372242a6b. The workspace already had a modified EXPERIMENTS.md and untracked E2 plans, configs, launchers, sources and tests. E2-02 adds its own configuration, launcher, tests and result namespace under e2_02_member_mean_affinity. It reuses the checksummed E2-00 validation predictions and training calibration, the archived E2-01 centroid handoff, the same partition and evaluator, and the same staged validation budget. The smoke provenance records input and code digests, configuration and package versions. [Smoke provenance](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-fa841677/provenance.json)

The kernel evaluates the Gaussian on each original member point before averaging over the complete source group. It computes the valid induced block in float64 using chunks of 2,048 points and 32 candidates. The evaluator preserves all original points for clustering and scoring and uses the frozen semantic path at beta 0. [Kernel](../utils/sp_member_affinity.py) · [Evaluator](../scripts/evaluate_sp_e2_members.py)

## Verified locally

Six E2-02 tests, seven E2-01 tests, four E2-00 tests and 55 E0/E1 regression tests passed. The E2-02 checks covered direct-loop agreement, chunk and permutation consistency, support and membership checks, semantic bypass, centroid parity for single-member nodes, label independence, the common-active-set path, and a reduced real-data sweep through selection, replay and comparison. The reduced fixture used two selection objects and four evaluation objects.

The smoke used the 16 archived E2-01 smoke objects at sigma equal to the frozen training scale, K 8, beta 1 and bandwidth 0.5. The beta-zero run matched the archived semantic partition hashes, raw type scores and instance records on all 16 objects. The centroid path matched the saved E2-01 ordered hashes and metrics. All 160,000 original points were scored, and point-type accuracy was 80.9644% for all three paths. These scores describe the smoke fixtures at fixed settings.

| Smoke path | Instance mIoU |
|---|---:|
| Locked semantic control | 65.3900% |
| E2-01 centroid | 49.4901% |
| E2-02 member mean | 48.4737% |

The smoke's largest object had 519 superpoints. The largest scored workload for an object was 1,095,248 point–candidate pairs, executed in bounded chunks. The two hybrid scoring paths took 3.01 seconds with eight workers before example exports, at about 495 MiB peak worker RSS. The parent control took 2.20 seconds in a separate pass. A local benchmark of the 144-setting grid on the same 16 IDs took 22.45 seconds. The proposed full-job allocation is eight CPU workers, 12 GiB of RAM and one hour per stage. The launcher dry run uses the repository working directory and requests no GPU. [Smoke metrics](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-fa841677/member/summary.json) · [Heatmaps and predictions](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-fa841677/examples/) · [Grid benchmark](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-1346334c/subset_benchmark.json)

## Validation commands and results

```bash
bash -n run_e2_02.sh
bash run_e2_02.sh test
E2_02_WORKERS=8 bash run_e2_02.sh smoke --split val
E2_02_WORKERS=8 E2_02_MEM=12G E2_02_TIME=01:00:00 bash run_e2_02.sh sweep --split val --dry-run
```

Slurm job 7433 completed the sweep in 7 minutes 55 seconds with exit code 0. Across 3,999 validation objects, the selected E2-02 configuration scored 64.0538% instance mIoU, 0.3643 percentage points below the locked and retuned semantic parent. The selected sigma was 0.3336180698571568, with K 8, beta 0.25 and bandwidth 0.7. These settings match the archived E2-01 selection, which scored 64.0224%. Held-out scoring remains locked. [Sweep selection](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/sweep-7433-fe682350/selection.json)

Slurm job 7434 completed the independent replay in 1 minute 38 seconds with exit code 0. It reproduced 64.0538% instance mIoU, all 3,999 ordered partition hashes, all 67,738 instance records and all 3,999 active-node masks. [Replay receipt](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7434-e736e687/replay.json)

```bash
export E2_02_WORKERS=8 E2_02_MEM=12G E2_02_TIME=01:00:00
bash run_e2_02.sh sweep --split val
bash run_e2_02.sh replay --split val --selection "$selection_json"
bash run_e2_02.sh compare --split val --selection "$selection_json" --replay "$replay_json"
```

## Paired centroid comparison

Slurm job 7435 completed in 2 minutes 26 seconds with exit code 0. E2-01 and E2-02 independently selected the same settings, so the independently selected and shared-settings comparisons gave the same result. The paired outputs contain all 3,999 validation objects and 67,738 matched instance rows.

| Validation path | Instance mIoU | Known-type point accuracy |
|---|---:|---:|
| Locked semantic parent | 64.4181% | 82.2250% |
| E2-01 centroid | 64.0224% | 82.2250% |
| E2-02 member mean | 64.0538% | 82.2250% |

Relative to E2-01, member mean affinity improved 221 objects, tied on 3,628 and declined on 150. The median paired difference was 0. The mean adjusted Rand index between the original-point partitions was 0.9978. Both paths had the same active-node mask on every object, so the shared-settings comparison already uses the common active set. The handoff binds 37 output artifacts, including the paired tables, active-set checks and fixed examples. [Verified handoff](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/compare-7435-47a98e4a/E2_02_HANDOFF.json)
