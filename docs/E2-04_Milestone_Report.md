# E2-04 · Geometry-only clustering

E2-04 clusters the scaled geometry features G from E2-02 where geometry is usable. Whole-object fallback clusters the frozen semantic features F at the parent's bandwidth of 0.5. G retains E2-02's relative scale from the active semantic rows. The validation sweep and independent replay passed. E2-04 scored **35.6731% instance mIoU** across all 3,999 validation objects at bandwidth 0.3. [Implementation plan](E2-04_Implementation_Plan.md) · [E2-02 handoff](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/compare-7435-47a98e4a/E2_02_HANDOFF.json)

## Implementation and compatibility

Implementation started on exp-02 at commit 5cebb2278ed12ac15f77245061b0c91372242a6b. E2-04 uses its own configuration, launcher, evaluator, runner and test directory. It keeps E2-02's directed Gaussian mean affinity, sigma 0.3336180698571568 and K 8. Its runner verifies the E2-00 and E2-02 handoffs, ordered validation ID hashes, prior configuration, source checksums and paired masks. Only the MeanShift bandwidth on G participates in selection. All original points retain their cached raw type predictions. [Evaluator](../scripts/evaluate_sp_e2_geometry_only.py) · [Runner](../scripts/sweep_sp_e2_geometry_only.py)

## Smoke and regression checks

The 16-object CPU smoke verified archived semantic and E2-02 hybrid partition and score parity at the saved settings. The evaluator confirmed that the G used by E2-04 exactly matched the G produced by E2-02. E2-04 used geometry on 13 fixtures and the parent fallback on three. All paths retained 80.9644% known-type point accuracy.

| Smoke path | Instance mIoU |
|---|---:|
| Locked semantic control | 65.3900% |
| E2-02 hybrid at its saved operating point | 68.2381% |
| E2-04 at bandwidth 0.5 | 41.8091% |
| E2-04 at bandwidth 0.7 | 38.5734% |

The smoke scoring took 3.69 seconds with eight workers before writing prediction examples. Peak worker RSS was about 494 MiB. Five E2-04 tests and 79 earlier regression tests passed. The earlier experiment files were checked byte for byte against the preimplementation snapshot; the historical tracker received an append-only entry. [Smoke receipt](../results/e2/e2_04_consistency_only/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-74ba076a/smoke.json) · [Prediction examples](../results/e2/e2_04_consistency_only/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-74ba076a/examples/)

## Validation commands

~~~bash
bash -n run_e2_04.sh
bash run_e2_04.sh test
E2_04_WORKERS=8 bash run_e2_04.sh smoke --split val
export E2_04_WORKERS=8 E2_04_MEM=12G E2_04_TIME=00:30:00
bash run_e2_04.sh sweep --split val --dry-run
bash run_e2_04.sh sweep --split val
bash run_e2_04.sh replay --split val --selection "$selection_json"
~~~

The sweep and replay jobs request eight CPUs, 12 GiB of RAM and 30 minutes per job. Held-out scoring remains locked.

## Full validation and independent replay

Slurm job 7439 completed the six-bandwidth search and full-validation comparisons in 3 minutes 55 seconds. Job 7440 completed independent replay in 2 minutes 26 seconds. Both exited 0. The ordered partitions, active masks, fallback decisions, and 67,738 instance records matched exactly. All 293 fallback objects matched the semantic parent's partitions at bandwidth 0.5. [Sweep selection](../results/e2/e2_04_consistency_only/e1_07_allgeom_multiscale_late_localoff/seed_42/sweep-7439-854956cf/selection.json) · [Verified handoff](../results/e2/e2_04_consistency_only/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7440-9048f8b7/E2_04_HANDOFF.json)

| Full-validation path | Bandwidth | Instance mIoU |
|---|---:|---:|
| E2-04 selected | 0.3 | 35.6731% |
| E2-04 at the parent bandwidth | 0.5 | 34.3041% |
| E2-04 at the E2-02 bandwidth | 0.7 | 32.3142% |
| Locked semantic control | 0.5 | 64.4181% |
| E2-02 selected hybrid | 0.7 | 64.0538% |

E2-04 selected the smallest bandwidth in the predeclared grid. Its selected result was 28.7450 percentage points below the parent and 28.3807 points below E2-02. Point-type accuracy was 82.2250% for every path. The matched numerical bandwidth comparison at 0.7 preserves E2-04's fallback at parent bandwidth 0.5; the support-stratified results separate that fallback group.

| E2-04 support at the selected bandwidth | Objects | Instance mIoU | Paired delta vs parent (pp) |
|---|---:|---:|---:|
| Geometry used, all nodes active | 394 | 48.9333% | −32.2449 |
| Geometry used, partial support | 3,312 | 30.3061% | −30.8717 |
| Whole-object semantic fallback | 293 | 78.5094% | 0.0000 |

At the selected bandwidth, 1,349 clusters on partially supported objects combined active and inactive nodes. The fully supported subset also scored below the parent on the same objects, so the observed deficit extends beyond objects with inactive nodes. The sweep and replay bind the paired tables and prediction examples by checksum. Held-out scoring remains locked.
