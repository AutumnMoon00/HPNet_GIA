# E3 · Final boundary-aware smoothness evaluation

**All E3 experiments complete — 22 December 2026.** E3-00 audit, E3-01 topology and E3-02 boundary-normal selection, full validation and independent replay passed; the authorized held-out job 7764 completed in 3 minutes 55 seconds with exit code 0. All three locked methods scored 4,111 test objects, 41,110,000 original points and 67,394 instance records. Raw known-type point accuracy was 82.355879% for every method. No new training or inference was required. The separately frozen validation decision retains the E2-00/E1-07-localoff semantic reference. [Final E3 handoff](../results/e3/E3_HANDOFF.json) · [Held-out lock](../results/e3/held_out/phase1-20261222/test_lock.json) · [Held-out handoff](../results/e3/held_out/phase1-20261222/evaluate-7764-b640566a/E3_HELDOUT_HANDOFF.json)

| Method | Gamma | MeanShift BW | Selection mIoU (%) | Full-val mIoU (%) | Held-out mIoU (%) | Held-out delta (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Semantic reference (locked/retuned) | 0 | 0.5 | 67.544497 | 64.418139 | 63.679013 | 0 |
| E3-01 topology | 0.5 | 0.65 | 50.002325 | 50.036260 | 49.634173 | -14.044840 |
| E3-02 boundary normal | 0.5 | 0.65 | 42.285928 | 42.257767 | 42.591193 | -21.087820 |

The two smoothness variants were selected in the same 15-setting validation sweep. Both independently chose the identical operating point, so the topology/boundary comparison is matched. Boundary weighting reduced mIoU relative to topology by 7.778493 pp on full validation and 7.042980 pp on held-out data. E3-01 and E3-02 produced substantially more clusters than the semantic reference, indicating oversegmentation at the fixed descriptor scaling and fusion settings. Boundary-normal diagnostic affinity distinguished many same-instance and different-instance contacts, but neither spectral fusion variant improved the segmentation result. The failed research hypothesis does not change the separate frozen validation-based method decision.

| Held-out comparison | Wins / ties / losses |
|---|---:|
| E3-01 vs reference | 573 / 507 / 3,031 |
| E3-02 vs reference | 395 / 397 / 3,319 |
| E3-02 vs E3-01 | 168 / 1,640 / 2,303 |

The held-out runner reads the previously verified E2 test prediction cache and validates original geometry/member identities against each cached prediction. All 4,111 test graph sidecars were constructed in a separate immutable namespace, taking 100,115,912 bytes; both edge modes share the same contact graph. It verifies exact archived semantic reference partitions and instance records. Finalization verified all test graph file hashes, identical active masks and the frozen pre-test decision. All prior experiment source files remain runnable. See [E3-00 audit](E3-00_Milestone_Report.md), [E3-01 report](E3-01_Milestone_Report.md), [E3-02 report](E3-02_Milestone_Report.md) and [paired held-out results](../results/e3/held_out/phase1-20261222/evaluate-7764-b640566a/paired).

The approved held-out execution and final verification used:

```bash
E3_TEST_WORKERS=8 E3_TEST_MEM=12G E3_TEST_TIME=01:00:00 bash run_e3_heldout.sh evaluate --output results/e3/held_out/phase1-20261222
bash run_e3_heldout.sh finalize --output results/e3/held_out/phase1-20261222 --receipt results/e3/held_out/phase1-20261222/evaluate-7764-b640566a/E3_HELDOUT_HANDOFF.json
```

No E3 experiments or required validation/replay/held-out stages remain pending. The final handoff contains the frozen reference, selected E3 configurations, separate validation decision and held-out comparisons, common graph schema and reusable APIs for subsequent work. Do not select or retune on these test results.
