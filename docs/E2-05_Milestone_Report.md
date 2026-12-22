# E2-05 · Oracle analytic primitive diagnostic

The E2-05 implementation and 16-object CPU smoke passed. The full validation diagnostic and independent replay passed in jobs 7487 and 7488. At E2-02's fixed settings, full-availability oracle geometry scored 64.6205% mIoU, a gain of 0.5667 percentage points over predicted geometry. The oracle uses the existing E0/E1 GT primitive targets for the geometry graph. It retains E2-02's frozen semantic embeddings, original partitions, member-point affinity, and selected settings. E2-05 is a validation-only, label-dependent diagnostic and is excluded from deployable method rankings. [Implementation plan](E2-05_Implementation_Plan.md)

## Implementation and compatibility

Implementation started on exp-02 at commit 0db2331. The dedicated E2-05 evaluator, runner, configuration and launcher consume the verified E2-00 prediction cache and E2-02 selection and replay. The target builder's eligible-majority instance/type, parameter validity and decoder validity are reused. The matched diagnostic intersects the original valid predicted and valid oracle candidate IDs, rebuilds both graphs, and reports their actual surviving active masks. Cached raw types remain the source of all reported type predictions. The explicit oracle flag and validation split are required. [Evaluator](../scripts/evaluate_sp_e2_oracle.py) · [Launcher](../run_e2_05.sh)

## Smoke evidence

Four E2-05 tests and 84 earlier regression tests passed. The CLI rejected both a missing oracle flag and a test-split request. All 16 smoke objects matched archived E2-02 predicted and semantic partitions, scores and instance records. The smoke used sigma 0.3336180698571568, K 8, beta 0.25 and bandwidth 0.7. Its scoring pass took 5.46 seconds with eight CPU workers and peak worker RSS of about 494 MiB.

| Smoke path | Instance mIoU |
|---|---:|
| Predicted geometry, full availability | 68.2381% |
| Oracle geometry, full availability | 68.1968% |
| Predicted geometry, matched availability | 68.1848% |
| Oracle geometry, matched availability | 68.4006% |
| Locked semantic control | 65.3900% |

Among 1,865 nodes, 628 were valid for both paths, 127 only for predicted geometry, 106 only for oracle geometry, and 1,004 for neither. Both matched paths had identical active masks. The smoke reports point-to-surface RMS on jointly valid, type-aligned nodes, and exports paired examples. These are fixture results at the frozen settings. [Smoke receipt](../results/e2/e2_05_oracle_analytic/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-8159b3da/smoke.json) · [Examples](../results/e2/e2_05_oracle_analytic/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-8159b3da/examples/)

## Commands

~~~bash
bash -n run_e2_05.sh
bash run_e2_05.sh test
E2_05_WORKERS=8 bash run_e2_05.sh smoke --split val --oracle
export E2_05_WORKERS=8 E2_05_MEM=12G E2_05_TIME=00:30:00
bash run_e2_05.sh evaluate --split val --oracle --dry-run
bash run_e2_05.sh evaluate --split val --oracle
bash run_e2_05.sh replay --split val --oracle --evaluation "$evaluation_json"
~~~

The proposed full jobs request eight CPUs, 12 GiB of RAM and 30 minutes per job. Held-out scoring remains locked.

## Full validation and independent replay

Slurm job 7487 completed in 4 minutes 40 seconds and independent replay job 7488 completed in 4 minutes 23 seconds. Both exited 0. The replay matched the fixed diagnostic scores, ordered object and instance records, candidate and active masks, target digests and availability summaries. The evaluation and replay artifact hashes independently verified. [Evaluation receipt](../results/e2/e2_05_oracle_analytic/e1_07_allgeom_multiscale_late_localoff/seed_42/evaluate-7487-7cc6f546/evaluation.json) · [Verified handoff](../results/e2/e2_05_oracle_analytic/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7488-439652ce/E2_05_HANDOFF.json)

| Full-validation path | mIoU |
|---|---:|
| Predicted geometry, full availability | 64.0538% |
| Oracle geometry, full availability | 64.6205% |
| Predicted geometry, matched availability | 63.7440% |
| Oracle geometry, matched availability | 64.3898% |
| Locked semantic control | 64.4181% |

The full oracle improved 1,498 objects, tied on 1,597 and declined on 904 versus predicted geometry. On the matched candidate intersection, the oracle gained 0.6458 percentage points. The resulting active masks differed on one object (8 nodes, 10,000 original points). Restricting to the common active set gave the same aggregate scores as the matched candidate comparison.

| Candidate availability | Nodes | Original points |
|---|---:|---:|
| Both valid | 202,470 | 24,632,627 |
| Predicted only | 41,213 | 2,673,321 |
| Oracle only | 22,427 | 1,678,583 |
| Neither valid | 158,366 | 11,005,469 |

Among the 202,470 jointly valid nodes, 197,785 had agreeing mapped primitive types. The mean per-node point-to-surface RMS in ABC units on the type-aligned subset decreased from 0.169456 to 0.000591 for planes, 0.097218 to 0.000483 for cylinders and 0.129707 to 0.000338 for spheres. These values and the oracle gain suggest that primitive prediction error constrains the affinity method. The matched result remains slightly below the semantic parent, and the oracle depends on GT. Held-out scoring remains locked.
