# E2-01 · Centroid consistency

**Validation and independent replay passed.** E2-01 scored **64.0224% instance mIoU** on all 3,999 validation objects, **0.3958 percentage points below** the semantic parent. The replay matched all 3,999 partition hashes and all 67,738 instance records. [Selection](../results/e2/e2_01_centroid_consistency/e1_07_allgeom_multiscale_late_localoff/seed_42/sweep-7055-2d91da54/selection.json) · [Verified handoff](../results/e2/e2_01_centroid_consistency/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7056-30e457c9/E2_01_HANDOFF.json)

E2-01 implements centroid-to-primitive compatibility on the frozen E1-07-localoff predictions. It builds a valid induced graph, extracts positive spectral modes, and scales and fuses them with the parent embeddings before the existing MeanShift and original-point evaluator. The code, configuration, launcher and tests are additive. The new tests live under `tests/e2_01/` so existing launchers retain their discovery behavior. [Implementation plan](E2-01_Implementation_Plan.md) · [Frozen E2-00 handoff](../results/e2/E2_00_HANDOFF-audit-7046-20604b6a.json)

## Preflight

Seven E2-01 tests, four E2-00 tests and 55 existing E0/E1 regression tests passed via `bash run_e2_01.sh test`. The real-data smoke used the 12 E2-00 smoke IDs plus four fixed validation cases chosen for graph size and analytic availability. The semantic path reproduced the archived partitions, raw type scores and matched instance rows on all 16 objects. It also exported directed affinity, normalized adjacency, eigenvalues, and original-point predictions. [Smoke results and examples](../results/e2/e2_01_centroid_consistency/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-9e750c94/)

A separate six-object runner fixture exercised all three selection stages on a reduced grid, both semantic controls, paired exports, and independent replay. The full validation protocol uses the archived grid and split sizes.

At smoke settings of sigma 0.0834045174642892, K 8, beta 1 and bandwidth 0.5, the parent and centroid results were 65.39% and 49.49% mIoU on the 16 fixtures. Raw type accuracy was 80.96% for both. Thirteen objects used the hybrid features. Two fell back because of uniform affinity and one had fewer than two active nodes. The smoke fixtures check behavior before the separately defined validation selection.

The 16-object smoke took about 3.34 seconds for both scoring paths on two CPU workers before example exports. A separate 12-object timing check scored 12 configurations in about 3.38 seconds on four workers. The largest worker RSS in that check was 492 MiB. The proposed full sweep allocation is eight CPU workers, 12 GiB of RAM and 45 minutes on Slurm. Evaluation reads the frozen cache and uses no GPU.

## Validation and handoff

The CPU sweep (7055) completed in 7m 30s and the independent replay (7056) completed in 1m 26s. Both exited 0 with empty stderr. The recorded sweep contains five sigma-screen trials, 144 subset configurations including the two reused screen trials, and three full-validation finalists. [Slurm logs](../logs/e2/e2_01_centroid_consistency/) · [Sweep artifacts](../results/e2/e2_01_centroid_consistency/e1_07_allgeom_multiscale_late_localoff/seed_42/sweep-7055-2d91da54/)

| Validation run | MeanShift bandwidth | Instance mIoU | Known-type point accuracy |
|---|---:|---:|---:|
| Locked and retuned semantic parent | 0.5 | 64.4181% | 82.2250% |
| Selected E2-01 | 0.7 | 64.0224% | 82.2250% |
| E2-01 at parent bandwidth | 0.5 | 61.7850% | 82.2250% |

The selected configuration used sigma 0.3336180698571568 (4 × the training scale), K 8 and beta 0.25. Sigma and beta landed at the upper and lower boundaries of the declared grid, respectively. Relative to the parent, 1,570 objects improved, 725 tied and 1,704 declined. The selected graph kept 243,642 active nodes representing 27,292,238 original points. Whole-object semantic fallback occurred for 293 objects, including 221 with fewer than two active nodes and 72 with uniform affinity.

```bash
E2_01_WORKERS=8 E2_01_MEM=12G E2_01_TIME=00:45:00 bash run_e2_01.sh sweep --split val
E2_01_WORKERS=8 E2_01_MEM=12G E2_01_TIME=00:45:00 bash run_e2_01.sh replay --split val --selection "$selection_json"
```

The shared E2-02 operating-point comparison is pending E2-02 selection. The E2-01 evaluator accepts explicit settings for that comparison through `run_e2_01.sh evaluate --split val --sigma ... --k ... --beta ... --bandwidth ...`. Held-out evaluation belongs to the later locked E2 milestone.
