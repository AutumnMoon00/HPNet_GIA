# E2-08 · Legacy fourth-power kernel sensitivity

The additive implementation, all 103 regression tests (six E2-08 and 97 earlier tests), the reduced real-data sweep/replay/compare test and the fixed 16-object CPU smoke passed. The full validation sweep, independent validation replay, paired validation comparison and held-out evaluation all completed successfully. [Implementation plan](E2-08_Implementation_Plan.md) · [Final smoke receipt](../results/e2/e2_08_legacy_kernel/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-2af3caf3/smoke.json)

E2-08 averages the fourth-power residual kernel over exactly the same members as E2-02. It uses the frozen E2-00 predictions, identical validation split and selection budget, E2-02's predicted primitive eligibility, graph, spectral solver, fusion, fallback and MeanShift. The physical distance sigma maps to legacy squared-distance tau = sigma². Only the point-level affinity formula changes. All existing experiment source files, configurations, launchers and receipts were retained. The final smoke provenance verifies the recorded source digests, including the local upstream-style kernel in `utils/abc_utils.py`. [Kernel](../utils/sp_member_legacy_affinity.py) · [Adapter](../scripts/evaluate_sp_e2_legacy.py) · [Runner](../scripts/sweep_sp_e2_legacy.py) · [Configuration](../configs/e2/e2_08_legacy_kernel.yaml)

## Smoke evidence

All archived E2-02 partition hashes, instance rows and active masks reproduced on the 16 fixtures at both original smoke settings and selected E2-02 settings. The parent semantic control reproduced its archived results. Raw type accuracy was 80.964375% for every smoke setting. The two matched comparisons use the same physical sigma, K, beta and bandwidth within each row.

| Settings | Physical sigma | Legacy tau | E2-02 mIoU | E2-08 mIoU | E2-08 minus E2-02 (pp) |
|---|---:|---:|---:|---:|---:|
| Original smoke (K8, beta1, BW0.5) | 0.08340452 | 0.00695631 | 48.4737% | 48.3655% | -0.1082 |
| Selected E2-02 (K8, beta0.25, BW0.7) | 0.33361807 | 0.11130102 | 68.2381% | 68.8532% | +0.6150 |

The locked semantic parent scored 65.3900% on the same fixtures. At the original smoke scale, 2.203% of E2-08 directed weights underflowed to exact zero compared with zero for E2-02. The near-zero proportions (W ≤ 1e-12) were 16.1513% and 0.8382%, respectively. Six active nodes containing 762 original points differed across two objects. The common-active diagnostic changed the E2-08 minus E2-02 difference to +0.1512 percentage points. At the selected E2-02 scale, both active masks agreed, the mean partition ARI was 0.998731 and the directed-affinity MAE was 0.050798 over 54,881 entries. These fixture measurements establish that the kernel and diagnostics execute correctly. Full validation is required to quantify the accuracy effect over the 3,999 objects.

The selected-settings matched pass took 3.97 seconds with eight workers and a maximum worker RSS of 506,588 KiB. The final receipt's SHA-256 is `7bbff16c9bda7b8aed342882b8864b456f625291d0f4cce981646c683de308ff`. Sixteen figures and 32 original-point NPZ exports contain W, A, normalized graph, eigenspectra, masks and geometry features when available. [Original scale diagnostics](../results/e2/e2_08_legacy_kernel/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-2af3caf3/original_smoke_settings/matched_summary.json) · [Selected scale diagnostics](../results/e2/e2_08_legacy_kernel/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-2af3caf3/selected_mean_settings/matched_summary.json) · [Examples](../results/e2/e2_08_legacy_kernel/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-2af3caf3/examples/)

## Execution

~~~bash
bash run_e2_08.sh test
E2_08_WORKERS=8 bash run_e2_08.sh smoke --split val
export E2_08_WORKERS=8 E2_08_MEM=12G E2_08_TIME=01:00:00
bash run_e2_08.sh sweep --split val --dry-run
bash run_e2_08.sh sweep --split val
bash run_e2_08.sh replay --split val --selection "$selection_json"
bash run_e2_08.sh compare --split val --selection "$selection_json" --replay "$replay_json"
~~~

Each proposed Slurm job requests eight CPU workers, 12 GiB RAM and an hour, with zero GPUs. The sweep promotes two of five scales, evaluates 144 geometry configurations on the fixed 100-object selection subset, and scores three finalists on all 3,999 validation objects. Separate replay and comparison stages produce the locked E2-08 validation handoff.

## Full validation and held-out results

All four Slurm jobs completed with exit code 0.

| Stage | Job | Elapsed |
|---|---:|---:|
| Validation sweep | 7749 | 7m55s |
| Independent validation replay | 7750 | 1m37s |
| Paired validation comparison | 7751 | 2m35s |
| Held-out test | 7752 | 1m40s |

The selected settings were physical sigma 0.1668090349285784 (2 × s0), legacy tau 0.02782525413380369, K8, beta0.25 and MeanShift bandwidth 0.7. Independent replay reproduced the selected partitions, instances and masks. At E2-02's matched settings, E2-08 changed mIoU by -0.200818 percentage points on all 3,999 validation objects. Active masks differed on one object.

| Method | Validation instance mIoU | Held-out instance mIoU |
|---|---:|---:|
| Frozen semantic parent | 64.418139% | 63.679013% |
| E2-02 | 64.053829% | 63.426682% |
| E2-08 | 63.628463% | 62.810126% |

E2-08's independently selected setting scored -0.425366 pp versus E2-02 on validation and -0.616556 pp on held-out data. The held-out test used all 4,111 ordered test objects and the verified phase-one prediction cache. Known-type point accuracy was 82.355879%. All 48 validation comparison and 11 held-out artifact digests independently verified. The dedicated held-out scorer and sequence launcher preserve the earlier phase-one runner.

[Validation handoff](../results/e2/e2_08_legacy_kernel/e1_07_allgeom_multiscale_late_localoff/seed_42/compare-7751-b8e9060e/E2_08_HANDOFF.json) · [Held-out handoff](../results/e2/held_out/e2_08-7752/E2_08_HELDOUT_HANDOFF.json) · [Held-out scorer](../scripts/e2_08_heldout.py)
