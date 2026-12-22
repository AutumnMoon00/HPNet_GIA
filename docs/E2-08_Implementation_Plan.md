# E2-08 · Legacy fourth-power kernel sensitivity

## Objective and scope

Isolate the effect of the upstream HPNet fourth-power residual convention on the exact E2-02 member-mean affinity. Compare the two kernels at matched physical-distance scales and after equal-budget validation selection. The reference is E2-02 (64.053829% validation instance mIoU) and the frozen E2-00 semantic parent (64.418139%). Follow §§6.4, 11–13 and Agent Task E of [the E2 specification](../HPNet_E2_Geometric_Consistency_Implementation_Spec.md) and the [E2-02 plan](E2-02_Implementation_Plan.md). Keep previous experiment files and receipts runnable. Use independent E2-08 code, config, launcher and output directories. This is a kernel ablation within the E2 pipeline. The local upstream-style reference is `utils/abc_utils.py:277`, at repository commit `0db2331625321ee989f54548c0a39b33c2d1d932`. Record its source digest in provenance.

## 1. Frozen inputs

| Item | Binding |
|---|---|
| E2-00 prediction cache / geometry audit | `results/e2/E2_00_HANDOFF-audit-7046-20604b6a.json`, SHA-256 `42f584ec314c2d022f89505ba4e78be3b289e565a8ddb75cabe8f7d0ceee686c` |
| E2-02 validated handoff | `results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/compare-7435-47a98e4a/E2_02_HANDOFF.json`, SHA-256 `a29950b1331eb29279913e9e9152b18b788a9434700f8a09f54e5434e700ba01` |
| Selection subset (100 objects) | SHA-256 `706ca2d1983c6ded18c1b83cf3823af6e71ef9e7bb9355f8cc3988836cbcfefb` |
| Full validation (3,999 objects) | SHA-256 `ac608112bae1a7e8816f46b8c4c65c04d090e1f8e4043a6fba6e48194760f7e6` |
| E2-02 smoke (16 objects, original order) | SHA-256 `bf6d7a84bd4683457bb8bbb2eedc91733662ebad8ca02d53f053a9acc96dc725` |
| Calibration | s0 = 0.0834045174642892 ABC coordinate units |
| E2-02 selected physical scale, K, beta, BW | 0.3336180698571568, 8, 0.25, 0.7 |
| Parent bandwidth | 0.5 |

Use the E1-07-localoff seed-42 epoch-70 network's frozen superpoint embeddings, predicted raw types and 22D primitive parameters, original point membership and original ABC coordinates. Use the existing validation cache and exact ID ordering, verify E2-00/E2-02 receipts, dependency/source hashes and selected/replayed artifacts. Never use held-out IDs or labels during validation selection. No model training or geometry fitting is required. Ground truth enters only the common scorer.

## 2. Kernel and implementation contract

Let q(p, j) be the squared physical distance from original point p to predicted primitive j. E2-02 uses mean(exp(-q/(2 sigma²))). E2-08 uses mean(exp(-q²/(2 tau²))) over the identical members of source superpoint i. Define tau = sigma² and store sigma (physical distance) and tau (squared distance) in reporting. Evaluate exp(-0.5 * (q / tau)²) in float64. At physical distance sigma, both kernels return exp(-0.5). With sigma=1, distance=2, E2-02 returns exp(-2) and E2-08 exp(-8). Aggregate the point-wise affinities, with no averaging of residuals before exponentiation. Allow numerical underflow to zero, reject invalid residuals and invalid scales. Preserve candidate ordering, exact member counts, directed matrix axes and chunk limits. Reuse E2-02 primitive decoder, graph construction, spectral eigensolver, fusion, fallback, MeanShift and original-point score. Unsupported nodes remain semantic fallback; beta=0 uses the unchanged parent path.

Add the following files.

- `configs/e2/e2_08_legacy_kernel.yaml` for the frozen reference and numeric policy.
- `utils/sp_member_legacy_affinity.py` for point kernel and chunked exact member reduction.
- `scripts/evaluate_sp_e2_legacy.py` for the shared matrix postprocessor and diagnostics.
- `scripts/sweep_sp_e2_legacy.py` for deterministic validation-only stages and receipts.
- `run_e2_08.sh` and `tests/e2_08/` for the independent launcher and tests.

## 3. Equal search budget and selection

Use `configs/e2/selection_protocol.yaml` through the same E2-02 selection helpers.

| Stage | IDs | Search |
|---|---:|---|
| A | 100 | Five physical scales {0.25, 0.5, 1, 2, 4} × s0, tau=sigma², K=8, beta=1, parent bandwidth 0.5. Promote two scales. |
| B | 100 | Two scales × K {4,8,10} × beta {0.25,0.5,1,2} × BW {0.3,0.5,0.7,0.85,1.0,1.3} = 144 trials including reused A trials. Separately retune semantic BW from the same grid. |
| C | 3,999 | Evaluate three B finalists, locked and retuned semantic controls. Evaluate the selected geometry setting at parent BW as a fixed-BW diagnostic if needed. |

Maximize mean per-object instance mIoU. Use the existing tie rule (1e-8 fractional tolerance, smaller beta, smaller K, physical sigma closer to s0, BW closer to parent, lexical trial ID). Each method selects independently; a negative result is valid. Write all attempted trials with both units, promotion order and reuse flags. Independently replay the winner on all validation objects and require identical ordered partition hashes, instance rows, masks and scores. The matched comparison uses E2-02's selected sigma/K/beta/BW, corresponding tau=sigma² (0.11130101653521476 ABC coordinate units squared). Compare against the archived E2-02 replay after confirming recomputed E2-02 scores and masks match; report independent selected settings separately. E2-08 held-out evaluation requires a later locked test stage. The previously completed E2-02 held-out result remains in the phase-one report and plays no role in this selection.

## 4. Diagnostics and acceptance

1. Unit-test calibration, physical distance 2, underflow, invalid inputs, a naive all-member loop at multiple scales, candidate ordering, empty candidates, point/candidate chunks, beta=0 parity and label isolation.
2. Run the fixed 16-object smoke. Reproduce the archived E2-02 smoke at its original settings (s0, K8, beta1, BW0.5), reproduce the parent semantic control and evaluate the legacy kernel; also compare at E2-02's selected settings. Export original-point predictions and W, A, normalized graph, eigenspectra and geometry features for the fixtures.
3. For each matched object report absolute W error (MAE/RMSE/max/p95), pairwise spectral and scaled geometry distance differences over common active nodes where defined, zero/unit affinity counts, directed-edge denominators (valid-candidate W entries including the diagonal, with near-saturation thresholds 1e-12 and 1-1e-12), candidate validity and active support, active-mask differences, partition ARI and partition-hash agreement. Report coverage/fallback/rank and raw type accuracy with original-point instance mIoU. If active sets differ, iteratively induce the common active set and report both methods on it as an additional diagnostic. Report timing and peak worker memory. Partition agreement is diagnostic, not a requirement for a different kernel.
4. On full validation, bind all output receipts to the frozen inputs, actual source hashes, dependency versions, split digests and selection settings. Compare independent winners, locked and retuned semantic controls, and matched physical settings. Save per-object and per-instance pairs, aggregate summaries, diagnostics and example matrices. Reproduce original type predictions throughout.
5. Run all earlier regression tests. Existing launchers, sources, configs and archived artifacts must remain intact. Record actual experiment results and command provenance in the E2-08 milestone report and experiment tracker.

## 5. Execution sequence

~~~bash
bash run_e2_08.sh test
E2_08_WORKERS=8 bash run_e2_08.sh smoke --split val
export E2_08_WORKERS=8 E2_08_MEM=12G E2_08_TIME=01:00:00
bash run_e2_08.sh sweep --split val --dry-run
# Obtain approval before the full Slurm runs.
bash run_e2_08.sh sweep --split val
bash run_e2_08.sh replay --split val --selection "$selection_json"
bash run_e2_08.sh compare --split val --selection "$selection_json" --replay "$replay_json"
~~~

Use the CPU-only inherited environment with one BLAS thread per worker. Write uniquely named stage directories beneath `results/e2/e2_08_legacy_kernel/` and Slurm logs beneath `logs/e2/e2_08_legacy_kernel/`. The independent replay and paired comparison must pass before declaring validation complete. No held-out evaluation in this implementation milestone.
