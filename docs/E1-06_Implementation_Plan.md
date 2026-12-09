# E1-06 implementation plan · All geometry, early fusion

## Objective and scope

Implement `e1_06_allgeom_early` as the optional seed-42 fusion-location ablation. Use the same nine standardized geometry channels as E1-04, feed them into the first EdgeConv, and compare the selected early- and late-fusion models on the same objects. The first graph uses the frozen XYZ/normal rule. Later graphs use learned features, so they can respond to geometry. Report the architecture, parameter count and runtime differences as part of the comparison. E1-04 is the primary reference. E1-01 and E1-05 provide context for the completed late-fusion results. Track E1-02 and E1-03 separately in the primary study. [E1 specification, early fusion](../HPNet_E1_Geometric_Features_Implementation_Spec.md#73-optional-early-fusion-e1-06)

## Starting evidence and frozen references

| Artifact | Verified starting point |
|---|---|
| E0-02 `full-4845` | Frozen training and scoring protocol. Selected epoch 100 and bandwidth 0.5. [Reference lock](../results/e1/reference_lock.json) |
| E1-00 audit `full-4938` | Verified `geom_v1` sidecars for 23,996 train, 3,999 validation and 4,111 test objects. Training-only scaler SHA256 `6824834c28bba359f7a75c03583a34dad0fb51da19e1c3fc5f59dad2fb52ff30`. [Inventory](../results/e1/e1_00_geometry_audit/full-4938/cache_manifest.csv) · [Scaler](../results/e1/e1_00_geometry_audit/full-4938/train_scaler.json) |
| E1-04 `full-6634` | Completed full training, selection replay and both full-validation evaluations. Epoch 80, bandwidth 0.5, selection mIoU 67.59%, full-validation mIoU 64.08%, known-type point accuracy 81.92%, and 1,460,992 trainable parameters. Freeze this run as the comparison reference. [Saved selection](../results/e1/e1_04_allgeom_late/seed_42/full-6634/selection.json) · [Validation](../results/e1/e1_04_allgeom_late/seed_42/full-6634/full_validation/evaluation.json) |
| E1-01 `full-4972` and E1-05 `full-4973` | Completed seed-42 full runs with validation mIoU of 63.72% and 61.97%, respectively. Keep the saved runs available for compatibility checks. [E1-01 validation](../results/e1/e1_01_pca_late/seed_42/full-4972/full_validation/evaluation.json) · [E1-05 validation](../results/e1/e1_05_fusion_control/seed_42/full-4973/full_validation/evaluation.json) |

Slurm job `6635` completed all three E1-04 paired validation comparisons. E1-04 held-out scoring is pending in the archived results. The E1-06 validation comparison can proceed with the saved validation outputs. [E1-04 versus PCA](../results/e1/e1_04_allgeom_late/seed_42/full-6634/vs_pca_val/REPORT.md)

## A. Set up an additive implementation

1. Before coding, capture the Git HEAD, status and a checksum manifest of the source and configs used by the existing runs, including untracked E1 files. Save a versioned copy of that working-tree source under `results/e1/source_snapshots/` and verify its checksum. Preserve pre-existing edits. The snapshot should include the current E1-04 comparison code and launcher as well as the earlier paths. Keep the prepared/original datasets, feature cache, scaler, reference lock, manifests and archived run directories read-only throughout E1-06.
2. Add the files below. Leave existing launchers, configs, model classes, protocol registries, training and evaluation entry points, shared helpers and tests intact. In particular, keep `run_e1.sh` and `experiments/e1/` in service for the late-fusion runs. The current E1 training entry point constructs the late-fusion model and logs gradients on its geometry MLP and residual branch. Use an E1-06 trainer with early-fusion diagnostics and reuse the existing loss, optimizer update, data and metric functions. Reuse the model-agnostic scoring function from `experiments.e1.evaluate` with an instantiated early-fusion model. Avoid runtime changes to the old model or variant registry.

| Proposed new path | Responsibility |
|---|---|
| `configs/e1/e1_06_allgeom_early.yaml` | Permanent experiment ID, architecture ID `early_edgeconv_15_v1`, all-active mask, frozen E0-02 lock and E1-00 audit references. |
| `models/sp_geom_early_fusion.py` | Early-fusion DGCNN using the existing superpoint modules and graph helpers. |
| `experiments/e1_06/protocol.py` | Resolve and verify the early-fusion protocol and save the complete run provenance. Reuse saved-artifact constants, contract fields, and manifest setup helpers where applicable. |
| `experiments/e1_06/train.py`, `evaluate.py` | E1-06 training and checkpoint evaluation, using the existing E1 records, tensor adapter and scoring function and the frozen E0-02 losses. |
| `experiments/e1_06/compare.py` | Pair E1-06 with the frozen E1-04 run, with architecture-specific checkpoint loading for prediction examples. Reuse the existing CSV pairing and label matching helpers. |
| `run_e1_06.sh`, `tests/test_e1_06.py` | Dedicated Slurm launcher and targeted architecture, protocol and checkpoint compatibility tests. |

3. Use `results/e1/e1_06_allgeom_early/seed_42/<stage>-<job-id>/` and `logs/e1_06_allgeom_early/` for E1-06. Create fresh output directories for retries. Archive the resolved protocol, ordered hashed manifests, source snapshot covering any imported training and scoring helpers, software/GPU provenance and checkpoint digest per run. At the end, verify the baseline source checksums and confirm the diff contains only E1-06 additions and any separate tracker entry. [Current late-fusion launcher](../run_e1.sh) · [Earlier preservation plan](E1-01_Implementation_Plan.md)

**Pass when** E1-06 resolves against the frozen assets, the full protocol matches E1-04 apart from experiment identity and architecture, and separate entry points and output paths protect all existing runs.

## B. Implement and verify the early-fusion path

1. Use the existing E1 record adapter to verify source and node identity, read the sidecar and apply the production scaler in the same row order as E1-04. Pass `xyz[1,M,3]`, `normal[1,M,3]` and `geom[1,M,9]` to the new model. The nine geometry slots are `lambda1, lambda2, lambda3, linearity, planarity, scattering, surface_variation, normal_var_rad, log_point_count`, with mask `[1, 1, 1, 1, 1, 1, 1, 1, 1]`. Verify at least one real cached object against its raw values, production scaler and node mapping. Use the same fixed superpoint partition and include every node in the graph regardless of its supervision mask. [E1 record adapter](../experiments/e1/data.py)
2. Compute the first neighbor indices with `neighbors(xyz, k, normal)` and the archived `k=8`. Preserve the normal-aware distance, self-exclusion and `min(k, M-1)` cap for multiple nodes, plus the single-node self-edge. In the first EdgeConv, build `(x_j - x_i, x_i)` from all 15 channels using the precomputed indices. The tensor is `[1,30,M,k_eff]`. Widen only the first convolution from 12 to 30 input channels and retain its 64 outputs, bias setting, GroupNorm and activation. Construct both later graphs with the existing learned-feature rule. Reuse the E0 global aggregation and 256-channel trunk and feed the trunk directly to the original heads. Preserve `embedding[1,M,128]`, `type_logits[1,M,10]`, `param_pred[1,M,22]` and the existing analytic direction normalization. The expected count is 1,320,992 parameters from the E0 backbone's 1,319,840 plus `18 × 64 = 1,152` first-layer weights. Measure and log the actual count and its difference from E1-04. [E0 superpoint model](../models/sp_dgcnn.py) · [E1-04 model](../models/sp_geom_fusion.py)
3. Build checkpoints from scratch with the same seed and documented PyTorch initialization policy. For reproducible initialization of the common modules, construct the E0 modules in their existing order before replacing the first convolution. Save a checkpoint contract containing the exact experiment, architecture, mask, schema, cache inventory, scaler and reference-lock digests, along with the saved protocol and manifest checksums. The evaluator selects the model from the saved identity, verifies the contract and loads strictly. Reject swapped early/late checkpoints, changed feature or protocol identities, and changed manifests before scoring.

| Gate | Required result |
|---|---|
| First graph and edge tensor | For identical XYZ/normals, independently capture E0 and E1-06 first indices and require exact equality, including singleton and capped-k cases. Change geometry at fixed weights and inputs, require identical first indices and verify the expected change in the 30-channel edge tensor and at least one head output on a nondegenerate fixture. Verify later kNN receives the learned tensors. |
| Shapes, order and gradients | Use `M=1,2,5,20,37,100` and a real high-node-count object. Verify output shapes, finite values and gradients, and node permutation on a tie-free fixture. Verify that the widened geometry columns of the first convolution receive a finite, nonzero gradient under the existing loss on a suitable supervised fixture. Keep direction normalization and analytic masks consistent with E0-02. |
| E0 parity | For testing, copy the E0 first-layer weights into early indices `0:6` and `15:21` of the 30-channel input and zero the geometry columns. Copy the remaining E0 weights directly. Check outputs and losses within declared numerical tolerance and verify the clustered partition on a fixed sample. The wider convolution can use a different numerical kernel. Use scratch weights for the experimental runs. |
| Legacy entry points | Run the existing E0/E1 regression suite and use the original evaluator to replay saved E1-01, E1-04 and E1-05 selections into fresh E1-06 compatibility output directories. Each replay must match its archived score within `1e-8` and all 100 object partition hashes. Show that the old launcher syntax and configs still work. |

## C. Run the preflight stages and full experiment

The commands below are the proposed interface for the implementation. Check the `hpnet_l40s` environment, input paths and scheduler settings on the compute node. Use one L40S and size the full job from the measured smoke and pilot behavior. Follow the repository's Slurm conventions. Run the unit and compatibility checks, then the frozen one-object and ten-object overfit diagnostics and a train-to-evaluation smoke. Use loss improvement and meaningful embedding separation on the diagnostic sets, finite gradients and standalone checkpoint replay as gates. Use a seed-42 pilot with the frozen 50-epoch budget to verify runtime and stability against the archived E1-04 pilot. Keep pilot scores separate from the full-budget comparison. Obtain approval for the pilot and full GPU submissions under the specification. [E1 integration gates](../HPNet_E1_Geometric_Features_Implementation_Spec.md#124-integration-stages)

```bash
bash -n run_e1_06.sh
bash run_e1_06.sh test
bash run_e1_06.sh overfit-one --seed 42
bash run_e1_06.sh overfit-ten --seed 42
bash run_e1_06.sh smoke --seed 42
bash run_e1_06.sh pilot --seed 42
bash run_e1_06.sh full --seed 42
```

Inherit the saved E0-02 count-weighted reductions and frozen E1-04 settings. Train one object per forward, with the archived eight-object accumulation windows and contributing-object normalization, augmentation disabled, Adam at 0.001, LR drops at 60 and 110 with gamma 0.3, the same per-epoch seed-derived order, and the same early stopping within the 150-epoch full budget. Verify the order hashes and optimization settings against E1-04. Use its frozen 100-object selection subset every five epochs and at the final epoch and the bandwidth grid `[0.3, 0.5, 0.7, 0.85, 1.0, 1.3]`. Cluster the raw 128D descriptor with the existing MeanShift policy and score expanded predictions on original points. Select maximum matched instance mIoU, breaking ties by earliest epoch and lowest bandwidth. Archive the training log, sweep, selected pair and its checkpoint hash.

Replay the chosen checkpoint in a separate process on the same ordered 100 objects. Require exact per-object partition hashes and mIoU within `1e-8` of the saved selection. Then score all 3,999 validation objects at E1-06's own bandwidth and document the fixed-parent-bandwidth diagnostic at 0.5. If the selected bandwidth is already 0.5, link the same evaluation for both roles and state that the settings coincide. Use successful validation and replay as dependencies for paired reporting. [E1-04 training and evaluation plan](E1-04_Implementation_Plan.md#c-execute-the-full-run-after-approval)

## D. Compare with E1-04 and report

Pair E1-06 with E1-04 `full-6634`, using each model's own selected epoch and bandwidth. Verify both full-run selections, checkpoint and protocol hashes, the frozen E1-04 reference identity and identical split manifests. Allow only the declared experiment and architecture differences in the training protocol. Require complete unique object IDs, pair instances by original object and GT instance IDs, and check matching GT support, known-type point totals and partition accuracy ceilings. Exercise the report on fixtures before the full run and reject an incompatible protocol, a pilot and a swapped split. Replay saved prediction examples with the appropriate model per checkpoint and verify their partition hashes. [Existing E1 comparison](../experiments/e1/compare.py)

```bash
run="results/e1/e1_06_allgeom_early/seed_42/full-${train_job}"
late="results/e1/e1_04_allgeom_late/seed_42/full-6634"
python -m experiments.e1_06.compare --run "$run" --reference "$late" \
    --split val --output "$run/vs_late_val"
```

Write `docs/E1-06_Milestone_Report.md` and record the actual commands, job IDs, statuses, exit codes and artifact links in the experiment tracker during implementation. Include:

- Selected epoch, bandwidth, selection and full-validation mIoU, and the signed percentage-point change relative to E1-04. Label results as seed 42. Report failures or regressions as measured.
- The paired per-object mIoU distribution, per-type matched instance IoU, known-type point accuracy with denominators, and recall at matched IoU ≥ 0.5 for instances touching 1, 2, 3–5 and more than 5 superpoints. Include cluster counts, splits, merges and paired results by node count, purity, primitive category and the frozen E0-02 largest-node-share threshold.
- Training and full-validation pull, push, type and parameter losses at the selected epoch and checkpoint. Report analytic supervision counts by primitive type in eligible superpoints and represented original points, including zero support. Discuss the effects on segmentation, type and parameter quality.
- Actual parameter counts, synchronized forward time, end-to-end time with the same I/O and export scope, peak allocated GPU memory and inherited cache/read/extraction costs. Report first-graph parity and, on fixed examples, how the later learned-space neighborhoods respond to geometry. Include representative fixed-ID exports and the largest paired gains and losses. Interpret results as an early-versus-late architecture comparison with different parameter counts and potentially different later graphs. [E1 reporting requirements](../HPNet_E1_Geometric_Features_Implementation_Spec.md#102-required-metrics)

Predeclare E1-04 as the held-out comparison. After checkpoint selection and validation are final and held-out scoring is authorized, evaluate all 4,111 test objects once with the frozen E1-06 pair. Use the corresponding archived E1-04 test outputs when available. If absent, record the paired test comparison as pending until E1-04's own authorized scoring produces them. Use validation for model ranking and any E2 parent decision under the full study protocol.

**Validation milestone complete when** the previous entry points pass compatibility checks, the seed-42 E1-06 full run and replay pass, all 3,999 validation objects are scored, and the paired E1-04 validation report and milestone report are saved. Report held-out completion separately with the actual test coverage and paired results.
