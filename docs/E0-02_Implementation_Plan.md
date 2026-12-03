# E0-02 · Point-count-weighted superpoint supervision

Implement the E0-02 portion of milestone E. The run prefix is `e0_02_xyz_n_k8_countweighted`. The experiment asks whether giving larger superpoints more influence during training improves full-point matched instance mIoU, and what happens to primitives supported by only one or two superpoints. A reproducible comparison is the completion criterion, including when weighting reduces accuracy. [Parent specification](../HPNet_E0_Superpoint_Implementation_Spec.md#e0-02--count-weighted-supervision) · [E0-01 implementation plan](E0-01_Implementation_Plan.md)

## Starting point

Use the completed seed-42 **full** baseline, Slurm job `4372`, as the paired reference. It trained for 150 epochs. Validation selected epoch 60 at bandwidth 0.5. Matched mIoU was 64.98% on the 100-object selection subset, 61.97% on all 3,999 validation objects, and 61.73% on all 4,111 test objects. Test type accuracy was 78.46%. Use the saved per-object and per-instance records for comparisons at full precision. [Selection](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/selection.json) · [Full validation](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/full_validation/REPORT.md) · [Held-out test](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/held_out_test/REPORT.md)

Inspect Git status and existing local work before editing. The dataset already supplies the original point count of each node as `sp_size[M]`, and the cached reader retains it. The model accepts only centroid XYZ and aggregated normal. Training and evaluation already call the same loss function with `**cfg["loss"]`. Implement weighting there. [Dataset](../dataloader/SuperpointABCDataset.py) · [Run data](../scripts/sp_e0_data.py) · [Current reductions](../utils/sp_losses.py)

## Planned file changes

| Path | Work |
|---|---|
| `configs/e0/e0_02_xyz_n_k8_countweighted.yaml` | Derive the new protocol from the saved full-run YAML. Set the experiment name and `loss.node_weighting: point_count`. |
| `utils/sp_losses.py` | Support `uniform` and `point_count`. Default an omitted policy to `uniform` so old configs and checkpoints replay. |
| `scripts/sp_e0_data.py`, `scripts/evaluate_sp_e0.py` | Resolve the experiment identity from the protocol in provenance, the copied launcher, and report titles. Preserve existing config and manifest checksum verification. |
| `run_e0_02_xyz_n_k8_countweighted.sh` | Reuse the E0-01 Slurm workflow. Pass the E0-02 YAML explicitly to training and use the checkpoint's saved protocol for evaluation. Set the E0-02 job names, paths, and tracker entries. |
| `tests/test_sp_losses.py` | Add weighted-reduction and backward-compatibility fixtures. Reuse existing dataset, model, metric, and accumulation coverage. |
| `EXPERIMENTS.md`, `docs/E0-02_Milestone_Report.md` | Record actual jobs and artifacts, the paired comparison, and limitations. |

## E1. Freeze the comparison

1. Compare parsed configs against job 4372's saved protocol, treating an omitted baseline weighting key as `uniform`. The experimental difference is the loss weighting policy. Keep the archived baseline YAML byte-for-byte readable by the checkpoint digest check. [Baseline protocol](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/protocol.yaml)
2. Verify identical hashes for the train, validation, test, one-object, ten-object and validation-subset lists. Use the same 23,996 training objects and the four recorded exclusions. Reuse the validated partition, original coordinate frame, normal aggregation, majority-instance targets, eligibility masks, and disabled augmentation. At preflight, check positive integer counts of shape `[M]` and equality to `bincount(point2sp)` on representative records. [Manifest checksums](../configs/e0/manifests/SHA256SUMS)
3. Use seed 42, the same initialization procedure and object order, XYZ + normal DGCNN, k=8, and identical heads. Start full training from seed 42 independently of the pilot and baseline weights. Preserve Adam at 0.001, zero weight decay, batch one, eight-object accumulation, LR milestones 60 and 110 with factor 0.3, validation cadence, and patience of 20 checks.

**Pass when** the normalized config diff and manifest checks establish a single experimental variable and the old E0-01 protocol still loads.

## E2. Implement the weighted reductions

For each object, let `w[i] = sp_size[i]`. Use the full membership count even for an impure node. Apply each component's existing mask before computing its numerator and denominator. For a nonempty eligible set S, define its weighted mean as `sum(w[i] * value[i] for i in S) / sum(w[i] for i in S)`.

| Component | Required reduction |
|---|---|
| Instance centers | For each valid object-local instance, take the weighted mean of its node embeddings. |
| Pull | Within each instance take the weighted mean of `max(0, norm(embedding[i] - center) - 0.5)`. Average these instance losses equally within the object. |
| Push | Use the new centers and take the ordinary mean of `max(0, 1.5 - distance)` over distinct unordered instance pairs. |
| Type | Take the weighted mean of unreduced cross-entropy over valid nodes with a known raw type ID (0–9). |
| Analytic parameters | Compute each eligible node's MSE over its active slice, then take one weighted mean across all eligible analytic nodes in the object. Use sphere `5:[0:4]`, plane `1:[4:8]`, cylinder `4:[8:15]`, cone `3:[15:22]`, and the existing parameter-valid mask. |

Use `total = pull + push + type_loss + 0.1 * param_loss`. Preserve differentiable zeros for empty masks and for push with fewer than two instances. Average gradients over contributing objects, including accumulation tails. Use the prediction device and a suitable floating dtype for weights. Compute the reductions directly on nodes. Size enters supervision and diagnostics only. Forward inference, raw-embedding MeanShift, original-point expansion, and Hungarian scoring use the baseline implementation.

**Pass when** both training and evaluator loss diagnostics use the resolved policy, unsupported policy names fail clearly, and an E0-01 call with no weighting argument retains baseline behavior.

## E3. Verify loss values and gradients before GPU runs

1. **Hand-computed embedding fixture.** Use scalar embeddings 0 and 2 in instance A with sizes 1 and 3. Instance B has one embedding at 2.5. The weighted A center is 1.5, its pull is 0.25, object pull is 0.125, and push is 0.5. Under uniform weighting the A center is 1, object pull is 0.25, and push is zero. This exercises the outer instance average and the effect of weighted centers on push.
2. **Type and parameter fixtures.** Give two eligible nodes sizes 1 and 100 and distinct known per-node losses. Expect `(L1 + 100 * L2) / 101` for each applicable head. Include different analytic slice widths, inactive NaNs, a large ignored node, an unknown type and a masked analytic target. Check mask-specific denominators and zero gradients for excluded nodes and inactive coordinates.
3. **Independent reference.** On a tiny object, repeat each node's prediction and assigned targets by its integer size and run the existing uniform loss. Compare every component and gradients back to the original predictions with the direct weighted calculation. Repeat rows only in this test. Equal sizes must reproduce uniform results, and multiplying every size by the same positive constant must preserve weighted losses.
4. **Regression and integration.** Run the audit and existing E0-01 CPU tests, including all-masked, singleton, no-analytic and tail cases. Confirm changing only sizes preserves predictions for fixed features and weights. Run a real-object weighted optimizer step and check finite losses, finite nonzero gradients, and updated weights. Replay a saved E0-01 checkpoint on its selection subset using the shared evaluator.

**Pass when** numerical fixtures and gradient checks pass within a recorded tolerance, and baseline replay reproduces its selection score and partitions under the existing checks.

## E4. Train, select, and evaluate

Use the existing launcher modes and `hpnet_l40s` environment. Proposed commands below refer to the launcher the implementing agent will add. Substitute the actual successful pilot job ID before submitting the full run.

```bash
bash -n run_e0_02_xyz_n_k8_countweighted.sh
bash run_e0_02_xyz_n_k8_countweighted.sh test
bash run_e0_02_xyz_n_k8_countweighted.sh overfit-one
bash run_e0_02_xyz_n_k8_countweighted.sh overfit-ten
bash run_e0_02_xyz_n_k8_countweighted.sh smoke
bash run_e0_02_xyz_n_k8_countweighted.sh pilot
AFTER_JOB="$pilot_job_id" bash run_e0_02_xyz_n_k8_countweighted.sh full
```

1. Use the frozen overfit IDs and 160-epoch diagnostic runs at bandwidth 0.85. Compare initialization and final objective, cluster counts and full-point mIoU. Investigate failed overfit gates before scaling. Run the two-epoch smoke test on ten training and three validation objects. Verify partial accumulation, report identity, exports, checkpoint reload and standalone selection replay.
2. Run the 50-epoch pilot, then the full schedule of up to 150 epochs. If jobs are queued together, inspect the full job's explicit Slurm `afterok` dependency. Validate every five epochs and at the end on the same 100 IDs. Sweep bandwidths `[0.3, 0.5, 0.7, 0.85, 1.0, 1.3]`. Select E0-02's own checkpoint and bandwidth by highest mean object mIoU, breaking ties by earliest epoch then lowest bandwidth.
3. Replay the selected pair, confirm it on all 3,999 validation objects, then evaluate the selected full-run checkpoint on the 4,111 held-out objects. Retain the baseline equal-object scoring and support-bin definitions. Keep test outcomes out of checkpoint and bandwidth selection.
4. Write unique results under `results/e0/e0_02_xyz_n_k8_countweighted/seed_42/<mode>-<job>/` and Slurm output under `logs/e0_02_xyz_n_k8_countweighted/`. Save the exact protocol, resolved config, manifest hashes, provenance, source snapshot, checkpoint digest, training CSV, sweep, curves, per-object and per-instance metrics, timing and fixed prediction exports. Log total, pull, push, type and parameter losses, LR, optimizer steps and mask coverage every epoch. Label each curve with its weighting policy because the two objectives average errors differently.

**Pass when** the saved protocol reproduces the selected subset score and partitions, full validation and test have the expected object IDs, and tracker entries link to completed jobs and readable artifacts.

## E5. Report the paired result

Join the two full runs by split and original object ID, and instance records by object and original GT ID. Verify identical evaluated IDs, GT counts and partition ceilings. Report E0-01, E0-02 and the signed difference in percentage points for full validation and test mIoU, known-type point accuracy and per-type instance IoU. Include selected epoch and bandwidth. Record forward time, end-to-end time and peak GPU memory with the same timing boundaries.

Report recall at matched IoU ≥ 0.5 for GT instances touching 1, 2, 3–5 and >5 superpoints, with denominators. The E0-01 test recalls are 49.49%, 41.68%, 37.50% and 56.14% respectively. For unusually large superpoints, use each object's largest-node share `max(sp_size) / sum(sp_size)`. Define the high-share group using the 90th percentile on the frozen training objects, record the threshold, and apply it to both methods on validation and test. Report group counts and paired mIoU changes for high-share and remaining objects. Inspect representative gains and losses alongside purity, split/merge counts, and matched predictions on the same original cloud.

**Pass when** the milestone E report answers whether gains in overall mIoU coincide with changes in small-instance recall or sensitivity to large superpoints. State the single-seed scope and record any unexecuted checks as `NOT RUN` with reason and exact command. Use the parent specification's completion template. [Milestone report template](../HPNet_E0_Superpoint_Implementation_Spec.md#14-agent-completion-report-template)
