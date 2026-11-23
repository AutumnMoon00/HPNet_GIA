# E0-01 · XYZ + normal superpoint baseline

Implementation guide for milestones C and D of the [HPNet E0 specification](../HPNet_E0_Superpoint_Implementation_Spec.md). The experiment ID is **E0-01** and the run prefix is `e0_01_xyz_n_k8_uniform`.

The experiment asks whether an HPNet-style DGCNN can learn primitive-instance embeddings from fixed ABCParts superpoints. Each node gets six input channels, centroid XYZ and aggregated normal, and carries one prediction back to every original point it contains. Success requires a reproducible train-to-evaluation run, working variable-size graphs, and credible full-point metrics. The specification sets no minimum mIoU for the baseline.

## Starting point

- E0-00 full audit, Slurm job `4266`, verified 23,996 / 24,000 train, 3,999 / 3,999 validation, and 4,111 / 4,111 test objects. Every verified object had eligible instance supervision and valid aggregated normals. The mean per-object point-label ceilings were 95.48%, 95.52%, and 95.63%. Roughly 27% of original points belong to impure superpoints. Use these diagnostics when examining E0-01 failure cases. [Full audit](../results/e0/e0_00_data_audit/AUDIT.md)
- Four training IDs are absent from both the prepared manifest and the prepared HDF5 directory: `04722`, `10317`, `21759`, and `22497`. The E0-00 audit's `*_audited.txt` manifests list **attempted** IDs. They are not pass-only manifests. [Issue list](../results/e0/e0_00_data_audit/manifest_issues.csv)
- The E0-00 adapter already reads prepared HDF5, verifies alignment to original ABCParts rows, and derives features, targets, and masks. The legacy point-level model currently contains its own sampling and neighborhood behavior. Inspect current Git status and diffs before editing, especially any work in `models/dgcnn.py`. [Dataset adapter](../dataloader/SuperpointABCDataset.py) · [Legacy model](../models/dgcnn.py)

## Planned file changes

Paths in this table are the proposed implementation entry points. Confirm the current tree at the start of the coding session.

| Path | Work |
|---|---|
| `configs/e0/e0_01_xyz_n_k8_uniform.yaml` | Add the frozen baseline settings, split references, and validation protocol. |
| `dataloader/SuperpointABCDataset.py` | Reuse the E0-00 adapter. Add a narrow interface change only if required for targets, manifest loading, or efficient repeat reads. Preserve E0-00 validation and target semantics. |
| `models/sp_dgcnn.py` | Add the batch-one DGCNN and three node-level heads. Reuse compatible primitives and normalization from `models/dgcnn.py`. Prefer an additive implementation when legacy functions assume fixed neighborhoods or sampling. |
| `utils/sp_losses.py` | Add masked pull, push, type and analytic parameter losses. Check parity and parameter conventions against `utils/loss_utils.py`. |
| `utils/sp_clustering.py`, `utils/sp_metrics.py` | Add embedding mean shift, full-point expansion and matching. Check the existing mean-shift settings in `utils/abc_utils.py`. |
| `scripts/train_sp_e0.py`, `scripts/evaluate_sp_e0.py` | Add training and standalone evaluation with a shared evaluation path. Include debug prediction export and plots in the relevant runner. |
| `tests/test_sp_dataset.py`, `tests/test_sp_model.py`, `tests/test_sp_losses.py`, `tests/test_sp_metrics.py` | Add E0-01 contract tests and reuse `tests/test_e0_00_audit.py` for dataset regression coverage. |
| `run_e0_01_xyz_n_k8_uniform.sh` | Add the Slurm launcher and print the exact run commands at implementation handoff. |
| `EXPERIMENTS.md` | Record E0-01 runs, status, logs and result links during implementation. |

Keep changes to the legacy `train.py`, `trainer.py`, `option.py`, `dataloader/ABCDataset.py`, and point-level evaluation path out of the E0-01 patch where the new entry points suffice. Leave other experiment IDs for their own milestones.

## C1. Freeze data and check the adapter

1. Verify the E0-00 report, original and prepared dataset paths, and Conda environment. Resolve the four missing train objects before the baseline run. If their prepared files are regenerated, validate their schema and point order with the E0-00 reader. If the experiment uses the verified subset, explicitly record the four exclusions and why, then freeze the 23,996-object training manifest. Either route preserves the audited validation and test manifests.
2. Persist and hash the three split manifests. Check duplicates, pairwise overlap, listed-file coverage and counts. For each overfit stage, save a fixed list of training IDs. Choose examples with at least two eligible instances for the one-object check and varied node counts for the ten-object check.
3. Use the audit's original ABC coordinate frame and normal aggregation, including its deterministic cancellation fallback. Disable augmentation. Read `sp_centroid` and `sp_normal` as `float32[M,3]`. Preserve `point2sp[N]`, `sp_size[M]`, source GT and supervision masks for losses, metrics and export. Use the existing majority vote over eligible instances with more than 100 original points, the smallest-ID tie break, object-local IDs, and the winning instance's type and analytic target. Leave purity and node sizes as diagnostics.
4. Time repeated reads on a small fixed training sample before the pilot. If HDF5/source validation dominates throughput, use a validated read-through cache or a narrower reader backed by the verified inputs. Check cached and uncached records for identical order, masks and values on representative objects before enabling it.

**Pass when** split IDs are disjoint, coverage equals the frozen manifests, adapter regression tests pass, and checked small, ordinary and large objects return finite features and valid mappings. Verify that broadcasting indexed superpoint IDs through `point2sp` yields exactly `N` original rows and that `bincount(point2sp)` equals `sp_size`. Unexpected missing or invalid records fail preflight with the split, object ID and reason.

## C2. Implement the variable-size DGCNN

1. Accept centroid and normal tensors shaped `[1,M,3]` and return `embedding[1,M,128]`, `type_logits[1,M,10]`, and `param_pred[1,M,22]`. Check the 10 output channels against the raw ABCParts primitive IDs before wiring type labels. Keep the output node order identical to the input. Batch one CAD object at a time with no padding or node subsampling.
2. Use a normal-aware first graph following the local HPNet distance rule where compatible, then recompute later neighborhoods in learned feature space. Set `k_eff = min(8, M-1)` for `M > 1`, exclude self explicitly, and use a self-only edge for a singleton. If the legacy graph uses separate candidate and retained neighborhood sizes, clamp both safely and document the E0 policy. Ensure edge indexing and normalization work on CPU and with a singleton in training mode.
3. Keep the forward interface restricted to the two feature tensors. Include every real superpoint in graph building and pooling, including nodes with masked targets. Keep the three supervised heads separate and preserve the legacy analytic parameter layout.

**Pass when** CPU tests cover `M=1,2,5,20,100` and a real large object, with finite outputs and successful backward passes on nontrivial inputs. Check neighbor count/range and self exclusion for duplicate coordinates. Use an `M=37` ordered fixture to verify all nodes survive and ordering is preserved. With fixed features and weights, changing GT, purity or sizes leaves outputs identical. Run a smoke check of the original point-level entry point or its existing regression coverage after any shared-code edit.

## C3. Implement masks and supervised losses

1. Use `total = pull + push + 1.0 * type_loss + 0.1 * param_loss`. Give each eligible node equal weight within its loss reduction. For pull, compute the mean within each valid instance and average instances. For push, average distinct instance pairs. Use hinge margins `0.5` and `1.5`, respectively. Exclude ignored nodes from instance centers and apply no purity cutoff.
2. Use cross-entropy for raw type logits on valid instances with a known primitive ID. For analytic regression, require a valid node and `sp_param_valid`. The active slices are sphere `5:[0:4]`, plane `1:[4:8]`, cylinder `4:[8:15]`, and cone `3:[15:22]`. Check the local head's parameter normalization and document the E0 reduction. A suitable equal-node reduction averages squared error over each node's active slice, then averages valid analytic nodes within the object. Document any departure from the old per-type averaging or target/outlier handling.
3. Return differentiable zero for an empty component. Push is zero for fewer than two valid instances. Log component losses and mask fractions by node count and original-point count. Handle accumulation tails using the actual number of contributing objects, and skip the optimizer update for an entirely unsupervised window.

**Pass when** pull and push match the current repository loss on an all-valid uniform synthetic fixture. Test single and singleton instances, all-masked and no-analytic cases, type ignore IDs, active-slice gradients, and a mixture of eligible and ignored nodes. Verify impurity alone leaves an eligible node supervised and modifying sizes leaves E0-01 loss unchanged. Run a real-object optimizer step and confirm finite, nonzero gradients and updated weights.

## C4. One-object overfit and milestone handoff

Before the first overfit run, add the minimum embedding clustering, point expansion, and matching code from D1 to measure learning on the chosen training object. Save seed, object ID, effective config and initialization metrics. Compare with the same model at initialization using the same clustering and matching protocol. Freeze a diagnostic bandwidth or grid for this check and keep its results with the overfit artifacts.

**Pass when** the training objective improves, embeddings separate the selected object's eligible instances, and full-point matched mIoU improves over initialization. Record initial/final loss components, cluster counts, and matched mIoU. Save a side-by-side view of original instance GT, the partition and predicted instances aligned to the same original cloud. If improvement is absent, inspect masks, embedding distances, learning rate and cluster assignments before increasing run size. Report milestone C with commands, artifacts and any unresolved issues.

## D1. Complete the shared evaluator

1. In evaluation mode, feed only XYZ and normals to the model and cluster the 128D embedding with scikit-learn MeanShift, using `bin_seeding=False` and explicit bandwidth. Document the embedding normalization policy. A starting policy is Euclidean distance on the raw embeddings, consistent with the training margins. Handle singleton and all-equal embeddings with a single cluster. Pin and record the clustering library version.
2. Expand predicted instance and type IDs to original point order with `sp_pred[point2sp]`. Compute the per-object IoU matrix on original points, then use rectangular Hungarian assignment to maximize total IoU. A starting evaluation policy scores every original nonnegative instance ID, including small instances, masks negative GT points before building intersections and unions, counts unmatched GT instances as zero, and records surplus predicted clusters. Report objects with no evaluable GT explicitly. Average object mIoU equally across objects. Report type accuracy on points with known raw type IDs and valid original instances. Keep raw IDs for scoring and document the presentation mapping.
3. Also record per-type instance IoU, cluster counts and split/merge diagnostics. Report small-instance recall by intersecting SP count (1, 2, 3–5, >5), with a fixed definition such as matched IoU ≥ 0.5. Include synchronized GPU forward timing, end-to-end time per object with a stated I/O and export boundary, and peak allocated GPU memory. Track partition accuracy ceiling separately from instance mIoU.

**Pass when** a permuted perfect partition scores 1, fragmentation and merging reduce the score, missing GT matches score zero, and tests cover extra predictions, ignored points, known type labels and empty GT. Test exact indexed expansion on a known mapping and deterministic clustering of singleton and identical embeddings. Run the same checkpoint twice on a fixed evaluation subset and compare cluster assignments or partitions and metrics within a recorded tolerance.

## D2. Train and select using validation

Freeze the run config before launching the pilot. Start with seed `42`, Adam at `1e-3`, weight decay `0`, batch one object, and eight-object gradient accumulation. Use a deterministic train order per seed, record the effective batch behavior and keep augmentation disabled. Configure the learning-rate schedule, max epochs, validation cadence, and early stopping. The specification suggests a 50-epoch pilot, validation every 3–5 epochs and at the end, then a full schedule such as up to 150 epochs with patience of 20 validation checks. Record deviations and keep pilot and full-run output directories distinct.

1. Overfit the fixed ten-object sample. Verify variable node counts train through the normal runner, inspect per-object outcomes, and save the sample IDs and learning curves.
2. Run a short train-to-validation smoke job from the saved YAML. Check configuration loading, deterministic seeding, accumulation, validation, checkpoint save/load, CSV metrics and debug exports. If resume is supported, verify restoration of optimizer, scheduler, epoch and RNG state. Validate checkpoint loading with the standalone evaluator.
3. Run the seed-42 pilot on the frozen training manifest and evaluate at fixed intervals on the frozen validation IDs. If a validation subset is used for iteration speed, persist it and state its role. Use the full frozen validation split for final selection or confirmation.
4. Predeclare a validation-only bandwidth grid such as `[0.3, 0.5, 0.7, 0.85, 1.0, 1.3]` and a deterministic tie rule such as earliest epoch, then lowest bandwidth. Select the checkpoint and its single global bandwidth by validation point-instance mIoU. Save per-epoch sweep scores and the selected pair. Use the same rule for early stopping and reproduce the selected score with the standalone evaluator.
5. Run the full baseline schedule once the pilot meets its gates and the protocol is frozen. Confirm that held-out evaluation reads the saved selection and bandwidth. Evaluate the frozen checkpoint(s) on test only after selection ends. Seeds `123` and `3407` are for the later multi-seed baseline once the protocol is stable. Report per-seed metrics and mean ± standard deviation when those runs exist.

**Pass when** full training and validation finish from the saved config, the best checkpoint reproduces its validation metrics, and held-out test uses the frozen checkpoint and settings. Scientific results should include the initialization sanity comparison and explain poor cases using partition impurity, small-instance support, splits and merges.

## D3. Slurm, artifacts, and completion

Follow the existing Conda and Slurm patterns in [the E0-00 launcher](../run_e0_00_data_audit.sh) and [the point-level evaluation launcher](../validate_abc.sh). Confirm `hpnet_l40s`, GPU partition, research QoS, data visibility and CUDA before GPU training. Request one GPU for training with CPU, memory and wall time sized from the smoke job. Keep CPU tests runnable separately. Create `logs/e0_01_xyz_n_k8_uniform/` before `sbatch` opens its job-specific stdout and stderr. Use unique job directories and write queued/running/completed/failed status with links in the tracker.

Proposed launcher modes for the coding agent to implement and verify from the repository root:

```bash
bash run_e0_01_xyz_n_k8_uniform.sh test
bash run_e0_01_xyz_n_k8_uniform.sh overfit-one
bash run_e0_01_xyz_n_k8_uniform.sh overfit-ten
bash run_e0_01_xyz_n_k8_uniform.sh smoke
bash run_e0_01_xyz_n_k8_uniform.sh pilot
bash run_e0_01_xyz_n_k8_uniform.sh full
bash run_e0_01_xyz_n_k8_uniform.sh evaluate --checkpoint <path> --split test
```

Under `results/e0/e0_01_xyz_n_k8_uniform/seed_<seed>/<run-id>/`, save the resolved config and checksum, Git SHA and working-tree provenance, environment versions, seed, manifests and hashes, type mapping, normalization policy, metrics, validation bandwidth sweep, selected checkpoint, timing definition, and plots. Include loss/validation curves, predicted versus GT cluster counts, and fixed representative full-point prediction exports with `point2sp` and original object references. Show at least five lowest-mIoU and five representative strong objects with object IDs and superpoint counts. Reference the E0-00 size and purity figures in the baseline report.

**Pass when** the launcher passes shell syntax checks and the smoke job writes its own logs, tracker entries, and usable artifacts. Report C and D separately using the template in the [parent specification](../HPNet_E0_Superpoint_Implementation_Spec.md#14-agent-completion-report-template). Mark unexecuted checks `NOT RUN` with the reason and exact command. Report E0-01's completed gates separately from the comparisons and ablations scheduled under other experiment IDs.
