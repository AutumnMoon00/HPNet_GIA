# E2-01 · Centroid consistency implementation plan

## Objective and scope

Implement `E2-01` (`e2_01_centroid_consistency`), the centroid control for E2-02. For each object, measure how well each superpoint centroid agrees with each frozen predicted analytic primitive. Build a spectral descriptor from the valid induced graph, combine it with the parent embedding, and score the resulting MeanShift partition on the original points. Compare with locked and retuned semantic-only references. E2-01 runs on cached predictions and includes validation selection only. E2-02 will reuse the downstream graph, spectral, fusion, and evaluation code and supply its own member-point affinity. [E2 specification](../HPNet_E2_Geometric_Consistency_Implementation_Spec.md)

## Starting evidence and frozen inputs

| Input | Implementation contract |
|---|---|
| E2-00 handoff | Require the explicit `PASS` receipt from audit job 7046 and verify the SHA256 of each artifact it lists. Resolve paths from that receipt. [Handoff](../results/e2/E2_00_HANDOFF-audit-7046-20604b6a.json) |
| Parent and baseline | E1-07-localoff `full-6995`, seed 42, epoch 70. Raw 128-dimensional embedding, saved MeanShift bandwidth 0.5. Matched instance mIoU 64.418139% and known-type point accuracy 82.225001% on 3,999 validation objects. E2-00 reproduced all 3,999 partition hashes and 67,738 instance rows. [Reference lock](../results/e2/reference_lock.json) · [Milestone report](E2-00_Milestone_Report.md) |
| Prediction inventory | Use the handoff's `validation_manifest` and `pred_v1` schema. Preserve the 3,999 ordered validation IDs, the separate ordered 100-ID `validation_subset`, the original superpoint order and `point2sp`. Read the existing HDF5 sidecars. |
| Geometry policy | Plane, sphere and cylinder are enabled. Preserve `unsupported_spline` and `unverified_cone_layout` exclusions from the audited decoder. All nodes retain their semantic rows and raw type predictions. The audit accepted 243,683 of 424,476 nodes, covering 68.28% of original points before graph pruning. |
| Scale and selection | `s0 = 0.0834045174642892` ABC coordinate units, measured on the frozen 100 training calibration objects. Resolve it from the handoff's calibration JSON. Use the archived staged search and tie rules. [Selection protocol](../configs/e2/selection_protocol.yaml) |

Use the preservation pattern in the earlier implementation plans. Record branch, SHA and working-tree status before coding. Add E2-01 files and new result directories, and treat earlier source, launchers, manifests, HDF5 data, caches and results as read-only. Add an experiment tracker entry after execution. [E2-00 plan](E2-00_Implementation_Plan.md) · [E1-06 plan](E1-06_Implementation_Plan.md)

## A. Build the cache reader and experiment entry points

| Proposed new path | Responsibility |
|---|---|
| `configs/e2/e2_01_centroid_consistency.yaml` | Permanent ID and prefix, E2-00 receipt pointer, centroid affinity, graph/spectral/fusion constants, and checksummed selection-protocol reference. |
| `scripts/sp_e2_validation.py` | Resolve receipt and candidate configurations, load validated source records and cached predictions, and expose separate postprocessing and evaluation inputs. |
| `utils/sp_geometric_consistency.py` | Directed centroid affinities and the shared valid induced graph. |
| `utils/sp_spectral.py`, `utils/sp_hybrid_features.py` | Shared spectral descriptor and RMS-scale fusion. |
| `scripts/evaluate_sp_e2.py`, `scripts/sweep_sp_e2.py` | Semantic controls, single-configuration evaluation, staged search, paired reports, and provenance. |
| `run_e2_01.sh`, `tests/e2/test_centroid_consistency.py`, `tests/e2/test_e2_01_evaluation.py` | Dedicated launcher, numerical fixtures, end-to-end gates, and runner checks. |

1. Check the receipt, locked parent checkpoint and manifest digests, calibration and decoder identities, and recorded schema before scoring. Require the exact ordered validation inventory and enforce selection subset membership. Reject missing, duplicated, stale, reordered or mismatched records. Keep string IDs with leading zeros.
2. Read the audit run's `provenance.json` producer and bind it to the reference lock and receipt. Use `experiments.e1_07.data.Records` and `scripts.sp_e2_data.object_record(records, index, producer)` to reconstruct the expected identity from the live input, without loading the model. Compare mapping/geometry digests and N/M against the manifest. Call `utils.sp_e2_prediction_cache.read(path, identity, checksum)` and compare the payload digest with the manifest. Prefer bounded reads per object and share each read across configurations evaluated together. Use the validated `sp_centroid` as stored in the parent input, in original ABC coordinates.
3. Give the postprocessor only `sp_centroid[M,3]`, native `embedding[M,128]`, cached raw type IDs and `param_pred[M,22]`. Keep membership and original GT in the evaluation adapter. Validate that all arrays share the same node order, counts are positive, and `bincount(point2sp, minlength=M)` equals `sp_size`. Raw point-type expansion uses the cached raw IDs. Geometry type mapping goes through the existing decoder and the mapped IDs must agree with the cache.
4. Validate resolved settings before computation. Require finite positive sigma and bandwidth, positive integer K, and finite nonnegative beta. Record the original scale, multiplier and full-precision resolved sigma. Bind each result to the method, numeric policy, cache, source and split identities. The launcher exposes validation and selection only. Use separate immutable run directories such as `results/e2/e2_01_centroid_consistency/<parent_id>/seed_42/<stage>-<run_id>/`.

**Pass when** a cached real object resolves without model initialization and corruption or alignment failures stop before scoring.

## B. Implement the centroid affinity and spectral descriptor

1. Decode once per object with `utils.sp_primitive_geometry.decode_candidates`. Define V as the original indices whose reason is `valid`. Save reasons and candidate counts. Use the E2-00 `primitive_squared_residual(points, kind, candidates)` on stored centroid rows and type-homogeneous blocks of decoded candidate columns, passing the verified parameter slice. Write results to the original column positions. For source i and target j, set `q[i,j] = squared_residual(centroid[i], primitive[j])` and `W[i,j] = exp(-q[i,j] / (2*sigma**2))`. The residual already carries squared distance units. Keep explicit validity separate from zero weight. For debug, store the directed M × M W with invalid columns zeroed. The scorer can restrict computation to V × V because it only consumes that induced graph. Never refit a primitive to a centroid or weight edges by member counts.
2. On V × V construct `A = (W + W.T) / 2` and clear the diagonal. Remove rows with degree at or below `1e-12` and recompute degrees on the remaining induced subgraph until stable. R denotes the surviving original indices. All removed rows/columns are zero in a full-size graph export. Use no epsilon edges. With fewer than two active nodes, return the whole-object semantic fallback and reason. Otherwise normalize in float64 as `A_norm[i,j] = A[i,j] / sqrt(D[i]*D[j])` using final degrees. Record kernel underflow, degree spread, valid and active counts and represented original points.
3. Treat exact uniform off-diagonal weights on the active graph as degenerate, including a two-node graph with a single surviving edge. Otherwise run float64 symmetric `numpy.linalg.eigh` and sort eigenvalues descending. Keep up to K eigenvalues strictly above `1e-8`, including the leading mode. If K splits a near-equal block of eligible modes, drop the entire crossing block using a fixed absolute tolerance of `1e-7` on normalized eigenvalues. Define a block by adjacent descending eigenvalues within that tolerance. Log the dropped block and retained rank. Negative eigenvalues are valid for normalized adjacency and stay outside the square root.
4. Multiply retained eigenvectors by the square root of their eigenvalues, center each column on R, and restore the original node order. Pad to `U[M,K]` with zero columns and give inactive rows all zeros. A rank of zero, nonfinite spectral output, or active pairwise RMS at or below `1e-12` triggers whole-object fallback with a recorded reason. Structural errors such as nonfinite input affinity or violated graph invariants fail evaluation. Save solver/device, tolerances, normalization order, cutoff policy and eigenpair residual checks. Keep eigenvector row normalization disabled.

Expose small reusable functions for directed compatibility, symmetric graph construction, and spectral embedding. Only the directed affinity step needs to change when member-point compatibility arrives. Reuse q across sigma values per object and the eigendecomposition across K values at the same sigma. Use bounded candidate blocks and per-object storage. Save dense matrices for fixed debug examples only.

**Pass when** a float64 loop matches the grouped kernel, W direction is verified, invalid nodes contribute no spectral edges, and active graph and eigenspace tests pass.

## C. Fuse, cluster, and score

1. For active rows of any feature matrix X compute `s(X) = sqrt(2 * sum((X - mean(X, axis=0))**2) / (len(R)-1))`. Set `G = U * (s(F[R])/s(U[R]))`, including for the zero-filled inactive rows. With finite constant or near-constant F on R (`s(F[R]) <= 1e-12`), use semantic reference scale 1.0 and record its use. Treat nonfinite F as an input error. Fuse informative geometry by concatenating `[F, beta * G]` in float64. Preserve F unchanged on the direct semantic path and apply no final normalization.
2. At beta = 0, bypass decoding, affinity and spectral work and pass native cached F directly to `utils.sp_clustering.cluster`. Use the same direct path for geometry fallback at the **configuration's** bandwidth. Preserve sklearn 1.4.2, `bin_seeding=False` and `n_jobs=1` from the parent. Keep all M rows, including inactive nodes, in the hybrid path so they can be assigned clusters. For partial support, report effects of zero-filled G on distances across the active/inactive boundary.
3. Expand cluster labels and cached raw type IDs through `point2sp` in original row order. Reuse `utils.sp_metrics.score` and `scripts.evaluate_sp_e0.summarize` as applicable. Preserve rectangular Hungarian matching, equal-object mean mIoU and the parent's known-type denominator. Record full node partition hashes in archived label order for exact same-environment parity. Use label-permutation-invariant partitions for comparisons where cluster IDs can legitimately differ. Join paired comparisons by split and `object_id`, then `gt_id` for instances. Preserve the parent's treatment of empty GT and unknown labels.
4. Implement an object-level result exposing `F`, optional G, candidate-valid mask, active mask in original order, retained rank, fallback reason, timing and full-point results. Use the same API for the semantic references. Verify raw predicted types and per-object type numerators/denominators are identical across variants.

**Pass when** beta = 0 at bandwidth 0.5 reproduces the archived parent mIoU within absolute `1e-8`, ordered partition hashes, raw type scores and instance records. Use the smoke subset first and require full-validation parity for the published locked reference.

## D. Test, pilot, and select on validation

| Gate | Required tests and evidence |
|---|---|
| Residual and directed affinity | Displaced parallel planes with known affinity, mixed plane/sphere columns with intentionally asymmetric W, single-point centroid identity, curved patch with off-surface centroid, and disjoint coplanar patches that illustrate untrimmed-surface ambiguity. Test `d=sigma` → `exp(-0.5)` and `d=2, sigma=1` → `exp(-2)`, with tolerances around `1e-9` on analytic fixtures. Reuse the E2-00 geometry/decoder regression tests. |
| Graph and spectrum | M = 1, 2, 5, 20, 100, unsupported nodes, zero graph, exact uniform graph, sub-tolerance degree pruning that removes additional nodes, disconnected components, negative eigenvalues, and a repeated eigenvalue block crossing K. Verify symmetry, degree formula, normalized eigenvalue bounds and eigenpair residuals. Use tolerances around `1e-6` for normalized sums, residuals and pair distances. Test node permutations using distances/projectors, then compare partitions on a fixture with no clustering ties. |
| Fusion and scoring | Verify RMS against brute-force distances, fixed scale for constant F, inactive zero rows, beta = 0 bypass, fallback at the selected bandwidth, and single-node clustering. Permute node order with remapped `point2sp` and compare full-point partitions. Perturb GT labels, purity and target parameters while keeping production inputs fixed and assert W/A/G/H and cluster output are identical. Exercise negative labels, unmatched and empty GT, and entirely unsupported geometry. |
| Runner and parity | Reject malformed settings, manifest or identity mismatches and invalid splits. Check ordered stage IDs, deduplication, deterministic ties, full-validation promotion and replay on small fixtures. Verify the archived semantic control on real data and run existing E2-00 and applicable E0/E1 regression tests. |

Use the 12 E2-00 validation smoke IDs plus up to eight predeclared examples selected from the audited coverage table using predicted availability and graph size. Include all-unsupported, sparse support, mixed support and high M objects. Use synthetic fixtures for corner cases with no suitable real object. Save IDs before looking at segmentation scores. Generate W, A, normalized adjacency, eigenvalue and full-point prediction examples at a fixed `sigma=s0, K=8, beta=1, bandwidth=0.5`. For smoke, match the cached parent before running the hybrid path. Measure stage costs and persist a proposed CPU allocation before submitting a long Slurm sweep. Cached evaluation needs no GPU. Start with one BLAS thread per worker and use measured time/memory to size resources. When running under Slurm, set its working directory explicitly to the repository root, as established in E2-00.

The command interface below is proposed. Record the successful smoke before submitting the full sweep and bind replay to the saved selection.

```bash
bash -n run_e2_01.sh
bash run_e2_01.sh test
bash run_e2_01.sh smoke --split val
bash run_e2_01.sh sweep --split val --dry-run
bash run_e2_01.sh sweep --split val
bash run_e2_01.sh replay --split val --selection "$selection_json"
```

Apply the archived common staged protocol. Use the frozen 100 IDs in A and B and all 3,999 validation IDs in C. Derive sigma values by multiplying the calibration `s0` by `[0.25, 0.5, 1, 2, 4]`. Deduplicate bandwidths after adding the saved parent value.

| Stage | Trials and promotion |
|---|---|
| A · Sigma screen | Score the five scales with `K=8, beta=1, bandwidth=0.5`. Promote the two best scales. |
| B · Subset sweep | For those two scales score the grid `K=[4,8,10]`, `beta=[0.25,0.5,1,2]`, `bandwidth=[0.3,0.5,0.7,0.85,1.0,1.3]`. This is 144 configurations, including the two qualifying A trials that can reuse their scores. Promote the top three distinct configurations. |
| C · Full validation and replay | Score those three configurations on all 3,999 objects and select by full-validation mean object mIoU. Independently replay the selected config at full precision. Require absolute `1e-8` mIoU agreement and matching ordered partition hashes at the same environment. |

For reproducible ranking, select from the candidates within absolute `1e-8` of the best remaining mIoU, then remove the selected row and repeat for subsequent promotions. Within that tolerance prefer smaller beta, then smaller K, sigma closest to `s0`, bandwidth closest to 0.5, then lexical config ID. Record all scores, ranks, promotions, reuse and boundary optima. Publish the exact selected config and artifact hashes.

Run `REF-PARENT-LOCKED` at 0.5, and `REF-PARENT-RETUNED` over the same subset and bandwidth grid afforded to E2-01. For tied semantic bandwidths prefer closest to 0.5, then stable config ID. Confirm the selected retuned bandwidth on full validation. For the fixed-parent-bandwidth diagnostic, run the selected E2-01 sigma, K and beta with bandwidth 0.5 on full validation. Reuse the corresponding results when two settings coincide. Label these controls separately from the independently tuned E2-01 result.

**Pass when** the smoke and semantic parity gates succeed, the staged search and controls produce complete validation outputs, and selected-setting replay passes. Improvement in mIoU is a research outcome rather than an acceptance criterion.

## E. Report and hand off to E2-02

Write `docs/E2-01_Milestone_Report.md` and append experiment status to `EXPERIMENTS.md` when implementation runs. Include commands, job IDs, actual completion states and unrun stages with reasons. Store the resolved config, split/order and code/dependency hashes, full trial table, selected config, parent parity evidence, and per-object and per-instance CSVs. Give full validation matched mIoU, paired differences in percentage points, win/tie/loss counts, raw point-type parity, and split/merge and cluster-count diagnostics. Include per-type and superpoint-support recall and IoU with denominators. Report fallback reasons, valid/active node and point fractions, rank and saturation summaries, and scores stratified by coverage and spline-heavy cases. GT strata are for reporting after scoring.

Include fixed example heatmaps and original-point exports, plus paired cases with the largest gains, losses and representative ties. Keep node order and plot scales comparable. Record cache/source I/O, residual/affinity, spectral, fusion, MeanShift, expansion/scoring and end-to-end cached evaluation time with consistent boundaries. Report peak RSS, graph sizes, wall time and p95 costs. Identify any timings that include cache reuse instead of model forward. [Reporting specification](../HPNet_E2_Geometric_Consistency_Implementation_Spec.md#13-evaluation-and-scientific-reporting)

Hand off the chosen E2-01 configuration, full trial and replay records, paired results, E2-00 artifact digests, and the shared graph/spectral/fusion/evaluation APIs. When E2-02 selects its configuration, replay E2-01 at that same sigma, K, beta and bandwidth with the same starting validity policy. Report each method's actual active masks after degree pruning and add a common-active-set diagnostic if they differ. Compare both independently selected settings and this shared setting on the same validation objects. Record the shared E2-02 operating-point comparison as pending in E2-01. Keep held-out execution for the later locked E2 milestone.
