# E2-02 · Mean member affinity implementation plan

## Objective and scope

Implement **E2-02** under the run prefix `e2_02_member_mean_affinity`. Measure the compatibility of every original member point of a source superpoint with each valid predicted target primitive, then average the resulting Gaussian affinities. Use the resulting graph to augment the frozen semantic features before MeanShift. Compare against the frozen semantic parent and E2-01, both at independently selected settings and at a shared operating point. This is inference-only postprocessing with validation selection. Member sampling, RMS residual aggregation, alternate kernels, oracle geometry, spline fitting and held-out scoring belong to separate milestones. [E2 specification](../HPNet_E2_Geometric_Consistency_Implementation_Spec.md)

## Starting evidence and frozen inputs

| Input | Implementation contract |
|---|---|
| Parent predictions | E1-07-localoff `full-6995`, seed 42, epoch 70. Reuse its native float32 F, raw type predictions and decoded parameter inputs from the E2-00 `pred_v1` validation sidecars, together with the original point partition. [E2-00 handoff](../results/e2/E2_00_HANDOFF-audit-7046-20604b6a.json) |
| Calibration and split | Resolve `s0 = 0.0834045174642892` ABC coordinate units from the checksummed training-only calibration artifact. Preserve the ordered 100-object validation selection subset and the full 3,999-object validation manifest. [Selection protocol](../configs/e2/selection_protocol.yaml) |
| Availability | Preserve the E2-00 analytic decoder and eligibility. Planes, spheres and cylinders are supported. Splines and unverified cones remain outside the geometry graph. The audited candidate-valid coverage was 243,683 of 424,476 nodes, representing 68.28% of original points. |
| Semantic controls | Locked and retuned semantic references both selected bandwidth 0.5 and scored 64.4181% instance mIoU on full validation. Known-type point accuracy was 82.2250%. |
| Centroid control | E2-01 selected sigma 0.3336180698571568, K 8, beta 0.25 and bandwidth 0.7. It scored 64.0224% instance mIoU and reproduced all 3,999 partitions and 67,738 instance rows on independent replay. Preserve its selected results for the independently tuned comparison. [E2-01 milestone](E2-01_Milestone_Report.md) · [E2-01 handoff](../results/e2/e2_01_centroid_consistency/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7056-30e457c9/E2_01_HANDOFF.json) |

Record the checkout branch, SHA and status before coding. Add E2-02 modules, tests and a dedicated launcher. Treat previous launchers, sources, configs, caches and results as read-only. Add a tracker entry after execution. Keep new tests under `tests/e2_02/` so earlier launchers retain their discovery behavior. [E2-01 plan](E2-01_Implementation_Plan.md)

## A. Wire the frozen reader and experiment interfaces

| Proposed new path | Responsibility |
|---|---|
| `configs/e2/e2_02_member_mean_affinity.yaml` | Permanent ID and prefix, E2-00 and E2-01 receipt paths, frozen graph and fusion policy, and point/candidate chunk sizes. |
| `utils/sp_member_affinity.py` | Exact chunked member-to-primitive residuals and mean Gaussian affinity. Expose a small pure NumPy interface for tests. |
| `scripts/evaluate_sp_e2_members.py` | Member-aware postprocessor, existing point-level scoring, and a paired centroid/member entry point with optional common-active-set diagnostics. |
| `scripts/sweep_sp_e2_members.py` | Validation orchestration, sweep and controls, replay, paired artifacts and handoff. |
| `run_e2_02.sh`, `tests/e2_02/` | Validation-only launcher and targeted regression tests. |

1. Reuse `scripts.sp_e2_validation.Validation` and its checked `read(records, index)`. It already returns `(production, sample, points)`, where `points[N,3]` are the original aligned member rows from the validated E2-00 reader. Construct member-aware inputs by adding those points, `sample["point2sp"]` and `sample["sp_size"]` to the production fields. Keep GT instance/type/parameter data and purity in the scoring/reporting adapter. The member kernel accepts only geometry, membership and predictions.
2. Check both receipt digests and the artifacts they bind. Use the frozen parent, cache identity, ordered IDs and decoder checks provided by the validation reader. For the centroid comparison verify E2-01's selection, selected object/instance files, replay and archived run configuration. Confirm that both experiments resolve the same E2-00 artifact digests and selection protocol. Include method identity in E2-02 trial/run provenance so identical parameter tuples for different affinity methods cannot be mistaken for the same result.
3. Validate finite original XYZ, shape agreement, integer `point2sp` entries in `[0,M)`, positive counts and `bincount(point2sp, minlength=M) == sp_size`. Confirm that all M rows of F and cached primitive heads use the same node order as the member map. Fail on missing/reordered source or prediction records before scoring them. Preserve original point order for expansion and retain source point IDs for exports.
4. Reuse the E2-01 `Trial`, ranking, scoring and reporting helpers where their interfaces fit. The existing `ObjectPostprocessor` and `evaluate_object` wire centroid affinity directly, so adding XYZ to their inputs alone leaves centroid behavior. Add a member-aware adapter that supplies a directed V × V matrix to the shared graph/spectral/fusion utilities. If using a subclass of `ObjectPostprocessor`, override its geometry construction and export member debug matrices explicitly rather than using the centroid-specific q export path. Keep existing E2-01 entry points intact and test the centroid path used in comparisons against its archived partitions.

**Pass when** a cached real object resolves with no model initialization and member groups match the original membership and the audited candidate identities.

## B. Implement exact all-member directed affinity

Let M be the number of superpoints, N the number of original points, and V the ordered original indices of the valid predicted candidates. For source node i, let S_i contain all original rows with `point2sp == i` and let `n_i = sp_size[i]`. For target node j, let theta_j be its decoded predicted primitive. Compute

\[
W_{ij}=\frac{1}{n_i}\sum_{p\in S_i}\exp\left(-\frac{q(p,\theta_j)}{2\sigma^2}\right),
\qquad q(p,\theta_j)=d(p,\theta_j)^2.
\]

Rows are source regions and columns are target primitives. This is generally asymmetric. Use the audited `decode_candidates`, `primitive_squared_residual` and `gaussian` from `utils/sp_primitive_geometry.py`. Decode once, keep the candidate-valid reasons, and preserve float64 residual, kernel and accumulation arithmetic. Sigma is in ABC coordinate units. The exponent is evaluated per point before summing. The sum is divided once by the full source group size. The affinity kernel receives neither GT labels nor room to subsample, remove outliers, refit surfaces or apply weights by target member count.

1. For scoring compute only the induced V × V portion. Map global group IDs to compact source positions in V, and use every member of each retained source. Points from unsupported sources can be skipped during primary affinity computation because those rows have no edges in the induced graph. All M nodes and all N original points still enter clustering and evaluation.
2. Walk retained original rows and type-homogeneous target columns in bounded chunks. Start at `point_chunk=2048` and `candidate_chunk=32` and benchmark before fixing resources. For each column block compute contiguous `[P,J_block]` squared distances, where P is the current point block size. Apply each needed sigma to the current residual block before releasing it. Sum rows into source groups with deterministic `np.add.at` or an equivalent verified segmented reduction. Accumulate in float64 using stable row traversal. Keep one V × V output per requested sigma for the current object. Preserve candidate column order explicitly even when iterating types.
3. Populate the full M × M W for fixed debug examples by using all source groups and setting invalid target columns to zero. This export may retain valid-target affinities for unsupported source nodes. A and A_norm must show those rows and columns as zero. Ensure the V × V block of an export uses the scored weights. Build the centroid and member heatmaps in identical original node order and at the same color scale.
4. Validate finite nonnegative q and finite affinities in [0,1] up to numerical roundoff. Record exact zeros and ones and report what the denominator covers (directed node affinities, with separate point/kernel counters if collected). Accept Gaussian underflow as zero. Use no numerical epsilon edges. Compare blocked and direct loop results within a declared tolerance, and save the resolved chunk parameters in run provenance.

A reference structure for the production path is:

~~~python
V = flatnonzero(candidate_reason == "valid")
row_to_local = full(M, -1, dtype=int)
row_to_local[V] = arange(len(V))
use = flatnonzero(row_to_local[point2sp] >= 0)
W = {sigma: zeros((len(V), len(V)), dtype=float64) for sigma in sigmas}
for cols in type_grouped_compact_columns(V, candidate_chunk):
    sums = {sigma: zeros((len(V), len(cols)), dtype=float64) for sigma in sigmas}
    for rows in chunks(use, point_chunk):
        groups = row_to_local[point2sp[rows]]
        q = primitive_squared_residual(points[rows], kind, decoded[V[cols], parameter_slice])
        for sigma in sigmas:
            np.add.at(sums[sigma], groups, gaussian(q, sigma))
    for sigma in sigmas:
        W[sigma][:, cols] = sums[sigma] / sp_size[V, None]
~~~

Handle empty V with empty matrices. Reuse matrices by sigma across K, beta and bandwidth within the same object. Memory is bounded by grouped block work arrays and the object-level graph outputs. Avoid any full N × N, N × M, or N × M × 3 working array. Benchmark maximum node count and peak worker RSS with the actual candidate and point sizes. Derived disk caches are optional. If used, store only aggregate affinity with method, sigma, decoder, membership and source identities. [Affinity specification](../HPNet_E2_Geometric_Consistency_Implementation_Spec.md#7-directed-superpoint-compatibility-e2-010203)

**Pass when** the blocked implementation matches a per-member/per-candidate reference loop and preserves exact membership accounting for every scored row.

## C. Reuse the centroid experiment's downstream policy

1. Call `utils.sp_geometric_consistency.induced_graph` with directed W and V. Average W and W.T, zero the diagonal, prune degrees at or below 1e-12 until stable, and apply symmetric degree normalization. Keep original IDs in the active set R. Record candidate-valid and active masks separately.
2. Reuse `utils.sp_spectral.decompose` and `spectral_features`. Use the E2-01 float64 symmetric eigensolver, leading positive modes above 1e-8, the 1e-7 absolute tied-cutoff policy, and the 1e-6 eigenpair check. Weight by sqrt(eigenvalue), center over R and pad to K. Inactive rows are zeros. Keep E2-01's exact uniform-affinity check and fallback reasons. Reuse one decomposition per object and sigma.
3. Reuse `utils.sp_hybrid_features.fuse`. Scale U by the ratio of active-row RMS pair distances in F and U, with the frozen 1e-12 limit and constant-F scale of 1.0. Feed `[F, beta * G]` to the existing MeanShift with no final normalization. At beta = 0 skip decoder, graph and fusion entirely. For whole-object fallback, pass native cached F directly at that trial's bandwidth. Keep all M rows for both paths and preserve parent sklearn 1.4.2 and cluster settings.
4. Expand clusters and the cached raw type IDs through the original `point2sp`. Score with the same `utils.sp_metrics.score` and parent aggregation. Check exact ordered semantic partition hashes, raw type numerators/denominators and instance rows against the archived parent at bandwidth 0.5. Require full-validation parity for the published locked reference. Keep label-independent partition agreement as a separate diagnostic for the hybrid comparisons.

**Pass when** the semantic controls match the parent and a single-member fixture with stored centroid equal to the member produces the same graph, spectral distances and partition as the centroid path.

## D. Test, smoke and select on validation

| Gate | Required tests and evidence |
|---|---|
| Aggregation correctness | Compare blocked and naive loops at several sigmas with unbalanced source sizes, interleaved original membership rows and candidate types. At sigma 1 with q = [0,4], the row-weight expectation is (1 + exp(-2))/2, approximately 0.5677. The RMS-residual method would yield exp(-1), approximately 0.3679. Check identical-point groups, one-point centroid parity and a curved patch whose points lie on a predicted sphere or cylinder while its centroid falls inside. |
| Indexing and support | Include unsupported source nodes and target columns, permuted candidate order, duplicate coordinates, invalid radii, empty V, one valid node and isolated nodes. Compare compact scoring blocks with the V × V slice of full diagnostic W. Permute original rows with membership and remap node IDs, then compare W up to permutation and roundoff. Detect broken counts or maps. |
| Shared downstream behavior | Reuse E2-00 decoder regression and E2-01 graph, spectral, fusion and scorer tests. Include disconnected blocks, ties at K, uniform affinities, whole-object fallback at the trial bandwidth and beta = 0 with a kernel that raises if called. Test spectral distances and partitions under permutation. Perturb GT while holding production inputs fixed and require identical candidates, W, A, G and cluster labels. |
| Execution and parity | Reject stale manifests, decoder, calibration and receipt hashes. Use a reduced runner fixture for batch sigma reuse, stage promotion, semantic controls, shared-setting comparison and replay. Verify full original-point coverage and unchanged type accuracy. Compare different chunk sizes within declared tolerance and independently replay with the frozen chunks. |

Reuse the 16 fixed real-object smoke IDs in the E2-01 smoke artifact. Add only predeclared high-M or curved examples needed to exercise resource limits or the centroid/member distinction. Save those IDs before scoring. Run both methods at `sigma=s0, K=8, beta=1, bandwidth=0.5` and generate W/A/eigenvalue comparisons and original-point exports. Confirm semantic parity on the same fixtures, measure row/block workload, wall time and peak RSS, and size CPU resources from both ordinary and high-M objects. Cached evaluation requires no GPU. Start with one BLAS thread per worker, pin the Slurm working directory to the repository root, and obtain the spec's approval before long cluster submissions.

The interface below is proposed. Use unique stage directories under `results/e2/e2_02_member_mean_affinity/<parent_id>/seed_42/`. Persist all commands, resolved inputs and outputs there.

~~~bash
bash -n run_e2_02.sh
bash run_e2_02.sh test
bash run_e2_02.sh smoke --split val
bash run_e2_02.sh sweep --split val --dry-run
bash run_e2_02.sh sweep --split val
bash run_e2_02.sh replay --split val --selection "$selection_json"
bash run_e2_02.sh compare --split val --selection "$selection_json" --replay "$replay_handoff"
~~~

Derive trial settings from the archived common protocol. Use the same selection budget as E2-01 even though its selected sigma and beta landed at grid edges.

| Stage | Trials and promotion |
|---|---|
| A · Sigma screen | On the frozen 100 validation selection objects, score `[0.25, 0.5, 1, 2, 4] * s0` with K 8, beta 1 and bandwidth 0.5. Promote the best two scales. |
| B · Subset sweep | On the same IDs score those two scales with K `[4,8,10]`, beta `[0.25,0.5,1,2]`, and bandwidth `[0.3,0.5,0.7,0.85,1.0,1.3]` plus the saved parent value after deduplication. Use 144 configurations including the two qualifying A trials. Promote the top three distinct configurations. |
| C · Full validation and replay | Score the three finalists on all 3,999 objects and select by full-validation mean object instance mIoU. Independently replay the exact selected config and require ordered partition hashes, matching instance rows and absolute mIoU agreement within 1e-8. |

Reuse the E2-01 ranking rule. For each promotion consider candidates within 1e-8 of the best remaining mIoU, then prefer smaller beta, smaller K, sigma closest to s0, bandwidth closest to 0.5, then lexical config ID. Record all scores, ties, promotions, reuse and boundary optima. Run the locked beta = 0 path for parity. Reuse the verified retuned semantic reference only after checking identical bandwidth grid, IDs, selection rule and cache/protocol binding. Both controls currently resolve to bandwidth 0.5, so report both identities. Run E2-02's chosen sigma/K/beta at bandwidth 0.5 as a fixed-parent-bandwidth diagnostic.

## E. Run the controlled centroid comparison

1. Pair the independently selected E2-02 and E2-01 full-validation outputs. Join original object IDs and GT instance IDs on the same split. Check identical evaluated coverage, node mappings and type numerators/denominators. Report paired deltas in percentage points.
2. Use the **E2-02-selected sigma, K, beta and bandwidth** for the shared operating point. Evaluate E2-01 through its existing explicit settings path or the verified centroid adapter and compare with the replayed E2-02 result at those exact values. If the centroid parameters match the archived E2-01 selection, reuse the verified outputs after checking hashes. Require identical pre-pruning candidate-valid masks. Run both methods with the same graph pruning policy and export their actual post-pruning masks.
3. If active sets differ, report the number of differing objects, nodes and represented original points. For a separate common-active-set diagnostic start from the intersection of the actual active masks on each object. Restrict both original directed matrices to that intersection and rerun graph construction for each. If either method prunes further, intersect the newly active masks and repeat until they agree. Then recompute normalization, spectral features, fusion and clustering at the shared settings with each method's own weights. Apply normal semantic fallback for degenerate cases and retain every object in the paired score. On objects where masks already agree, reuse the shared-settings predictions. Label this diagnostic separately from the primary comparison.

## F. Report and hand off

Write `docs/E2-02_Milestone_Report.md` and append to `EXPERIMENTS.md` after execution. Include the tools and library versions, input/cache/method digests, frozen masks and split order, actual job status and times, complete trial tables, locked selection settings and independent replay evidence. Save per-object and per-instance outputs for the semantic controls, tuned and fixed-bandwidth E2-02, and paired comparisons. Provide win/tie/loss counts, matched instance mIoU, known-type point-score parity, per-type and superpoint-support results, and cluster/split/merge diagnostics. Report candidate-valid versus active coverage, fallback reasons, graph size, saturation, retained rank and coverage strata. Include fixed examples with centroid/member heatmaps and original-point predictions. Record member read, residual/kernel/aggregation, spectral, fusion, clustering and scoring time separately from end-to-end wall time, and report peak RSS and p95 costs.

**E2-02 is complete when** the exact all-member kernel and regression tests pass, the locked semantic parent matches, the frozen validation sweep and independent replay succeed, and both independently selected and shared-settings centroid comparisons are recorded. Report the common-active-set diagnostic when applicable. Improvement is a research outcome. Publish a handoff with selected settings, exact evaluator artifacts, input digests, masks and the member-affinity API for subsequent milestones. Keep the held-out split locked.
