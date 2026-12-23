# E3-00 · Frozen reference replay and boundary graph audit

## Objective and scope

Establish the frozen reference and the common original-point boundary graph used by E3-01 (topology-only smoothness) and E3-02 (boundary-normal smoothness). Implement and verify the shared edge and full heat spectral descriptor kernels, the reference clustering interface, the cache and a small real-object CPU audit. E3-00 is an engineering milestone; its segmentation output is the unchanged reference prediction at the saved bandwidth. Follow §§3–8, 9.1–9.2, 10.2, 11–12 and work packages A/B of the [E3 specification](../HPNet_E3_Boundary_Aware_Smoothness_Implementation_Spec.md). Use the [E2-00 plan](E2-00_Implementation_Plan.md), [E2-00 milestone report](E2-00_Milestone_Report.md) and [E2-08 plan](E2-08_Implementation_Plan.md) as precedents for reference verification, immutable receipts and execution.

The E3 work starts on `exp-03`, based on `abdec044df550eebe1a53dd13a6bec7227b43d60`. The supplied E3 specification is present in the working tree. Inspect current status and provenance again at implementation time. The plan covers the reference lock, synthetic tests, graph and descriptor cache, and the 17-object validation smoke. It prepares the two later methods without running their selection grid, full-validation comparison or held-out evaluation. All experiment execution is currently NOT RUN.

Preserve the E0–E2 code and artifacts, checkpoint, source HDF5, graph-cut membership, original point order, feature scaler and prediction cache. Use additive files. There is no model training, fine-tuning, graph-cut regeneration, primitive fitting or new evaluation metric. Do not select settings from held-out data or smoke scores. Obtain approval for long Slurm jobs, new frozen inference if required, held-out access for evaluation, or pushing changes as specified in E3 §0.

## A. Resolve and freeze the reference

### A1. Actual completed validation evidence

The completed E2 registry and milestone reports show the following comparable full-validation instance mIoU results on 3,999 objects. Reverify the underlying selections, replay receipts, matching full-val IDs, metric and parent bindings before publishing the E3 lock. All values below are historical E2 evidence, not E3 measurements.

| Path | Validation mIoU (%) | Deployability / decision |
|---|---:|---|
| E2-00 semantic reference (E1-07-localoff) | **64.418139** | Selected reference |
| E2-01 centroid | 64.022378 | Below reference |
| E2-02 member mean | 64.053829 | Below reference |
| E2-03 member RMS | 64.048721 | Below reference |
| E2-04 geometry only | 35.673100 | Below reference |
| E2-05 oracle analytic (full availability) | 64.6205 | GT-dependent diagnostic, ineligible |
| E2-06 sampled S8 / S16 / S32 | 64.036997 / 64.054738 / 64.049256 | Below reference |
| E2-07 plane moments | 64.048721 | Equivalent to E2-03 |
| E2-08 fourth-power kernel | 63.628463 | Below reference |

Per the [experiment registry](../EXPERIMENTS.md) and E3 §3.1, the provisional locked reference is therefore the E2-00 semantic path, `H_ref = F` (beta=0), with `b0 = 0.5`. E2-02's hybrid descriptor and its bandwidth 0.7 are not the E3 reference. No deployable geometry improvement was established. The decision uses validation evidence exclusively. Record the selection/replay and handoff paths and their hashes for every row, including why the oracle is ineligible. Search the completed run directories for `E2_01_HANDOFF.json` through `E2_08_HANDOFF.json` and follow each receipt's actual referenced results; these receipts have different schemas. Do not assume a generic `E2_HANDOFF.json` or that every stage uses a single selection JSON. Stop and resolve missing, conflicting or stale evidence before locking the reference.

### A2. Existing bindings

Repository-relative paths below refer to existing local run artifacts, including ignored results and data caches. They must be present on the execution host. Resolve the parent directory as `P=results/e1/e1_07_allgeom_multiscale_late_localoff/seed_42/full-6995` and the E2 audit directory as `A=results/e2/e2_00_prediction_geometry_audit/e1_07_allgeom_multiscale_late_localoff/seed_42/audit-7046-20604b6a`.

| Item | Binding |
|---|---|
| E2 reference lock | `results/e2/reference_lock.json`, SHA-256 `6a552662902a5dd748b35893053be47f0454b2581f7aef81911e8811b4ad832b` |
| E2-00 PASS receipt | `results/e2/E2_00_HANDOFF-audit-7046-20604b6a.json`, SHA-256 `42f584ec314c2d022f89505ba4e78be3b289e565a8ddb75cabe8f7d0ceee686c` |
| Model | `P/best_checkpoint.pt`, seed 42, epoch 70, SHA-256 `4f4681e22ee5ffdfdc145685e216174adc3ebcc13da5836fd8245c4d48f37d99` |
| Architecture and features | `P/protocol.yaml`, `models.sp_geom_multiscale_fusion.MultiscaleGeometryDGCNN`, `late_residual_13_32_256_v1`, 13-slot mask `[1,1,1,1,1,1,1,1,1,0,0,0,0]`, original ABC frame |
| Composite scaler | `results/e1/e1_07_feature_audit/full-6970/composite_scaler.json`, SHA-256 `791dfa3cf4ece22564d6e66e870548e7d4ab686aad1c7b412132cb936b4dd7c6` (verify the protocol's composite digest using its existing loader) |
| Prepared / original roots | `/data/users/wm-sharath/fib/ABC_superpoint_level_reg_0.025` and `/data/users/wm-sharath/fib/ABC_final`, as resolved by the frozen dataset adapter |
| Validation prediction inventory | `A/prediction_manifest.csv`, SHA-256 `9d4e2fa9a387cd09c78fb42b92e9afe0d1f31f7928f9bc8a0e1a41e9c974a8f6` |
| Prediction namespace | `data_cache/e2/pred_v1/2219764f60d89226b4d79a93df7a4284a21132b5436006812fbf24822c386e7b/val` (use inventory paths, not a filename guess) |
| Validation manifest (3,999) | `P/manifests/val.txt`, SHA-256 `ac608112bae1a7e8816f46b8c4c65c04d090e1f8e4043a6fba6e48194760f7e6` |
| Selection manifest (100) | `P/manifests/validation_subset.txt`, SHA-256 `706ca2d1983c6ded18c1b83cf3823af6e71ef9e7bb9355f8cc3988836cbcfefb` |
| Held-out manifest (4,111, identity only) | `P/manifests/test.txt`, SHA-256 `ebd41ae8529def01e725d0dd5cadc4b5ac14af4f7ce7d0244a0353a40efc4999` |
| Archived reference | `P/selection.json`, `P/full_validation/evaluation.json`, `P/full_validation/objects_0.5.csv`, `P/full_validation/instances_0.5.csv`; `predictions_0.5/<id>.npz` where exported |
| Full-val reference metrics | mIoU `0.644181391521215`, known-type point accuracy `0.8222500125031258`, 424,476 nodes, 39,990,000 points, 67,738 GT instance rows |
| Parent clustering | `utils.sp_clustering.cluster`, scikit-learn 1.4.2, raw Euclidean features, MeanShift `bin_seeding=False`, `n_jobs=1`, constant-feature shortcut |
| Parent evaluator | `utils.sp_metrics.score` and `expand`, original-point Hungarian instance matching, mean across objects, raw type predictions |

Add `scripts/e3_00_reference.py` for read-only preflight and lock construction. Reuse `scripts.sp_e2_validation.Validation` to check the E2-00 receipt and historical training sources, scaler, protocol, schema, cache producer, manifest and saved environment. Verify the actual model/checkpoint digest and the archived score CSVs, including instance rows, which must be bound explicitly in E3. Do not call `scripts.e2_00_reference.freeze` to recreate or change the prior lock. Save a draft reference in a new run directory; publish `results/e3/reference_lock.json` atomically after the smoke replay passes. When reopening the canonical lock, require an identical reference binding and verify the original replay receipt; do not overwrite a different lock. Keep run-specific Git status, time and host details in provenance so repeated runs can consume the same immutable reference. Record the branch/SHA and dirty state at lock creation as well.

The lock must include the rationale table and validation receipts, all resolved bindings above and their digests, frozen architecture/mask/scaler and source/config hashes, split manifests and row schema, prediction producer and cache inventory/hash, raw type map and E2 decoder policy, exact API for F/H_ref, `reference_mode: semantic`, `beta: 0`, `G: null`, `b0: 0.5`, existing MeanShift/evaluator options and replay tolerances. Record E2 analytic availability as diagnostic metadata only. Include environment versions, seed and the selection protocol hash. Hash the held-out manifest for identity without instantiating or reading held-out records. Verify the locked reference again on each subsequent stage.

## B. Files and integration contract

Use the following concrete implementation targets on `exp-03`. New interfaces listed here are to be implemented by the coding agent.

| New file | Responsibility |
|---|---|
| `configs/e3/e3_00_boundary_graph_audit.yaml` | Reference/handoff paths and expected hashes, frozen smoke IDs, graph, normal and spectral constants, cache schema version, CPU/replay policy |
| `configs/e3/selection_protocol.yaml` | Common validation subset, b0-derived grid, tie policy and locked test discipline for subsequent variants |
| `scripts/e3_00_reference.py` | Validation-only preflight, reference lock, historical evidence and replay binding |
| `scripts/sp_e3_data.py` | Verified original member and frozen prediction adapter, explicit geometry and evaluation separation |
| `utils/sp_boundary_graph.py` | Input validation, exact point kNN, local gating, cross-membership contacts, common topology and boundary aggregates |
| `utils/sp_boundary_graph_cache.py` | Atomic immutable sparse graph HDF5 sidecars, identity/payload checks, ordered inventory and restart |
| `utils/sp_boundary_smoothness.py` | Shared active topology, full heat descriptor and semantic scaling for both modes |
| `scripts/evaluate_sp_e3.py` | Per-object frozen reference and shared fusion/clustering interface; score/export using existing metrics |
| `scripts/audit_sp_e3.py` | Smoke and cache audit orchestration, graph coverage, GT-only diagnostics, timings, receipts |
| `run_e3.sh` | Local CPU test/preflight/smoke/replay CLI and dry-run support; shared entry for later stages |
| `tests/e3_00/` | CPU unittest modules for graph, spectral, cache and integration parity |
| `docs/E3-00_Milestone_Report.md`, `EXPERIMENTS.md` | Actual run status, reproducibility, diagnostics and E3-01/02 handoff after execution |

Keep the existing E2 sources and tests unchanged. In particular, `scripts.sp_e2_validation.Validation.read()` returns production, sample and XYZ but does not expose original normals. Implement the E3-specific adapter using `Validation` for its verified inventory and protocol, `Validation.records(ids)` for `experiments.e1_07.data.Records`, then `scripts.sp_e2_data.object_record(records, index, bundle.producer)` once per object. This already returns `(inputs, members, identity, sample)`; do not independently reconstruct membership, repeat the source read, or compute new network features. Reproduce the checks made in `Validation.read()` for identity, file/payload digests, M/N and counts, either in the new adapter or via existing callable helpers. Use `utils.sp_e2_prediction_cache.read(Path(row['path']), identity, row['file_sha256'])` and `arrays_sha(arrays)` against the inventory payload digest. The pred_v1 arrays are native float32 `embedding[M,128]`, `type_logits[M,10]`, `param_pred[M,22]`, and derived int64 `pred_type_raw` and `pred_type_geom`. Preserve their exact dtype and node order. The existing pred_v1 reader allows train/val only. E3-00 must only accept val; future test support will need the existing E2 held-out adapter and a separate authorized lock.

Map the actual member arrays from `ABC_data_preparation.validate_superpoint_dataset.read_validated_file()` as follows.

| E3 field | Actual key / contract |
|---|---|
| XYZ `[N,3]` | `members['points']`: source GEON original ABC coordinates, checked against original HDF5 `points` |
| Original aligned normals `[N,3]` | `members['unit_normals']`: source GEON per-point normals verified against original ABC `normals` normalized per row; re-normalize valid rows in float64 for affinity |
| Membership `[N]` | `members['point2sp']`, exact model row alignment; check `sample['point2sp']` equality |
| Node sizes `[M]` | `members['counts']` equals `sample['sp_size']` and `bincount(point2sp, minlength=M)` |
| Source graph-cut IDs | `members['source_superpoint_id']`, used in mapping digest |
| F, H_ref | `arrays['embedding']` for both, exact same float32 array; no L2 normalization or feature modification |
| Type predictions | `arrays['pred_type_raw']`, expanded through exact membership |
| Evaluation sample | Existing `sample`, including `orig_instance_gt`, `orig_type_gt`, consumed only by scoring and diagnostic code |

Assert N,M >= 1, all counts positive, integer indices in [0,M), finite XYZ and embeddings, correct shapes, matching original row/order, node order and input hashes. The existing mapping digest hashes membership and source IDs, and geometry digest hashes points, member unit normals, SP normal/centroid and counts. Keep both. The existing source validator is deliberately strict about corrupted source normals and original ABC alignment; do not weaken it to accommodate invalid normals. The boundary kernel must still implement the specified invalid-normal policy on synthetic/validly supplied inputs. Treat a live source that fails the frozen validator as a data-contract error to resolve before proceeding. No changes to the prepared dataset.

Separate the verified inputs from the GT-containing sample. Graph APIs accept XYZ, per-point normals, membership and counts plus fixed config only; spectral APIs accept the graph and F. A loader can perform inherited GT consistency checks for source verification, but no GT-derived field, predicted type/parameter, purity or analytic-valid/active mask may enter either graph or spectral calculation. Allow the raw prediction arrays for scoring and type parity; analytic coverage is joined from the verified E2-00 `coverage.csv` after predictions.

## C. Implement the common boundary graph

### C1. Fixed graph construction

Expose `build_contacts(points, point2sp, counts, config)` returning canonical `point_pairs[C,2]` int64, corresponding distances in float64 and source/gate diagnostics. Treat k and the proximity gate as fixed config constants, mutually identical for later variants.

1. Validate membership before constructing the graph. Use `scipy.spatial.cKDTree` in float64 on all original points. Query exact Euclidean neighbours (`eps=0`, one query worker). For N=1 return an empty `(0,2)` array with a structural reason. Otherwise `k=min(8,N-1)`. Remove the query row by its integer row ID; retain other rows at identical coordinates. Every row must have k distinct nonself neighbours.
2. Resolve distance ties by ascending original row ID. One implementation queries up to `min(N,k+2)` rows to detect a tie spanning the kth nonself distance. For a boundary tie or insufficient nonself candidates, obtain all rows within the kth distance inclusive (use a radius rounded outward), recompute distances in float64, remove self, deduplicate, lexicographically sort by `(distance,row_id)` and take k. For non-boundary ties sort the returned candidates by the same rule. Verify the tie convention against an explicit small all-pairs oracle. Process radius expansions one row at a time; even all-coincident clouds must not materialize N×N buffers. Document the SciPy version and the tie-resolution timing. An object with all identical XYZ can return `no_positive_local_scale` early.
3. Before any membership filtering, compute `r[p] = median(d[p,j] for d[p,j] > 0 and finite)` using the k selected neighbours. Replace missing r with the median of positive r values in that same object. If none exist, return an empty graph with reason `no_positive_local_scale`. Track the number of substituted scales and min/quantiles of positive spacing.
4. Form the undirected union of directed kNN edges. Canonicalize each `(p,q)` to `(min,max)`, remove duplicate pairs and self edges, lexicographically sort. Recompute the distinct pair distances once from XYZ. Retain `distance <= 2 * min(r[p],r[q])`, then `point2sp[p] != point2sp[q]`. Zero-distance cross-membership pairs are retained when local positive scale exists. Do not force a neighbour from another SP and do not bridge isolated components.
5. Return the retained point pairs in stable original-row order (each p<q) and their distances. A single contact is sufficient for adjacency. Bound the raw directed buffer by N*k and union by N*k. A radius expansion for an unusually large tie may take additional time and transient O(N) space per row; report measured costs. There is no dense N×N distance or normal-affinity matrix.

### C2. Boundary aggregation and angular policy

Expose `aggregate_boundary_graph(contacts, normals, point2sp, counts, config)` returning a single sparse graph. Canonicalize superpoint endpoints `i=min(point2sp[p], point2sp[q])`, `j=max(...)`. Sort SP pairs lexicographically with `i<j` and group the distinct point contacts. Using float64, normalize rows for which all normal components are finite and norm > `1e-12`. A valid contact needs both valid normals. For each valid contact calculate

$$
\theta_{pq}=\arccos(\operatorname{clip}(|\hat n_p^\top\hat n_q|,0,1)),\qquad
w_{pq}=\exp\left(-\frac{\theta_{pq}^2}{2(\pi/9)^2}\right).
$$

All angles are radians. The fixed scale is 20 degrees, using unoriented normals. For each canonical SP pair, save the total contact count, valid contact count, mean valid angle and mean of the individual valid affinities. A pair with no valid normal contacts keeps its topology edge and uses `mean_smoothness=1`, `mean_angle_rad=NaN`. Ignore invalid contacts only in the mean; do not remove their topology edges. Parallel/antiparallel normals yield 1, 20 degrees yields exp(-0.5), 90 degrees yields exp(-10.125). Mixed angles must be averaged in affinity space. Never use SP mean normals, count weighting, centroid distance, minimum edge support, learned weights or E2 primitive eligibility.

The common topology has one unit edge for each unique `(i,j)`. Boundary weighting uses `mean_smoothness` at exactly those edges. Both are symmetric with diagonal zero and no edges between other nodes. Derive connected components, degrees and active mask from topology with all M nodes represented, including isolated nodes. Empty graphs use correctly typed zero-length arrays and record the reason. Export component sizes, active SP/represented point counts, one-contact edges, invalid-normal contact counts, all-invalid edges and edge/angle distribution. The graph API should support a debug export of original point pairs, distances, valid-pair flags and angles without retaining these arrays for the full dataset.

## D. Boundary sidecars and shared spectral descriptors

### D1. Immutable cache

Follow `utils/sp_e2_prediction_cache.py` and `utils/sp_feature_cache.py` for canonical JSON encoding (`encoded`), typed-array hashing (`arrays_sha`), file hashing (`file_sha`) and atomic publication. Use a separate root such as `data_cache/e3/boundary_v1/<source_partition_digest>/<graph_config_hash>/<split>/<object_id>.h5`. Define `source_partition_digest` from the exact frozen source/mapping inventory and partition revision, not object ID alone. `graph_config_hash` binds the entire fixed graph/normal policy, source implementation digest, SciPy version and dtype. A per-object identity must bind the reference data, split, object ID, N/M, source paths/revision, XYZ hash, original-normal hash, E2 mapping/geometry hashes, config digest and schema version. Hash the actual aligned native arrays prior to dtype conversion so normal changes cannot be missed.

| HDF5 dataset | Shape / dtype / validation |
|---|---|
| `edge_index` | `[2,E]` int64; sorted unique canonical SP pairs, in range, i<j |
| `contact_count` | `[E]` int64, each >=1 |
| `valid_contact_count` | `[E]` int64, between 0 and contact_count |
| `mean_angle_rad` | `[E]` float64, finite in [0,pi/2] iff valid_count>0; NaN iff zero |
| `mean_smoothness` | `[E]` float64, finite in [0,1]; exactly 1 for zero valid_count |
| HDF5 identity/audit attributes | Canonical serialized metadata, graph/payload SHA, N/M, counts, stage timings and empty-graph reason |

Store nonfinite diagnostic scalars as explicit nulls in JSON (only the specified HDF5 angle fields can hold NaNs). Include the graph audit in the protected payload or separately hash its canonical serialization. On read validate complete schema, sorted arrays, shapes/dtypes, bounds, counts, source/config identities, payload and file checksum. Write to a same-filesystem temporary `.partial`, close, read back and validate, then atomically publish without clobbering; handle concurrent identical writers by checking payload equality. A corrupt or conflicted cache must fail explicitly. Rebuild under a new cache namespace/run after diagnosing it. Never treat an existing filename as sufficient proof of a hit.

Write `graph_manifest.csv` in manifest order with split, ID, paths, N/M/E, source/mapping/normal/config/graph/payload/file hashes, cache bytes and status. Retain progress on interruption; resume only if the immutable reference, input and resolved config match, verifying each completed row/sidecar. Reassemble results in original requested order regardless of worker completion. A missing or failed object must appear in `failed_records.csv`; the complete receipt requires every requested ID exactly once. Store point-pair details only in fixture debug exports. For subsequent labeled diagnostics outside smoke, use transient contact pairs on cold build or reproduce them with the same graph identity and verify their aggregate against the cache before scoring.

### D2. Shared full heat spectral descriptor

Implement `smoothness_descriptor(graph, F, mode, config)` in float64 using `numpy.linalg.eigh`. Keep its graph and heat transform independent from the E2 geometric-consistency implementation. Both modes use `R=flatnonzero(topology_degree>0)`, `J=len(R)` and common `dmax=max(topology_degree)`. Dense arrays are allowed only at M/J node scale. If J<2 or no contacts, return an explicit structural fallback (no fusion). Otherwise construct the symmetric weighted adjacency A restricted to R using either unit edges (`topology`) or cached mean smoothness (`boundary_normal`). Compute

$$
L=\frac{\operatorname{diag}(A\mathbf{1})-A}{d_{\max}},\qquad
L=Q\operatorname{diag}(\lambda)Q^\top,\qquad
U_R=Q\operatorname{diag}(e^{-t\lambda/2}),\quad t=2.
$$

Check finite symmetric matrices and eigenpairs, PSD and eigenvalues within [0,2] to tolerance `1e-8`; clip only roundoff violations within this tolerance. Use all J modes including repeated and zero eigenvalues. Center U_R columnwise over the active rows. If centered Frobenius norm <= `1e-12`, record a degenerate descriptor fallback. Compute the common semantic scale without a pairwise matrix:

$$
s_F=\sqrt{\frac{2}{J-1}\sum_{i\in R}\lVert F_i-\bar F_R\rVert^2},\qquad
U_s[R]=U_R\,s_F/\sqrt{2},\qquad U_s[\bar R]=0.
$$

If s_F <= `1e-12` use 1.0 and record constant-semantic fallback. Nonfinite F, eigenpairs or descriptor values are numerical/data errors, not silent graph fallbacks. Return `Us[M,J]`, common boolean active mask, graph/spectrum diagnostics and fallback reason (a zero/absent descriptor on structural fallback). No row normalization, independent per-mode RMS scaling, eigenvalue truncation, E2 analytic-active masking or edge repair. For active rows verify pair distance <= s_F + tolerance. Compare centered Gram matrices or pairwise distances during replay, allowing sign/rotation of tied eigenvectors. For a two-node active component of topological degree 1 with edge weight w, the squared unscaled heat row distance is `2*exp(-2*t*w)`; check before semantic scaling. A boundary edge of smaller weight should preserve more separation in this fixture.

Compute both modes once per smoke object from the same graph and F; use one common computed s_F and topology context or verify exact agreement. For later sweeps cache both Us blocks per object in RAM before all clustering trials, or in separate immutable `data_cache/e3/smoothness_v1/` sidecars if needed. If persisted, identity includes graph payload/config hash, F hash, mode, transform constants, code/backend and dtype; reject stale data. Save both blocks and Gram/distance evidence for smoke fixtures only. Estimate J×J dense memory and O(J³) eigensolve cost before full validation; existing maximum M is 519 but check actual live records. Measure peak RSS and time on the largest fixture, and request a different implementation plan if the exact transform becomes infeasible. Do not introduce spectral truncation as an unrecorded optimization.

## E. Frozen reference clustering and validation protocol

Expose a per-object `postprocess_e3(reference_output, graph, mode, gamma, bandwidth)` in `scripts/evaluate_sp_e3.py`. `reference_output` includes F/H_ref and raw predicted types; diagnostics and GT remain separate. Allow a precomputed Us block for positive gamma. For gamma=0 or structural no-Us fallback call the existing `cluster(H_ref, bandwidth)` directly using the original float32 matrix. In particular gamma=0 at b0 bypasses graph construction and the descriptor altogether, preserving the original constant/one-node behavior, native dtype and label ordering. For positive gamma with usable Us, concatenate `[H_ref, gamma * Us]` per object. Use float64 for the concatenated matrix, record dtype, and pass it directly to the same MeanShift. Preserve all M rows; no global feature normalization or graph-induced cluster splitting. Use candidate bandwidth for all objects including fallback (no separate special bandwidth for this semantic reference). Expand raw type predictions and labels with `utils.sp_metrics.expand`, score using `utils.sp_metrics.score` only after predictions. No inferred instance count.

Freeze a resolved `configs/e3/selection_protocol.yaml` now, without running any selection trials. Its future selection settings are fixed by E3 §9.1–9.2.

| Item | Frozen policy |
|---|---|
| IDs | Reuse exact ordered 100-ID `P/manifests/validation_subset.txt`, same for both variants and bandwidth control |
| Shared graph | k=8, positive local median, gate factor 2, min endpoint scale, distinct undirected union, one contact minimum |
| Edge weights | Topology 1; boundary mean per-contact Gaussian affinity, 20 degrees, unoriented, normal epsilon 1e-12, invalid-only edge weight 1 |
| Shared spectrum | Topology-scaled combinatorial heat, t=2, all modes, active centering, inactive zero, float64, eig_tol 1e-8, scale/variance tolerance 1e-12 |
| Gamma / bandwidth | gamma in {0.5,1.0}; BW in {b0,1.15*b0,1.30*b0} = {0.5,0.575,0.65} (resolve once with a documented numeric convention) |
| Budget | 6 combinations per method + 3 gamma=0 BW controls, at most 15 unique clustering-only trials; E3-00 replay is a regression check |
| Selection | Maximum mean object mIoU; candidates within 0.0005 of the best [0,1] score, lower gamma, BW closer to b0, stable trial ID. Bandwidth control ties prefer b0 proximity. Compare common gamma=0.5/BW=b0 and E3-02 selected operating point using grid results. |
| Test | Locked, no test inference, graph construction, scoring or selection during E3-00 |

The future E3-01/02 runners consume the same graph, spectrum and configuration APIs. E3-00 does not need to implement the selection runner or independent variant launchers. Their smoke checks can reuse the common positive-gamma integration tests here.

## F. Tests, fixture replay and smoke audit

### F1. CPU tests and regressions

Use unittest with the existing repository test style. Create `tests/e3_00/test_boundary_graph.py`, `test_boundary_smoothness.py`, `test_boundary_cache.py` and `test_e3_integration.py`. Tests must work on synthetic arrays without loading the checkpoint or entire dataset. Include the following cases from E3 §12.

| Group | Required assertions |
|---|---|
| Neighbours and mapping | Compare kNN, spacing fallback, canonical distinct pairs, gate and group counts with a small explicit NumPy oracle. Test duplicate coordinates, kth-distance ties and repeated runs, N=1, M=1, small N<9, all-coincident geometry, a zero-distance cross-SP pair with positive scale, asymmetric directed choices, disconnected clouds and one-contact edges. Reject nonfinite XYZ and invalid indices/counts. |
| Geometry invariance | Rigid transform and uniform positive scale away from ties/gate thresholds preserve contacts. Node-ID permutation with remapped membership preserves point pairs and permutes graph outputs. Isolated nodes remain represented. Test that production point buffers scale as N*k; dense oracle is test-only. |
| Angular / aggregate | Parallel and antiparallel ->1, 20 degrees ->exp(-0.5), orthogonal ->exp(-10.125), nonunit vectors, clipped dot, zero/NaN/Inf normals, mixed valid/invalid and all-invalid edge fallback. Unequal contacts/mixed angles give mean of individual affinities. A_bnd symmetric and within [0,A_top] with identical topology. Test coplanar, perpendicular, smooth curved and separated patches. |
| Spectral | M=1/2/5/20, disconnected components, repeated eigenvalues, isolated nodes, two-node analytic formula, common active mask/dmax and s_F, bounded pair distances, constant F fallback, zero graph, finite outputs and inactive rows zero. Compare Gram or pair distances for sign/rotation invariance. |
| Fusion and leakage | gamma=0 produces the same dtype, shape, ordered node labels and point predictions as direct `cluster(F,b0)`; bypass graph/Us calls (mock them to raise). Positive gamma uses shared fusion and candidate bandwidth, no-Us fallback uses the reference path, singleton and variable widths supported. Perturb/remove GT, purity, type predictions/parameters and analytic masks while keeping geometry/F fixed; graph and descriptor are unchanged. Score using existing evaluator after predictions. |
| Cache / restart | Native sidecar round trip, empty graph and NaN angle sentinel, stale XYZ/normal/map/config/reference/source/code hash, corrupt/truncated payload, conflicting publication and interrupted resume. Ensure cached/uncached graph, descriptor Gram/distances and partitions match. Descriptor persistence if implemented receives equivalent checks. |

Use 1e-9 absolute tolerance for simple analytic float64 tests, 1e-6 for Gram/pairwise-distance comparison as appropriate and strict equality for integer arrays, topology, counts, partition hashes and type labels. Report maximum observed numerical errors. Run `bash run_e2_08.sh test` through its inherited `E2_PYTHON` environment to execute all earlier E0/E1/E2 regression groups (inspect the current launcher chain); do not change test thresholds to hide failures.

### F2. Fixed real validation fixtures and exact reference replay

Reuse the verified 16 IDs in `results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-fa841677/smoke_ids.txt` (SHA-256 `bf6d7a84bd4683457bb8bbb2eedc91733662ebad8ca02d53f053a9acc96dc725`) and append the smallest known val object, `43309` (7 nodes). Fix this 17-ID list in the audit config, in this order, prior to E3 measurements.

```text
43033 43654 42233 40356 42418 41728 40130 40122 40383
40895 40952 42069 40003 42057 40996 40840 43309
```

Write the actual smoke manifest one ID per line with a final newline (SHA-256 `fa4c623abb71c2f5b0ee3a064c730060faba8dcb5f70b1925c06e7c0fbf0ee40`). All are validation IDs; the E2 coverage inventory reports 1,872 nodes and 170,000 original points for these 17 objects. Object `40003` is all spline with zero E2 analytic coverage, `42418` has 0.26% valid-analytic point coverage and `42057` has 519 nodes. The inherited fixtures also include objects with full analytic coverage. Use plots and diagnostics to identify actual smooth, sharp, curved, weak-contact and isolated examples; do not replace IDs based on E3 results. Cases absent from the real fixtures must still be verified synthetically. The smoke and selection manifests serve distinct purposes.

For each fixed fixture, first verify the live object and pred_v1 payload, call the gamma=0 reference path at `b0=0.5`, and compare against archived `objects_0.5.csv` and `instances_0.5.csv` in the same fixture order. Reuse `scripts.cache_sp_e2_predictions.verify_partition` for its existing checks where practical and `scripts.evaluate_sp_e2.verify_parent`/`grouped_instances` for ordered receipt comparison. Require exact ordered SP label SHA-256 using `sha(labels.astype('<i8').tobytes())`, per-object mIoU/type counts, and all instance record fields. Where the original NPZ exists, compare native F against saved embedding (atol=rtol=1e-6) and exact expanded raw type predictions. Compare F/H_ref byte/dtype identity against the verified sidecar on every object. If archived predictions store full-point instances, compare them modulo label permutation as well. If an NPZ is absent, record this and use exact verified cache/type expansion and archived partition and metric receipts. All objects and original points must be present. No forward pass is required for this cache replay; record zero inference calls. Any mismatch blocks E3 before graph/descriptor evaluation and must be diagnosed against the locked adapter, dtype, environment and cache. Do not regenerate the prior experiment as a workaround.

### F3. Cold graph audit, cached replay and diagnostic outputs

After reference parity, build one graph per object, aggregate both weight modes from those same point pairs, compute both descriptors, validate reuse of common R/dmax/s_F and report their distances and fallbacks. Run the fixed positive gamma=0.5/b0 interface as an integration sanity check for both modes (finite all-node labels and exact raw-type parity); the E3-00 reported segmentation score is gamma=0. Do not use any positive-gamma smoke mIoU to rank or tune methods. Save representative per-mode Us arrays or Gram matrices, eigenvalues, adjacency, active masks, F, reference node/point labels and original member contacts for the fixtures. Reopen graph sidecars in an independently invoked replay stage; verify complete identity, exact graph arrays/digests, spectral Gram/distance tolerance, reference partitions and all archived instance/type metrics. Repeat cold graph construction on the smoke fixtures to verify the cached payload and deterministic pair order; use a separate run directory and time cold/warm paths separately.

For each object record N/M, k, raw directed and unique pair counts, distance-gate rejections, within-SP rejections, retained cross contacts and edges, degree/components/isolation, active-node and represented-point coverage, valid and invalid normal fractions, all-invalid and one-contact edges, local scale fallback, angle/affinity quantiles, spectral active J, eigenvalue range, usable descriptor/fallback reason, s_F and active-pair distance range. Include E2 analytic coverage from the verified E2-00 audit with separate denominators. Do not expect unsupported nodes to have no contacts. Empty graphs or invalid-normal edge fallbacks are valid cases, but nonfinite spectral outputs and missing objects are errors.

Keep GT checks in a reporting function/script after predictions. For a retained point pair with both original GT instance IDs >=0, classify agreement by equality. Group by canonical SP edge to obtain the fraction of labeled contacts with matching instance IDs, with a separate undefined bin if no labels. Report total edge/contact counts, valid label and valid-normal intersections, weight median/quantiles for agreement >=0.9, <=0.1 and mixed edges, with explicit counts. Include a contact-angle or affinity histogram and paired topology/boundary heatmaps with identical node order/color scale; export original-point contacts showing smooth and sharp interfaces where observed. Do not use GT for graph construction, weights, feature scaling or clustering and do not tune the fixed angular scale from these diagnostics. Distinguish E3-00 audit figures from the later segmentation gain/regression figures.

Time source/sidecar verification, KD-tree construction/query/tie handling, grouping/gate, normal aggregation, cache write/read, both eigensolves and scaling, fusion, MeanShift, expansion/scoring and end-to-end cold and warm runs. Record hardware, dependency versions, one-thread BLAS policy, workers, cache bytes and peak RSS (include worker peaks and parent RSS when multiprocessing). Report per-object min/median/p95/max, totals, N/M/J/E distributions and a projected time/memory budget for 100 and 3,999 objects based on measured stage costs. Separate setup/verification and plotting/export costs. Provide a measured recommendation for later Slurm CPU/RAM/time resources before requesting a dataset-wide job.

## G. Execution sequence

Use the actual existing CPU-capable `hpnet_l40s` Python (`/data/users/wm-sharath/conda/envs/hpnet_l40s/bin/python`, overridable via `E3_PYTHON`). Verify required NumPy, SciPy, scikit-learn 1.4.2, h5py, PyYAML and inherited GEON/point loader dependencies. Use `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1`. Start with one worker and measure before raising concurrency; no GPU allocation for cache reads, graph creation, spectral or MeanShift. Use `scripts.sp_e0_data.save_json`/`csv_rows` or equivalent existing helpers for stable structured receipts. Use new run IDs, e.g. local run UUID or Slurm job ID plus UUID, and no overwrites of earlier results.

Implement these CLI stages and test the actual invocations. `audit` resolves the draft reference and validates prerequisites without writing graph sidecars or accessing test data. `smoke` performs F2–F3 with the draft reference, then publishes the canonical reference after parity. `replay` reads the supplied smoke receipt and verifies its binding in a fresh run, checking warm and cold reproducibility. Each stage reports its output directory and exits nonzero on errors, with explicit partial status and failed IDs. `--dry-run` prints resolved command/arguments without submitting a job or starting an audit. No automatic sweep, full validation or held-out stages in this milestone.

```bash
cd /home/wm-sharath/fib/HPNet_GIA
bash -n run_e3.sh
bash run_e3.sh test
# Read-only reference preflight and draft lock in a new run directory.
bash run_e3.sh audit --split val --dry-run
bash run_e3.sh audit --split val
# Use the returned draft lock path; execute the authorized local smoke.
E3_WORKERS=1 bash run_e3.sh smoke --split val --reference "$draft_lock"
# Use the emitted smoke receipt path for an independent replay.
E3_WORKERS=1 bash run_e3.sh replay --split val --smoke "$smoke_json"
```

The launcher must resolve repository-relative paths correctly: when run locally change directory to its own root, and under Slurm use the submitted working directory (`sbatch --chdir`), as fixed in E2-00. Validate CLI arguments and unique output paths, including failure on `--split test`, and prevent unrecognized stages from running jobs. If smoke reveals a missing prediction cache, first diagnose and report the exact missing IDs; reuse the existing authorized E2 inference/cache recovery process once with the same frozen checkpoint and namespace only after approval. Reverify parity before continuing. For later longer workloads use the existing cluster partition/QoS conventions and dry-run the concrete measured CPU-only job command before submission. No long Slurm submission is needed to finish the 17-object local E3-00 smoke.

## H. Artifacts, acceptance and handoff

Use `results/e3/e3_00_boundary_graph_audit/<reference_id>/<run-id>/` for immutable outputs and `logs/e3/e3_00_boundary_graph_audit/` for any approved Slurm logs. The reference ID can be `e2_00_semantic_e1_07_localoff_seed42`. All machine-readable receipts bind actual file paths and SHA-256 values, format versions, reference/config/source and manifest/cache digests. Save source hashes for the new production modules and existing dependencies. Record commands, Git status/commit, dirty diff/source snapshot as appropriate, environment, CPU resources and exit codes. Do not hash mutable progress files into a PASS receipt before they are final.

| Output | Required contents |
|---|---|
| `results/e3/reference_lock.json`, `reference_decision.md`, `reference_inventory.json` | Verified semantic reference decision, evidence for all E2 methods, exact frozen F/H_ref and b0, source/config/checkpoint/manifests, replay binding |
| `resolved_config.yaml`, `provenance.json`, `manifests/`, `selection_protocol.yaml` | Exact graph/numeric policy, source revision, ordered smoke and selection IDs, split identities, environment, reproduction commands |
| `graph_schema.json`, `graph_manifest.csv`, `progress.csv`, `failed_records.csv` | Schema and cache validation, source and payload hashes, ordered object coverage, resume state, errors and cache storage |
| `objects.csv`, `instances.csv`, `reference_replay.csv`, `reference_replay.json` | Exact gamma=0 parity, archived comparison per object and instance (including ordered partition hash and raw type counts), smoke aggregate only, point expansion completeness |
| `coverage.csv`, `edge_statistics.json`, `spectral_diagnostics.csv`, `boundary_diagnostic.csv` | Graph/normal/contact/active coverage, both spectral checks, fallbacks and labeled contact agreement with denominators |
| `timings.csv`, `summary.json`, `examples/`, `figures/`, `AUDIT.md` | Cold/warm costs, peak RSS/cache bytes, fixture arrays/plots, scope, limitations, missing checks, suggested later compute budget |
| `smoke.json`, `replay.json`, `E3_00_HANDOFF.json` | Test and smoke/replay evidence, frozen reference, cache bindings, canonical reusable APIs, all required artifact hashes, status and next stage commands |

Pass E3-00 only after all of the following.

- The validation-based reference choice and all locked inputs/digests are independently verified. E3 reference selection is unaffected by held-out results.
- Required CPU synthetic and inherited regression tests pass. No changes to frozen model assets, partition, source geometry, existing prediction cache or evaluator.
- All 17 real objects have exact reference replay, matching type counts and ordered partitions/instance records, all original points and nodes, and correct feature identity.
- One contact topology serves both modes; graph, normal and spectral invariants and cache cold/warm independent replay pass. Valid structural fallback is retained and counted. No data-contract/numerical errors are hidden as fallbacks.
- Smoke reports include actual graph and angular diagnostics, GT isolation checks, active coverage including spline/unsupported nodes, measured costs and a frozen validation selection protocol. No new experimental selection scores or test evaluations are claimed.
- The handoff can be loaded and every referenced digest verified in a fresh process. Include `build_contacts`, `aggregate_boundary_graph`, graph cache read/publish, `smoothness_descriptor` and `postprocess_e3` API locations, frozen reference and selection manifest, graph config digest and exact reproduction commands. E3-01 and E3-02 must consume this PASS handoff and identical graph/transform settings.

Write `docs/E3-00_Milestone_Report.md` and append an E3-00 entry to `EXPERIMENTS.md` with the actual status, paths, tests, replay outcomes and pending work. If any gate is missing, mark PARTIAL/BLOCKED/NOT RUN and include exact denominators and failure reasons; do not issue a PASS handoff. The next milestone is the paired E3-01/E3-02 selection-subset comparison using the frozen 15-trial budget, followed by approved full-validation and held-out stages. See [E3 specification §§9, 13–14](../HPNet_E3_Boundary_Aware_Smoothness_Implementation_Spec.md#13-coding-agent-work-packages-sequential-minimal).
