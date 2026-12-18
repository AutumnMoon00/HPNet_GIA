# HPNet-GIA — E2: Superpoint-level Geometric Consistency

**Version:** 1.0 · 2026-12-09  
**Status:** Proposed implementation specification for coding agents; no E2 runs executed  
**Project:** Primitive-instance segmentation on ABCParts with HPNet-style superpoint descriptors  
**Repository:** `HPNet_GIA` — inspect the completed E1 commit before creating a working branch  
**Predecessors:** `HPNet_E0_Superpoint_Implementation_Spec.md`, `E0-01_Implementation_Plan.md`, `E0-02_Implementation_Plan.md`, `HPNet_E1_Geometric_Features_Implementation_Spec.md`, and actual completed E0/E1 run artifacts.

> **Research question:** Can primitive-to-superpoint geometric compatibility, calculated using original constituent points but represented by an M × M superpoint affinity matrix, improve primitive-instance segmentation beyond the learned semantic embeddings of E0/E1?
>
> E2 is initially an inference-only study. It does not retrain the descriptor network, alter the partition, or introduce boundary smoothness. The central comparison is centroid-based compatibility versus member-point compatibility using the same frozen network predictions. A reproducible negative result is scientifically useful.

## 0. Instructions for coding agents (read first)

1. Inspect Git status, active branch, commit SHA, E0/E1 implementation and final reports before editing. Do not assume proposed paths or keys below exist. Preserve existing local work, legacy point-level HPNet, and E0/E1 model/evaluation paths. Suggested new branch: `exp-02`, only if approved and available.
2. Do not reset branches, rewrite HDF5 inputs, overwrite existing runs, push commits, or submit large Slurm jobs without the user's approval. Use additive modules, versioned caches and unique run directories.
3. Freeze a completed E1 reference using validation results only (E0 is a permitted fallback if E1 offers no justified improvement). Pin architecture, checkpoint, scaler, feature mask, manifest hashes, type mapping and evaluator. Do not assume E1-04 is the winner.
4. All primary E2 variants consume identical cached model predictions and original member points. No training, fine-tuning, optimizer steps, backpropagation, parameter-head repair by training, or ground-truth input in deployable E2.
5. Keep all M superpoints and all original points for final scoring, including unsupported spline types, small instances, impure nodes and isolated nodes. Never use ground truth, purity, GT parameter validity or labels to decide production affinity, fitting, masking, bandwidth or clustering.
6. Implement one permanent experiment ID at a time. Distinguish algorithm choices from numerical safeguards; register changed policies explicitly. Do not silently substitute centroid-only, squared-distance conventions, or new metrics.
7. Complete synthetic tests, baseline replay and small validation pilots before a full sweep. Report `NOT RUN` with reasons and exact commands. No target mIoU is specified; scientific success means a fair, reproducible comparison.
8. Treat the held-out split as locked: select all hyperparameters, parent, winner and optional extensions using validation only. Existing E0/E1 test results are historical comparators, not tuning signals.

### 0.1 Evidence and limits

The E0 and E1 specification files and E0-01 implementation plan were inspected when writing this document. The user reports completing both stages. The current E1 leaderboard, exact implementation, final winning checkpoint, and private working tree could not be verified. Milestone A resolves these facts rather than inventing them. Upstream HPNet's `utils/primitive_dis.py`, `utils/abc_utils.py`, `train.py` and `option.py` were inspected. Their behavior is distinguished from the proposed E2 implementation below. This specification is a plan, not a result or executable patch.

## 1. Scope and hypotheses

### 1.1 Progression from E0 and E1

| Stage | Network input and learning | Clustering features | Unit |
|---|---|---|---|
| E0 | Centroid XYZ + representative normal; supervised descriptor network | Learned semantic embedding F | Superpoint |
| E1 | Adds internal geometric statistics and feature fusion (actual selected variant may differ) | F | Superpoint |
| E2 | Same trained model and inputs as selected parent | F + geometric consistency spectral embedding Uc | Superpoint |
| E3 (future) | Same or later approved network | F + Uc + boundary-aware smoothness Us | Superpoint |
| E4 (future) | Explicit learned graph relationships | To be studied | Superpoint |

The distinction from E1 is fundamental. E1 describes the geometry **inside** a region to improve the network's predictions. E2 evaluates the relationship **between** regions: do the original points in one superpoint agree with the primitive predicted for another? The original points participate in residual computation, not as additional neural-network nodes.

### 1.2 What changes and what stays fixed

Changes: decode predicted primitive types and parameters; evaluate directed point-to-primitive compatibility; aggregate member points into M × M affinity; construct symmetric normalized affinity; compute a consistency spectral embedding; fuse with F; run MeanShift. Optional experiments test approximations, kernel conventions, spline fitting and entropy weights.

Unchanged: fixed partition and point order; selected parent checkpoint and all model inputs, architecture, outputs, parameters and normalization; parent training losses; split and ground truth; full-point evaluator; raw primitive type predictions; no explicit boundary graph. The only possible change to type metrics is a clustering-dependent metric; raw point-type accuracy must be identical for frozen predictions. Report such metrics separately.

### 1.3 Hypotheses

| ID | Hypothesis |
|---|---|
| H2-C | Analytic primitive compatibility provides complementary information beyond F. |
| H2-M | All-member-point compatibility outperforms centroid-only compatibility under the same kernel and fusion protocol. |
| H2-R | Averaging point affinities and exponentiating an aggregated residual are different; their usefulness depends on impurity, curvature and support. |
| H2-P | Predicted primitive quality limits consistency; a GT-parameter diagnostic can identify this bottleneck. |
| H2-S | A fixed-size sample of member points and/or exact plane moments can preserve useful compatibility while reducing overhead. |
| H2-B | Candidate-patch B-spline fitting may extend coverage beyond analytic primitives, at additional computational cost. |
| H2-F | Semantic and consistency representations complement one another; geometry alone may merge spatially separate coplanar or coaxial patches. |

Do not infer that a high affinity means same instance. Two different trimmed CAD faces can lie on the same infinite underlying surface. A low affinity can result from inaccurate predicted parameters, not a true boundary. E2 is dense compatibility, not the local smoothness graph of E3.

## 2. Freeze the reference (milestone A)

### 2.1 Reference lock

Read `EXPERIMENTS.md`, E0/E1 final reports, saved YAML, selections, checkpoints, data/cache metadata and actual evaluator. Confirm the parent from the E1 handoff (if any). Select using compatible full-validation instance mIoU; for effectively tied results use a predeclared tie rule (simpler model / lower cost, then stable ID). If E1 is not better or is impractical, document a validation-based decision to use E0. Keep one parent for all primary E2 comparisons. A second parent is a separate confirmation experiment, not part of the main ablation.

Write `results/e2/reference_lock.json` and `REFERENCE_DECISION.md` with:

- actual experiment ID, run/job ID, seed, model architecture, code SHA, dirty-tree provenance, checkpoint path and SHA256;
- model forward API, output shapes, logits versus log-probabilities, type mapping, parameter convention and validity policy;
- parent feature cache schema, scaler digest, active feature mask, coordinate frame, normal handling and E1 fusion type;
- exact split manifests and SHA256, selection subset IDs and actual coverage; fixed partition and original-row mapping provenance;
- parent clustering normalization, selected bandwidth, metric implementation/version, known full validation score and historical test score (not for selection);
- actual evaluation hardware/software, timing boundaries, deterministic settings and tolerances;
- decision rationale and missing evidence.

Reproduce the parent on a fixed validation fixture with its **saved** bandwidth and checkpoint. Compare per-object embeddings/logits/parameters where available, partitions (label-permutation invariant), point-type predictions and exact metric outputs within tolerance. If parity fails, stop and diagnose before E2. Do not silently reselect the parent or change its feature scaling.

### 2.2 Dataset history and provenance

E0-00 reported 23,996 of 24,000 train objects verified, 3,999 validation and 4,111 test; four initially missing training IDs were `04722`, `10317`, `21759`, `22497`. Use the actual completed parent manifests and their documented resolution, not attempted-ID lists. Historical E0-01 job 4372 had 61.97% full-validation matched instance mIoU and 61.73% test, according to the E0-02 plan. These are not E1 results or target thresholds.

Audit history reports mean per-object partition accuracy ceilings of about 95.48%, 95.52%, 95.63% (train/val/test). This is a point-label accuracy ceiling for a fixed partition, not an instance-mIoU ceiling. Preserve it as a diagnostic only.

### 2.3 No new neural-network training

Set model to `eval()` and use `torch.inference_mode()` for the frozen forward (handle spline optimization separately if required). Verify weights/buffers unchanged by state hash and ensure no optimizer is created for primary E2. A pretrained SplineNet, if used, is also frozen; per-object geometry fitting is not dataset-level training. If model predictions are insufficient, record this rather than silently retraining. A later model-training intervention needs a new research ID outside the primary E2 comparison.

## 3. Named E2 experiment registry

Names are permanent. Run prefixes use lowercase underscores; use `parent_id`, seed, config hash and unique run ID to distinguish repetitions. `G` denotes consistency spectral features, not E1 handcrafted geometry.

| ID | Permanent run prefix | Geometry source and affinity | Clustering representation | Role |
|---|---|---|---|---|
| E2-00 | `e2_00_prediction_geometry_audit` | Frozen prediction/parameter audit; synthetic geometry and cache validation | F for parity only | Mandatory, no new training |
| E2-01 | `e2_01_centroid_consistency` | Predicted analytic primitive; centroid residual | F + G | Centroid-only control |
| E2-02 | `e2_02_member_mean_affinity` | Predicted analytic primitive; mean of member-point Gaussian affinities | F + G | Main proposed method |
| E2-03 | `e2_03_member_rms_residual` | Predicted analytic primitive; Gaussian of mean squared member residual | F + G | Alternative aggregation |
| E2-04 | `e2_04_consistency_only` | E2-02 affinity; no F in clustering where available | G (with explicit semantic fallback) | Diagnostic, complementarity |
| E2-05 | `e2_05_oracle_analytic` | GT analytic type/parameters from documented target policy | F + G | Oracle diagnostic ONLY; not deployable |
| E2-06 | `e2_06_member_sampled` | E2-02 with deterministic member samples (8/16/32) | F + G | Efficiency ablation |
| E2-07 | `e2_07_plane_moment_rms` | E2-03 with exact plane residual from centroid + covariance | F + G | Exact computational equivalence / efficiency |
| E2-08 | `e2_08_legacy_kernel` | E2-02 but upstream fourth-power residual kernel | F + G | Upstream convention sensitivity |
| E2-09 | `e2_09_bspline_candidate_fit` | E2-02 plus predicted candidate-patch spline surfaces | F + G | Optional, full-category extension |
| E2-10 | `e2_10_entropy_fusion` | Chosen validated non-oracle E2 affinity | F + G with entropy weights | Optional HPNet-inspired weighting |

Additional non-experiment reference rows:

- `REF-PARENT-LOCKED`: F only, exact original saved parent bandwidth; E2-00 must reproduce it.
- `REF-PARENT-RETUNED`: F only with the same validation split/grid afforded to E2 (if selection budget differs); distinguish from locked reference. The beta=0 control must reproduce F-only clustering at the same bandwidth exactly.

**Required programme:** E2-00 through E2-05 (E2-05 oracle on validation only by default). E2-06–08 are recommended secondary experiments, particularly if efficiency and upstream compatibility are research priorities. E2-09/10 are conditional extensions and may be deferred with reasons. Primary claims must not depend on unfinished optional work. No results-based renumbering.

Execution order: A → E2-00 → synthetic kernels and E2-01/02 → spectral/fusion regression → validation pilot → E2-03/04/05 → select primary configurations → E2-06/07/08 if approved → optional E2-09/10 → lock results → held-out evaluation and E3 handoff. No new test tuning after any stage.

### 3.1 Controlled comparisons

| Contrast | Interpretation |
|---|---|
| E2-01 vs parent | Does predicted analytic geometry using centroids add value? |
| E2-02 vs E2-01 | Does retaining actual member positions help beyond centroid compatibility? |
| E2-03 vs E2-02 | Does the residual aggregation choice matter? |
| E2-04 vs E2-02 and parent | Is geometry alone adequate, or is F complementary? |
| E2-05 vs E2-02 (same eligibility subset and settings) | How much might parameter/type errors constrain consistency? Not a formal upper bound. |
| E2-06 vs E2-02 | Accuracy/coverage versus member-sampling cost |
| E2-07 vs E2-03 | Exact plane-moment equivalence and cost; not a new segmentation model |
| E2-08 vs E2-02 | Fourth-power kernel versus intended squared-distance Gaussian |
| E2-09 vs analytic-only E2-02 | Added spline coverage and effects of candidate fitting |
| E2-10 vs same affinity with fixed fusion | Effect of entropy-based weighting |

For E2-01 vs E2-02 and E2-03, report both a common-settings paired comparison (same sigma, K, beta, bandwidth and availability mask) and separately validation-optimized settings under equal search budgets. Otherwise gains may reflect different tuning rather than member geometry. Report oracle on all-object validation and a matched availability subset; never rank it among deployable methods.

## 4. Upstream HPNet behavior and deviations to document

Source references (inspect local fork too):

- `utils/primitive_dis.py`: https://github.com/SimingYan/HPNet/blob/main/utils/primitive_dis.py
- `utils/abc_utils.py`: https://github.com/SimingYan/HPNet/blob/main/utils/abc_utils.py
- `train.py`: https://github.com/SimingYan/HPNet/blob/main/train.py
- `option.py`: https://github.com/SimingYan/HPNet/blob/main/option.py

| Original public code | E2 design |
|---|---|
| `construction_affinity_matrix_type` evaluates every sampled point against predicted primitive(s) | Evaluate original member positions against M node primitives; aggregate to M × M |
| Argmax type; mapping 0/6/7 → 9 and 8 → 2 in `map_type_gt` | Verify mapping in local parent; preserve raw IDs for evaluation and map a copy for geometry |
| Skips predicted type groups with <30 elements, including analytic types | Remove this group-size rule for analytic per-node predictions. Validate each candidate numerically; tiny patches can still be valid. |
| Default distance methods return squared distances (`sqrt=False`); affinity squares those outputs again | Primary E2 kernel uses squared physical residual exactly once. E2-08 explicitly tests upstream fourth-power behavior. |
| Invalid entries filled with tiny positive affinity; degree normalization precedes final symmetrization | E2 uses an explicitly valid induced graph, symmetric weights first, then degree normalization. No fake connections for missing candidates. |
| B-splines fitted by type group using pretrained spline fitter; no 22-vector spline parameters | E2 primary is analytic-only, with explicit semantic fallback. E2-09 fits original member points in predicted candidate patches, not GT groups. |
| `torch.lobpcg(k=topK, niter=10)`; row-normalizes eigenvectors | Full symmetric `eigh` for small graphs, positive-mode scaling and a documented normalization/fallback policy. |
| `compute_entropy` hardcodes seven blocks of 1,000; entropy offsets combined with descriptor blocks | Fixed fusion primary; arbitrary-size guarded entropy optional E2-10. |
| Upstream defaults sigma 0.8, topK 10, bandwidth 0.85 | Do not blindly copy: residual units and fusion scales differ. Tune using validation only. |

Crucial distinction: E2 is inspired by the HPNet consistency module, not a bit-exact port. E2-08 isolates the kernel only; it is not a full reproduction of the upstream postprocessor (graph normalization, missing-node policy, spectral solver and representation differ). Record source commit/version in the agent audit.

## 5. Data and frozen prediction contract (E2-00)

### 5.1 Logical arrays per CAD object

| Field | Shape / type | Source and use |
|---|---|---|
| `points` | `[N,3]`, float | Original XYZ in frozen coordinate frame; consistency target samples |
| `normals` | `[N,3]`, float | Parent feature extraction, optional spline fitting if required; not E3 smoothness |
| `point2sp` | `[N]`, int | Exact mapping into model node order |
| `sp_centroid` | `[M,3]`, float | Parent input and centroid control |
| `sp_normal` | `[M,3]`, float | Parent input (not a new affinity) |
| `sp_size` | `[M]`, int | Member count; diagnostics and aggregation denominator |
| `sp_cov` | `[M,3,3]`, float64 recommended | Optional raw population covariance for E2-07 |
| `sp_geom` / scaler / mask | As selected E1 | Parent input only; no new feature design |
| `embedding` | `[M,128]`, float (verify actual D) | Frozen semantic descriptor F |
| `type_logits` | `[M,C]`, float | Frozen raw logits/log-probabilities; verify C (usually 10) |
| `param_pred` | `[M,22]`, float | Frozen predicted analytic parameters |
| `pred_type_raw` | `[M]`, int | Argmax of raw head; existing evaluator uses its own mapping |
| `pred_type_geom` | `[M]`, int | Copy mapped to geometric kernel types |
| `candidate_valid` | `[M]`, bool | Derived solely from predicted type/params and numerical policy |
| `gt_instance`, `gt_type`, `gt_param` | Original aligned arrays | Evaluator and separate E2-05 ONLY |

Batched network interface may use `[1,M,D]`; remove only the batch dimension explicitly, never use an unrestricted `squeeze()` which breaks M=1. Use E0/E1 adapter instead of duplicating source-row alignment code. Assert `M>=1`, `N>=1`, contiguous `point2sp`, positive counts and `bincount(point2sp)==sp_size`. Verify centroids from actual members with tolerance, input mapping/order and no original points omitted. Fail preflight on inconsistent source geometry. A missing GT label cannot invalidate a production candidate.

### 5.2 Prediction cache

Run frozen parent forward exactly once per object per checkpoint (when possible); subsequent E2 variants load identical outputs. Prefer additive HDF5 sidecars or the actual existing validated cache. Example `data_cache/e2/pred_v1/<parent_digest>/<split>/<object_id>.h5`. Store F, raw type head, raw parameter vector, original row/mapping digest, object ID, model-node count, parent checkpoint SHA, scaler/feature-cache hashes, code and environment metadata, dtype and format version. No GT required in prediction cache. Keep original member points in existing source files; store references/digests, not redundant full copies. Do not regenerate E1 features differently. Never include a test cache in tuning code.

Use atomic temporary-file writes, explicit successful-ID manifests, checksum validation, restart support and no silent skip. Store cache in full precision (float32 or parent native output) with numerical comparisons against online forward. If raw normal/parameter validity is unavailable, inspect and record it; do not infer validity using GT. If using GPU-produced cache for timings, distinguish cache replay from actual end-to-end cold inference.

Suggested object-level CSR membership for efficient grouping:

```python
order = np.argsort(point2sp, kind='stable')
counts = np.bincount(point2sp, minlength=M)
ptr = np.r_[0, np.cumsum(counts)]
# points[order[ptr[i]:ptr[i+1]]] gives member positions in original-row order
```

Keep original row identities for deterministic sampling and output expansion. Avoid changing the partition or sorting output predictions without restoring node order.

### 5.3 E2-00 audit deliverables

- Frozen checkpoint replay metrics and exact split IDs; unchanged state hash.
- Predicted-type histogram per split used in the audit (raw and mapped), eligible analytic node/point fractions, all-spline and low-coverage object counts, count of each invalid reason. During development inspect validation only (and training if needed for scaling); test audit after protocol lock.
- Per-type distributions of radii, plane offsets, axis norms, angles, finite values and self-residuals using predicted surfaces. Report residual units and coordinate extents. Flag cone layout differences explicitly.
- Representative plane/cylinder/sphere/cone and spline-heavy objects; fixed debug ID list chosen using training/validation, never test.
- Label-conditioned diagnostic residual/type correctness only in evaluation namespace, not cache generation or selection rules for individual nodes.
- `AUDIT.md`, `prediction_manifest.csv`, `candidate_validity.csv`, residual plots, per-object M/N and coverage, cache size and timing, replay report, schema/digest.

## 6. Primitive decoding and distance functions (core implementation)

### 6.1 Type and parameter conventions

For each candidate j, use mapped predicted type and the corresponding slice. Verify the actual local head, target labels and existing distance code before implementing. Public HPNet uses:

| Geometry type | Mapped ID | Slice | Upstream distance interpretation |
|---|---:|---|---|
| Sphere | 5 | `[0:4]` | center c (3), radius r (1) |
| Plane | 1 | `[4:8]` | normal n (3), offset d (1), plane n·p = d |
| Cylinder | 4 | `[8:15]` | axis a (3), point on axis c (3), radius r (1) |
| Cone | 3 | `[15:22]` | apex b (3), axis a (3), half-angle theta (1) in radians in the distance utility |
| Open B-spline | 2 (also raw 8) | none | fitted sampled surface |
| Closed B-spline | 9 (also raw 0/6/7) | none | fitted sampled surface |

**Cone caution:** public `models/dgcnn.py` normalizes the first three values of the cone slice, while public `distance_from_cone` interprets the first three as apex and the next three as axis. Inspect the completed E0/E1 model and training target convention; validate on actual GT examples and synthetic cones. Do not blindly reorder parameters or conclude that the first vector is an axis. If actual prediction/target conventions conflict, document it, exclude unverified cones from all main analytic variants under a shared policy until resolved, and report coverage. Never retrain or change the frozen checkpoint in E2. If a repair to decoding is scientifically justified, version it and compare with the prior decoder.

### 6.2 Define squared residual q, not an ambiguous distance

Let `q(p,theta_j)` be nonnegative **squared physical distance** in the parent's coordinate units squared, so `d = sqrt(q)` is physical distance. Use explicit function name `primitive_squared_residual`, and return `[P,J]` for P sample points and J candidates of one type (or a chunk). No global reduction inside this kernel.

For unit plane normal n and offset d0:

$$q_{plane}(p)=(n^\top p-d_0)^2.$$

For sphere center c and radius r:

$$q_{sphere}(p)=(\|p-c\|_2-r)^2.$$

For a cylinder with unit axis a, point c on axis and radius r:

$$v=p-c,\quad q_{cyl}(p)=(\|v-(a^\top v)a\|_2-r)^2.$$

For a one-nappe cone with apex b, unit axis a and half-angle theta in (0, pi/2), let v=p-b, z=a·v, rho=||v-za||. In the 2D meridian plane project onto the generating ray `(cos(theta), sin(theta))`:

$$t=\max(0,z\cos\theta+\rho\sin\theta),$$

$$q_{cone}(p)=(z-t\cos\theta)^2+(\rho-t\sin\theta)^2.$$

This is squared distance to the infinite single-nappe cone including its apex; matches the intended ray geometry of the upstream angle-clipping formula away from numerical clamps. Verify the dataset's cone convention; a double-nappe cone is not the same. All these are distances to underlying untrimmed analytic surfaces, not finite CAD patches. This explains potential merges of separate coplanar faces.

For a spline approximation with sampled surface Q, `q(p)=min_{q∈Q}||p-q||²` (one-sided point-to-surface samples). Approximation quality depends on sampling density; optional E2-09 only.

### 6.3 Candidate validation and normalization

- Decode using raw predicted types; no GT validity masks or GT instance labels. Preserve original logits/params and raw type IDs for evaluation.
- Require finite relevant slice, nonzero normal/axis norm, nonnegative/positive radius under declared convention, physically valid half-angle and verified type layout. Unused slices do not determine candidate validity. Start with positive radius (e.g. `r > 0`) and a small documented axis norm threshold (e.g. 1e-8). No arbitrary confidence threshold in primary variants. Nonfinite semantic F is a model/data error, not a silent fallback.
- For a plane represented by unnormalized (n,d0), divide both by ||n|| to preserve the same plane; if head already outputs unit n and offset, do not change offset other than consistent normalization. For cylinder/cone normalize direction vector only. Do not abs radii, clamp wrong angles to plausible values, or replace zero axes with guessed axes without a separate registered policy.
- Keep raw predictions and decoded candidates separately. Candidate self-residuals are diagnostic; no GT-based or self-fit threshold initially. Poor but valid parameters remain part of the test.
- Float64 reference kernels for unit tests; stable float32 or float64 batched production kernels. Use explicit device/dtype, clamp only numerical roundoff in squared distances, detect nonfinite results, do not hide bugs. Use positive finite sigma. Exponent underflow is allowed to give zero affinity; record saturation and fallback counts.
- Never apply `sqrt` with a large floor to exact zero residual merely to call upstream code. If reusing upstream methods, verify shape, units, numerical floors and cone policy against reference formulas. Use an adapter rather than silently modifying legacy utilities.

### 6.4 Gaussian kernel convention (critical)

Primary E2:

$$k_\sigma(q)=\exp[-q/(2\sigma^2)],\qquad \sigma>0.$$

Sigma is in coordinate units. If a point is at physical distance sigma from a primitive, affinity is exp(-1/2) ≈ 0.60653. Squared residual q is already squared; do **not** square q again.

Upstream code currently computes `exp(-distance_matrix**2/(2*sigma*sigma))` on distance routines whose defaults return squared residual. E2-08 intentionally implements:

$$k^{legacy}_{\tau}(q)=\exp[-q^2/(2\tau^2)].$$

Tau is in squared-coordinate units. Compare with equivalent scale at a common reference distance by starting `tau=sigma**2`; then give both kernels the same validation search budget. This is a sensitivity experiment, not a claim that the original paper intentionally used fourth power. Use a simple numerical test: physical distance 2, sigma 1 gives exp(-2) for the primary kernel, whereas tau 1 gives exp(-8) for the legacy kernel.

## 7. Directed superpoint compatibility (E2-01/02/03)

### 7.1 Notation and why it is directional

Let S_i be the set of original member points of node i, n_i its size, c_i its centroid and theta_j the primitive decoded from the frozen prediction at node j. Define W[i,j] as compatibility of **source region i's points** with **target candidate j's primitive**. Generally W[i,j] != W[j,i]. Do not accidentally transpose axes in grouping or aggregation. M is variable per object.

### 7.2 E2-01 — Centroid-only control

$$W^{centroid}_{ij}=k_\sigma(q(c_i,\theta_j)).$$

One residual per source node and valid candidate. Complexity O(M²) residuals. Note that a centroid of a curved surface can lie inside the surface. Keep the same candidates and availability mask as E2-02. Do not fit primitives to centroids in this control; use the same predicted primitive as E2-02.

### 7.3 E2-02 — Mean member affinity (main)

$$\boxed{W^{mean}_{ij}=\frac{1}{n_i}\sum_{p\in S_i}\exp[-q(p,\theta_j)/(2\sigma^2)]}.$$

This directly aggregates point-to-primitive affinities. Every original member is used. It is not the average of predicted parameter vectors or a new training loss. Normalize by n_i so large superpoints do not automatically get greater directed affinity. The average may tolerate a minority of outliers, but it does not explicitly reject impurity. No GT purity filtering.

### 7.4 E2-03 — RMS residual kernel

$$\bar q_{ij}=\frac{1}{n_i}\sum_{p\in S_i}q(p,\theta_j),$$

$$W^{rms}_{ij}=\exp[-\bar q_{ij}/(2\sigma^2)].$$

Equivalently apply the Gaussian to RMS physical distance sqrt(bar q). This is different from E2-02: for equal sigma Jensen's inequality implies W_mean >= W_rms for the same nonnegative residuals. Equality holds when all member residuals are equal. Large residuals can penalize RMS more strongly. Check this property in tests. Example with two squared residuals 0 and 4, sigma=1: mean affinity (1+exp(-2))/2 ≈ 0.5677; RMS kernel exp(-1) ≈ 0.3679. Neither is guaranteed better for segmentation.

### 7.5 Efficient computation and reference pseudocode

For analytic candidates, compute residuals in type-homogeneous blocks across original point rows, then aggregate with scatter/index-add by `point2sp`. For each block, keep only M × J accumulators; do not allocate N × N matrices or materialize N × M × 3 globally. Chunk both rows and candidate columns using measured memory. Example pseudocode (adapt device, dtype and decoder):

```python
# q: nonnegative squared physical residual [len(rows), len(cols)]
W = zeros((M, M)); valid = decode_candidates(pred_type, pred_params)
for cols in type_grouped_candidate_chunks(valid):
    sums = zeros((M, len(cols)))
    for rows in point_chunks(N):
        q = primitive_squared_residual(points[rows], candidates[cols])
        values = exp(-q / (2*sigma**2)) if mode == 'mean' else q
        sums.index_add_(0, point2sp[rows], values)
    agg = sums / sp_size[:, None]
    W[:, cols] = agg if mode == 'mean' else exp(-agg / (2*sigma**2))
# centroid mode uses sp_centroid directly; invalid columns remain masked.
```

In production use stable deterministic reductions or a CPU reference to check GPU nondeterminism, with documented tolerances. Chunk size should not change scores beyond roundoff. For multi-sigma validation, reuse the residual block across kernels if memory allows; RMS stores only M × M mean q, mean-affinity must apply each kernel before aggregation. Avoid caching full N × M residuals by default; cache M × M summaries only if budgeted and hashed by candidate source, sigma and aggregation. Use no GT in the production builder.

Complexity with J valid analytic nodes: O(NJ) residual evaluations for E2-02/03 and O(MJ) centroid. With N=10,000, M=100, J=100: 1,000,000 residuals versus 10,000 centroid residuals, and only 10,000 affinity entries versus 49 million for a 7,000-point dense matrix. This is an operation-count illustration, not a measured runtime or total memory speedup. Full eigendecomposition is O(M³); track largest M before deciding whether sparse methods are warranted.

## 8. Symmetric affinity and unsupported nodes

### 8.1 Primary availability policy: valid induced graph

For analytic-only E2, a valid candidate is a verified analytic predicted type with numerically valid parameters. Let V be the set of valid candidate nodes, J=|V|. W is directed; compute on V × V:

$$A_{ij}=\frac{W_{ij}+W_{ji}}{2}\quad (i,j\in V, i\ne j),\qquad A_{ii}=0.$$

All other entries are zero in the full M × M diagnostic matrix. Set diagonal to zero to avoid giving every node artificial self-support. Do not use epsilon edges to connect invalid or unsupported nodes. The spectral graph uses the induced valid submatrix, so spline/invalid nodes cannot introduce artificial eigenmodes. This is a conservative proposed policy, not the upstream algorithm. It means compatibility from invalid source nodes to valid candidates, though computable, is not used in the primary graph. Count this loss of coverage. A separately named optional one-direction extension could exploit it but is not part of E2-01–03.

Calculate degree from symmetric weights, `D_i=sum_j A_ij`. Define active set R as valid nodes with degree > `degree_tol` (suggest 1e-12 in float64; check sensitivity). Recompute on the active subgraph if pruning removes edges until degrees are safe. If fewer than two active nodes, all-zero graph or no useful nontrivial spectral features, use F-only fallback for the whole object. Do not exclude the object from metrics. Report valid, active and isolated counts by node and represented original points.

### 8.2 Symmetric normalization

On active nodes:

$$\tilde A=D^{-1/2}AD^{-1/2}.$$

Check symmetry, finite entries, nonnegative weights before decomposition, degrees and eigenvalue bounds (normalized symmetric nonnegative adjacency has eigenvalues in [-1,1] up to numerical tolerance). No inversion of zero degrees. A is an adjacency, not necessarily positive semidefinite. Degree normalization after symmetrization is a deliberate mathematical choice; original HPNet normalizes its directed matrix then symmetrizes.

### 8.3 Missing consistency descriptors

Primary policy: center the spectral coordinates over active nodes, then assign zeros to inactive nodes (mean spectral coordinate). Preserve all M rows. If no informative spectral features, return a zero block and cluster exactly with the saved semantic representation at the chosen bandwidth. For beta=0, bypass all geometry. Zero fill is a documented engineering fallback, **not mathematically neutral for pairs with one active node**; it may affect distances between supported and unsupported nodes. Quantify by coverage-bin and spline-heavy metrics; do not claim analytic-only E2 solves splines. E2-09 increases coverage. Optionally compare an object-wide semantic fallback under a predeclared minimum active fraction in a distinct later run; do not quietly change policy mid-study.

No node removal from the original point prediction set; do not use GT classes to selectively evaluate only easy analytic objects in the primary score. Also report analytic-only GT subgroup metrics separately for interpretation.

## 9. Spectral descriptor (small graph design)

### 9.1 Eigensolver and mode selection

For each object, use a full symmetric eigensolver on active normalized affinity, e.g. `torch.linalg.eigh` or `numpy.linalg.eigh` in float64. `torch.lobpcg` requires at least three rows per requested eigenpair and is fragile for tiny M; no need to use it initially. CPU vs GPU benchmark optional, fixed within comparable runs.

Let eigenvalues be sorted descending. Retain at most K positive modes (suggest K ∈ {4,8,10} after validation pilot), eigenvalue > 1e-8 (relative to normalized eigenvalue scale). Negative eigenvalues are legitimate for an adjacency and are not passed into square root. Do not use largest absolute eigenvalues by accident. Use

$$U_R=[\sqrt{\lambda_1}u_1,\ldots,\sqrt{\lambda_k}u_k].$$

Primary policy keeps positive modes including the largest, then centers columns over active nodes. Pad unused dimensions with zero to configured K, restore original node order, and leave inactive nodes zero. No row normalization in the primary proposal; it would change metric geometry and must be a named spectral-policy ablation if tested. Public HPNet row-normalizes eigenvectors without explicit eigenvalue scaling in its `train.py`; this E2 choice is not exact legacy behavior.

Handle repeated eigenvalues near the K cutoff: use a predeclared tolerance (e.g. 1e-7 absolute/relative for normalized matrices); do not arbitrarily select part of a near-degenerate eigenvalue block. Primary policy drops the entire crossing block (possibly leaving zero useful modes) and pads to K; log the event. An alternative is to retain whole blocks with variable width, but that is a distinct policy. Eigenvector signs and rotations within a tied eigenspace are not unique; compare row-pair distances, projectors or partitions instead of raw eigenvector equality. Test permutation equivariance including repeated eigenvalues and small M.

### 9.2 Informative-feature checks

If active U has negligible centered variance, no retained modes or nonfinite values, mark degenerate. Exact all-equal off-diagonal affinity is not meaningful geometric separation; optionally detect near-uniform off-diagonal matrices under a documented tolerance; for primary implementation test exact uniform and zero graphs. Return zero block and semantic fallback rather than normalize numerical noise. If a true matrix is merely weakly informative, report dispersion and do not silently discard it on a GT-dependent criterion.

### 9.3 Spectral pseudocode

```python
# On active R only (after symmetric degree normalization)
lam, vec = torch.linalg.eigh(A_norm.double())
idx = select_positive_descending_modes(lam, K, tie_tol, eig_tol)
U_r = vec[:, idx] * lam[idx].sqrt()[None, :]
U_r = U_r - U_r.mean(dim=0, keepdim=True)
U = zeros((M, K), dtype=U_r.dtype)
U[R, :len(idx)] = U_r
# guard no modes / negligible dispersion before scale normalization
```

This is pseudocode, not a complete implementation. Handle R=0/1 before solver, check decomposition residual, and make tests device-independent.

## 10. Fuse semantic and consistency features, then cluster

### 10.1 Preserve parent's semantic representation

Let F be exactly the feature matrix passed to the parent's MeanShift (including its original normalization policy; raw embeddings if that is what the saved protocol uses). Do not normalize F differently in E2. Type head and parameter head unchanged. Feature fusion is nontrainable postprocessing, not E1's residual MLP.

### 10.2 Relative feature scaling

F and U have different dimensionalities and distance scales. For primary E2 use a transparent object-level, label-free RMS-distance scale. For a matrix X over active nodes R:

$$s(X_R)=\sqrt{\frac{1}{J_R(J_R-1)}\sum_{i\ne j\in R}\|X_i-X_j\|^2}.$$

Can compute from centered sum of squares: `s² = 2*sum(||X_i-mean(X)||²)/(J_R-1)`, no dense pairwise allocation. Let `s_F=s(F_R)`, `s_U=s(U_R)`. If both are finite and above a small declared tolerance, set `G=U*(s_F/s_U)` for all M rows (inactive rows are zero). If s_U is negligible, geometry is degenerate; fallback F. If s_F is negligible, use a predeclared nonzero reference scale estimated on training or a fixed scale 1.0; log it, do not suppress genuine geometry because F is constant. Do not fit this scale from labels or test statistics across objects. This normalization is per-object and label-independent (not a learned scaler replacing E1's training-fit scaler).

Primary combined feature:

$$\boxed{H_{E2}=[F,\ \beta G]}.$$

Beta controls relative distance contribution, since `||H_i-H_j||² = ||F_i-F_j||² + beta²||G_i-G_j||²`. With beta=0, cluster F directly to guarantee parent parity. Start with beta grid {0.25,0.5,1.0,2.0}; add beta=0 as exact control. Fixed semantic weight 1.0. No new entropy weighting until E2-10.

### 10.3 E2-04 geometry-only diagnostic

Where geometry is informative, cluster G alone using its own validation-selected global bandwidth; inactive rows stay zero under the same fill rule. Report this as **geometry-only with object-level semantic fallback**, not strictly geometry-only on all objects. If no geometry is usable, cluster F with the parent's saved bandwidth; record fallback object count and metrics for fully supported objects separately. This fallback is necessary to produce predictions for all objects. Do not feed GT instance count into clustering. For partially supported objects the zero block may merge unsupported nodes; report that limitation rather than hiding it. Optional strict geometry-only scoring on a predeclared fully supported validation subset is a diagnostic only.

### 10.4 MeanShift and point expansion

Use exactly the existing clustering implementation, library/version, normalization convention and tie policy where applicable (historical E0 uses sklearn MeanShift, `bin_seeding=False`). No post-fusion L2 normalization unless separately registered. Use a global bandwidth per experiment/config, not GT- or object-specific optimum. M=1 or all-equal features: one cluster. Use stable ordering and record determinism tolerances. Expand instance and raw type IDs:

```python
sp_inst = cluster(H, bandwidth=selected_bw)
sp_type = frozen_type_logits.argmax(-1)
point_inst = sp_inst[point2sp]
point_type = sp_type[point2sp]
```

For primary fallback due to degenerate geometry, F uses the experiment's selected global bandwidth; at beta=0 and parent's saved bandwidth it must exactly match the parent. Additionally report a fixed-parent-bandwidth comparison. E2-04 uses the explicit diagnostic fallback described above. No changes to type predictions from affinity or cluster voting in the primary study.

## 11. Validation protocol and experiment execution

### 11.1 Freeze the selection budget before the pilot

E2 has no epochs or optimizer. Its tunable quantities are the Gaussian scale, spectral dimension, relative consistency weight and MeanShift bandwidth. The parent network and its prediction cache are held fixed. Record a predeclared selection protocol in `configs/e2/selection_protocol.yaml` and copy it to every run. Do not select any of these quantities on test.

1. Reuse the parent's frozen validation selection subset if it exists. Historical E0-01 used 100 selection objects and a separate confirmation on all 3,999 validation objects; verify actual E1 practice. If no subset exists, freeze a deterministic representative subset from validation before any sweep, with object IDs and hash. Include diverse graph sizes and predicted analytic/spline coverage; use no test data.
2. In E2-00, measure predicted self-residuals (physical distance) and cross-candidate residual quantiles on a fixed training-only calibration sample. Inspect scales and report units. Define a positive common reference sigma `s0` before seeing validation scores; a reasonable starting rule is the median finite positive self-RMS over valid analytic nodes, with a predeclared positive floor in the parent's coordinate units, e.g. 1e-4 if coordinates are unit-scale. If there are no usable values, set a documented fixed scale based on known normalization. This is a starting heuristic, not a physical noise estimate. Use the same `s0` for centroid, mean affinity and RMS variants.
3. Primary candidate grid: sigma in `{0.25, 0.5, 1, 2, 4} * s0`; K in `{4, 8, 10}`; beta in `{0.25, 0.5, 1, 2}`; bandwidth in `{0.3, 0.5, 0.7, 0.85, 1.0, 1.3}` plus the parent's exact saved bandwidth. Deduplicate and sort bandwidths. If the parent's embedding uses another scale, declare a grid derived from its saved protocol before tuning. E2-08 maps tau to sigma squared for the initial equal-budget grid. E2-04 has no beta and must select its own bandwidth.
4. A full grid can be costly (up to 420 settings per method). Use a reproducible staged search if needed: stage A fixes K=8, beta=1 and parent bandwidth while sweeping sigma; stage B takes the best two scales and sweeps K, beta and bandwidth; stage C evaluates the leading three settings on the full validation split for final selection. Apply identical rules and candidate budgets to E2-01/02/03/08; log all trials. Do not opportunistically extend a grid only for a promising method. Record if an optimum hits a boundary; any predeclared follow-up grid expansion applies equally to matched variants and happens on validation only.
5. Cache distances or aggregate affinities and spectral features where possible across bandwidth/weight sweeps. Never recompute the network per hyperparameter trial. Verify sampled or approximate distances are not substituted for the exact run.
6. Select by the parent's full-point mean object instance mIoU; for numerical ties within a declared tolerance use smaller beta, smaller K, sigma closest to `s0`, bandwidth closest to parent bandwidth, then lexical config ID. For E2-04 skip inapplicable keys. Save the complete sweep, selection rule and exact resolved values. Do not choose per-object optimal sigma/bandwidth using labels.
7. For E2-01/02/03 report both independently selected configurations and a **shared operating point**: take the validation-selected E2-02 settings and run the alternatives with those settings (including the same valid-candidate/active-node policy). Report actual active masks if degree pruning differs; additionally compare on their common active set in a diagnostic, not as the primary score. Also include fixed-parent-bandwidth and beta=0 controls. The retuned F-only reference gets the same bandwidth grid and validation selection split.
8. Freeze the final list of configurations, checkpoint/cache digests, code SHA, dependency versions and test manifest before unlocking held-out evaluation. Evaluate the selected deployable variants once, with no test-driven revisions. The oracle is validation-only by default. If a methodological error is found after test, document it as such and do not describe the rerun as independent confirmation.

**Gate:** parent parity, all trial metadata, reproducible best validation settings and a locked evaluation config must exist before testing. Compare methods with identical object IDs; a fallback is a result, not a reason to exclude an object.

### 11.2 Required execution stages

| Stage | Work | Pass condition |
|---|---|---|
| A | Repository audit, parent selection, replay | Reference lock, saved score replay and clear compatibility with E1 |
| B | E2-00 prediction cache + geometry audit | Complete frozen validation records; valid distance and mapping contracts |
| C | Synthetic kernels, affinity, spectral and fusion | Unit tests and small actual-object diagnostic heatmaps; beta=0 parity |
| D | E2-01/02 pilot, E2-03/04/05 | Shared and tuned comparisons; fallback and coverage reported |
| E | E2-06/07/08 | Efficiency/equivalence/kernel analysis; no silent approximation |
| F | Optional E2-09/10 | Separate validation approval and diagnostics; no test tuning |
| G | Final lock, held-out scoring and E3 handoff | Reproducible metrics, saved settings, report and artifacts |

Use a small fixed set (e.g. 10–20 validation CAD objects) for development and smoke tests, not for estimating generalization. Include objects with one node, very few valid analytic candidates, curved surfaces, spline-heavy cases, close parallel planes and mixed/impure superpoints. Do not require improvement on every object or tune on the visually attractive examples.

## 12. Individual experiment extensions

### E2-04 — Consistency-only

Implement the explicit G-only policy in §10.3. Reuse exactly the E2-02 matrix, eigensolver, scale and chosen sigma/K for the controlled comparison; independently select a bandwidth on validation. Also report a paired fixed-bandwidth comparison where interpretable. Quantify all-supported, partially supported and fallback objects. A model that clusters geometry alone may merge spatially separate coplanar patches. Do not label its fallback result as pure geometry-only.

### E2-05 — Oracle analytic primitive diagnostic

Use the existing target-building policy to obtain GT majority-instance type and analytic parameters for eligible superpoints; do not construct affinities from GT instance identity itself. Maintain the same original points, F, partition and evaluation. Use the frozen E2-02 sigma/K/beta/bandwidth rather than selecting oracle-specific settings for the primary diagnostic. Produce two comparisons: (1) oracle versus predicted on all validation objects with transparent coverage differences, (2) both restricted to the same candidate set (intersection of valid predicted and valid oracle candidates) and otherwise identical settings. Mark the latter diagnostic with its changed availability policy. Optionally add separate oracle-type-only and oracle-parameters-only probes, but only substitute a parameter slice when type/layout compatibility is known; label them as subvariants. The oracle is not a deployable method, not a formal upper bound on mIoU, not eligible to select the E3 method, and must never leak GT into the production cache or decoder. Store oracle results under a separate namespace and require an explicit oracle flag; default test CLI refuses oracle mode. Explain whether observed differences likely reflect parameter quality, type quality or coverage.

### E2-06 — Deterministic member sampling

Replace full member-point sets with at most S in `{8,16,32}` per superpoint; if size <= S, keep every member. Select without replacement from stable original row IDs using a stable seeded hash of object ID, superpoint ID and row index (not Python's process-randomized hash). Store selection policy/seed and sampled indices or reproducible hash. Select once per object, not once per candidate. Mean affinity uses the sample count as denominator, not original SP size. Uniform member sampling estimates the all-member mean affinity without bias before nonlinear spectral processing; it does not guarantee unbiased embeddings or segmentation. Compare at the exact E2-02 hyperparameters first, then optional equal-budget validation retuning. Report absolute affinity error, spectral pairwise-distance error, partition agreement, full-point mIoU change, time and memory. Select an efficiency variant only using validation accuracy/cost trade-off (predeclare allowable degradation if the user approves). No change to network nodes or final point coverage.

### E2-07 — Plane-moment RMS optimization

For E2-03 only, exploit the exact identity for a plane with unit normal n and offset d:

$$\frac1{|S_i|}\sum_{p\in S_i}(n^\top p-d)^2=(n^\top c_i-d)^2+n^\top\Sigma_i n.$$

Use the population covariance with divisor |S_i| in the same original coordinate frame. Store or recompute the full 3×3 covariance, not merely its eigenvalues/PCA ratios. E1 eigenvalues alone cannot recover the normal-direction term. Use `einsum`/batched quadratic forms and clamp only tiny negative roundoff. For non-plane candidates keep exact member RMS. Do not claim this formula computes E2-02's average Gaussian affinity: generally `mean(exp(-q/...)) != exp(-mean(q)/...)`. With E2-03's locked settings, assert matrix equality within numerical tolerance on synthetic and real fixtures, then check spectral distances/partitions and report runtime. This is an optimization, not a separate learning method; if results differ materially, investigate precision, covariance convention, masks or clustering tie sensitivity.

### E2-08 — Legacy kernel sensitivity

Use E2-02 member sets, candidate policy, graph, eigensolver and fusion. Change only kernel from `exp(-q/(2*sigma**2))` to `exp(-q*q/(2*tau**2))`. At matched settings set `tau=sigma**2` so both reach exp(-0.5) at physical distance sigma. Then compare validation-optimized settings under the same budget. Report saturation, active coverage and accuracy. Do not compare numerical sigma and tau as if they have the same units. This is not a reproduction of the whole original HPNet spectral pipeline.

### E2-09 — Optional B-spline candidate-patch fitting

**Problem:** the 22D analytic regression head cannot represent a B-spline surface. E2-01–08 use analytic candidates and semantic fallback for unsupported nodes. Do not pass B-spline centroids to the analytic parameter decoder.

1. Inspect upstream/local `FittingModule`, open/closed SplineNet weights, architecture, expected point count, normalization, sampling, minimum support and device dependencies. Pin the pretrained weights/checksum. Confirm licensing and available files. If unavailable, mark E2-09 blocked; do not fabricate results or use GT surface geometry as a replacement.
2. Generate provisional instance clusters by the **locked parent semantic-only** MeanShift (not GT). Within each cluster, partition predicted spline nodes into open/closed groups according to the verified raw-to-geometry type map. Treat each `(candidate_cluster_id, spline_type)` group as a potential spline patch; analytic nodes are not used in that spline fit in the primary extension. Never group all objects together. A cluster with mixed types may be a failure mode; report it.
3. Gather the original points belonging to those nodes using `point2sp`, including impure members without GT filtering. Use deterministic resampling to the documented fitter input size when supported; if insufficient unique points or geometric rank, mark unsupported rather than hallucinating a fit. Check minimum **original point** support and model-specific requirements, not the original 30-superpoint group threshold. Fix support and sampling policies on validation. Pin open/closed fitter and surface sampling resolution. Disable optional deformation optimization initially unless it is required and tested; record any fitting gradients as per-object inference operations, never update pretrained weights.
4. Fit one surface per candidate group, assign that same surface to each spline node in that group as its primitive prediction. Keep analytic node predictions unchanged. Use nearest sampled-surface distance squared, computed in chunks or with a verified KD-tree. Restore original object coordinate frame after fitter standardization. Compute mean point affinities for each candidate surface, reuse duplicated columns where possible, and fill the corresponding node columns consistently. Deduplicate computation, not output node IDs.
5. Apply the same validity/active graph construction and spectral policy as analytic E2-02. Failed fits remain unsupported with explicit reason codes; no object removal. Avoid `except: pass`; report all known failures and propagate unexpected errors. Validate sphere-like/plane-like spline fixtures where possible, open/closed path shape checks, coordinate recovery, source-point counts and finite distances. No GT memberships or fitted GT surfaces outside E2-05.
6. Compare against E2-02 with fixed settings first, then separately validation-tune if authorized. Report fit success, original-point and node coverage, spline-specific IoU, effect on analytic objects, total runtime and cost attributable to SplineNet. Initial semantic clusters can be wrong and spline fits can reinforce wrong clusters; a successful fit is not proof of correct instance segmentation. No iterative refitting in E2-09; consider it a new experiment if later desired.

**Gate:** successful synthetic/real fitting smoke test, pinned weights, full no-leakage check, and explicit failure/coverage accounting. Analytic E2 may be completed and handed off without this extension.

### E2-10 — Optional entropy-based fusion

Only after fixed-weight E2 is complete. Inspect the upstream entropy routine and document its normalization (featurewise pair differences, average distance calibration, binary entropy), base offsets and zero-variance handling. Rewrite for arbitrary M, using chunks or the small M×M distance matrix; never hardcode 7×1000 blocks. Exclude constant channels safely, handle M<2 and zero mean distance with an explicit degenerate policy. If reproducing entropy, use `s_ij=exp(-alpha*d_ij)` where alpha makes similarity 0.5 at mean pair distance; use stable `xlogy` or clamping, state whether diagonals are counted (upstream counts them), report entropy in natural-log units. Compute on the actual semantic and consistency representations with declared support mask (use same active rows for both where feasible). Proposed weights `w_F=max(0,c_F-H_F)`, `w_G=max(0,c_G-H_G)` with offsets initialized to upstream 1.70 and 1.10, then validation-selected if justified; normalize by w_F when positive so semantic scale remains comparable, otherwise fall back to the fixed-weight policy. Clamp beta to a declared validation-fixed maximum, e.g. 4, to avoid unstable ratios. This is a modified HPNet-inspired policy, not exact upstream weighting. Do not fit on GT or use test statistics across objects. Compare fixed fusion with identical affinity/spectral settings and an equal bandwidth search; report per-object weights, fallbacks and correlations with coverage. If entropy degeneracy makes it unreliable, retain fixed fusion for E3.

## 13. Evaluation and scientific reporting

### 13.1 Preserve E0/E1 evaluator

Use the exact completed parent's full-original-point evaluation code. Historically: rectangular Hungarian assignment maximizing total IoU, unmatched GT instances scored zero, negative GT masked before intersections/unions, equal-object mean mIoU; known-type point accuracy measured from raw type predictions. Confirm actual definitions rather than silently implementing a different evaluator. If a legacy HPNet metric is reported, name it separately and do not compare incompatible denominators or label mappings. Never call partition accuracy ceiling an instance-IoU ceiling.

Report full validation and locked held-out (deployable methods only), with coverage and denominator for every metric. Join all runs by split, object ID and original GT instance ID. Keep predicted cluster IDs local; compare partitions modulo label permutation. Use identical input cloud and GT, including small instances. Primary outputs:

| Metric | Why |
|---|---|
| Mean object matched instance mIoU | Primary target, paired parent comparison |
| Raw point-type accuracy | Must be unchanged for a frozen checkpoint on same objects; regression sentinel |
| Cluster-dependent type score (if existing) | May change because predicted clusters change; define separately |
| Per-type instance IoU and recall | Identify gains/losses on planes, spheres, cylinders, cones, open/closed splines |
| Instance recall at IoU >= 0.5 by SP support (1, 2, 3–5, >5) | Preserve historical support definition, report counts |
| Predicted vs GT cluster count and split/merge diagnostics | Identify over/undersegmentation |
| Partition accuracy ceiling | Unchanged representation limit |
| Analytic valid/active/unsupported nodes and point coverage | Distinguish algorithm effect from available geometry |
| Semantic fallback count and reasons | Prevent hidden selection bias |
| Affinity saturation, degree distribution, retained spectral rank | Diagnose kernel and spectral behavior |
| Forward / affinity / eigensolver / clustering / expansion / end-to-end time | Locate actual cost, compare to parent |
| Peak GPU allocated memory and CPU RSS if feasible | Efficiency, not inferred from matrix size |

Report mIoU in percent and paired differences in **percentage points**. Show per-object delta distribution and win/tie/loss counts; for uncertainty, optional paired object bootstrap with fixed seed and 2,000 replicates (resample objects with replacement and recompute paired mean difference; percentile 95% interval). This measures evaluation-object sampling uncertainty, not training-seed variability. If several completed E1 seeds exist, repeat E2 on each frozen seed with the same protocol and report mean ± standard deviation; otherwise explicitly label single-checkpoint/single-seed scope. No additional E1 training required for primary E2.

### 13.2 Diagnostic breakdowns and plots

- Compare predicted self-residual and member-to-primitive residual distributions by predicted type; on labeled validation separately report GT-type-aligned surface residuals and analytic parameter validity. Parameter MSE is not always physically meaningful due to plane sign and axis-point ambiguity; prefer point-to-surface residuals as an additional diagnostic. Do not use GT to filter production candidates.
- Plot affinity heatmaps with identical node order and scale for centroid vs member vs RMS. Reorder by GT instance only for visualization and clearly label that; never feed this ordering or GT into the method. Include normalized adjacency and eigenvalue plots, plus pairwise distances in F vs G. Visualize true geometry with high-affinity false positives (separate coplanar or coaxial patches) and low-affinity false negatives.
- Stratify by fixed parent SP counts, purity, GT primitive support, predicted analytic coverage and shape type. Define bins before seeing results; report denominators. Purity and GT only used after prediction for analysis. Track analytic-only and spline-heavy subsets but never substitute them for all-object primary scores.
- Export matched full-point predictions for at least five biggest paired gains, five biggest losses, five representative unchanged objects and the fixed smoke fixtures. Include parent, centroid, member, original GT, superpoint partition and actual node counts; save object IDs. Inspect whether improvements come from merging oversegmented same-surface parts or worsening separate patches.
- Distinguish correctness of geometric compatibility from correctness of clustering. A high oracle affinity does not imply a same-instance label. If E2-05 is strong but predicted E2 is weak, parameter/type prediction quality is a plausible bottleneck; if both weak, inspect affinity, partition, trimmed surface ambiguity and fusion.

### 13.3 Runtime protocol

Use same machine/GPU and software for parent and E2. Synchronize CUDA before and after measured GPU work, use warm-up and fixed measurement boundaries. Report median and mean per-object time and dispersion (e.g. p95), graph size and total split wall time. Time frozen forward separately from cache reads, affinity/geometry, spectral, fusion, MeanShift and output expansion; report end-to-end with and without disk I/O, and separately with/without preprocessing if measured. Cached sweep runtime is not deployment inference runtime; report both. Optional spline fitting includes fit and surface queries. Track allocated GPU peak per object by resetting peak stats, CPU RSS where available and cache sizes. Avoid theoretical speedup claims based solely on `N*M` versus `N*N`: full network, spline fitting and eigen/cluster costs differ.

### 13.4 Results template (fill with actual outputs only)

| ID | Parent checkpoint | Sigma/tau | K | Beta | BW | Full val mIoU (%) | Test mIoU (%) | Delta vs parent (pp) | Type acc (%) | Active point coverage (%) | End-to-end ms | Peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REF-PARENT-LOCKED | TBD | — | — | 0 | TBD | TBD | TBD | — | TBD | — | TBD | TBD |
| REF-PARENT-RETUNED | same | — | — | 0 | TBD | TBD | TBD | TBD | TBD | — | TBD | TBD |
| E2-01 | same | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| E2-02 | same | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| E2-03 | same | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| E2-04 | same | TBD | TBD | — | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| E2-05 (oracle) | same | locked | locked | locked | locked | TBD | NOT RUN | diagnostic | TBD | TBD | TBD | TBD |
| E2-06/07/08/09/10 | same | fill separately | TBD | TBD | TBD | TBD | TBD/NOT RUN | TBD | TBD | TBD | TBD | TBD |

## 14. Repository implementation and configuration

### 14.1 Proposed paths (audit and adapt, do not overwrite existing working modules)

```text
HPNet_GIA/
  configs/e2/
    reference_lock.yaml                  # points to resolved reference_lock.json
    selection_protocol.yaml
    e2_00_prediction_geometry_audit.yaml
    e2_01_centroid_consistency.yaml
    e2_02_member_mean_affinity.yaml
    e2_03_member_rms_residual.yaml
    e2_04_consistency_only.yaml
    e2_05_oracle_analytic.yaml
    e2_06_member_sampled.yaml
    e2_07_plane_moment_rms.yaml
    e2_08_legacy_kernel.yaml
    e2_09_bspline_candidate_fit.yaml
    e2_10_entropy_fusion.yaml
  utils/
    sp_primitive_geometry.py             # type mapping, decoding, residuals
    sp_geometric_consistency.py          # aggregation, masks and affinity
    sp_spectral.py                       # normalize, eigh, padding, degeneracy
    sp_hybrid_features.py                # distance scale, fixed / optional entropy fusion
    sp_spline_candidates.py              # optional
  scripts/
    sp_e2_data.py                        # wrap existing E1 input/cache + original members
    cache_sp_e2_predictions.py
    audit_sp_e2_geometry.py
    evaluate_sp_e2.py                    # shared parent clustering and metrics
    sweep_sp_e2.py
    compare_sp_e2.py
  tests/
    test_sp_primitive_geometry.py
    test_sp_geometric_consistency.py
    test_sp_spectral.py
    test_sp_hybrid_features.py
    test_sp_e2_cache.py
    test_sp_e2_integration.py
  run_e2.sh
  docs/E2_Implementation_Report.md
  EXPERIMENTS.md
```

Reuse the actual E1 data/model loader, saved-scaler/feature-mask handling, metric implementation and MeanShift function. Do not fork metric logic or duplicate the E1 neural model. Keep `postprocess()` independent of the model forward and allow testing with synthetic cached arrays without CUDA/checkpoint. Proposed names are not claims about existing files.

### 14.2 Example E2-02 YAML (proposal; resolve before running)

```yaml
experiment_id: E2-02
run_prefix: e2_02_member_mean_affinity
reference_lock: results/e2/reference_lock.json
mode: inference_only
geometry:
  candidate_source: predicted
  types: [plane, sphere, cylinder, cone]
  decoder_version: v1_verified_local_layout
  aggregation: mean_affinity
  residual: squared_physical_distance
  kernel: gaussian_squared_distance
  sigma: null                # select on validation; missing value fails locked eval
  sample_members: null       # all original points
  invalid_candidate_policy: exclude_from_induced_graph
  candidate_chunk: 32
  point_chunk: 2048
  dtype: float64             # benchmark other precision separately
spectral:
  normalization: symmetric_degree
  self_loops: false
  degree_tol: 1.0e-12
  solver: eigh
  eigenvalue_tol: 1.0e-8
  tie_tol: 1.0e-7
  eigenvector_weight: sqrt_positive_eigenvalue
  center_active_rows: true
  row_normalize: false
  inactive_fill: zero_after_centering
  K: null                   # select on validation
fusion:
  semantic: parent_exact
  scaling: active_pairwise_rms
  beta: null                # select on validation
  entropy: false
clustering:
  method: parent_mean_shift
  bandwidth: null           # select on validation
  fallback: semantic_at_selected_bandwidth
selection:
  protocol: configs/e2/selection_protocol.yaml
  metric: parent_full_point_mean_object_miou
  test_locked: true
```

The sweep script supplies candidate values. The standalone locked evaluator must refuse unresolved `null` values, incompatible references or digest changes. Use safe config parsing; write resolved immutable YAML and config checksum. E2-00 parity and beta=0 may bypass geometry values explicitly. E2-05 must require a distinct oracle flag and validation split. Optional experiment-specific keys must be validated rather than ignored.

### 14.3 Command interface and Slurm

Inspect the current L40S launcher patterns and Conda environment (`hpnet_l40s` historically), filesystem paths, Slurm partition/QoS and GPU availability. Keep CPU tests separate; cache generation normally uses one GPU, sweep/eigh can run on CPU or GPU as benchmarked. Request memory, CPUs and wall time based on smoke timing. Do not invent scheduler account/partition values. Create log directories before submission. The following are proposed interfaces for the agent to implement, verify and report with actual resolved paths:

```bash
bash run_e2.sh test
bash run_e2.sh audit --reference results/e2/reference_lock.json
bash run_e2.sh cache --split val --reference results/e2/reference_lock.json
bash run_e2.sh smoke --experiment E2-02
bash run_e2.sh sweep --experiment E2-01 --split val
bash run_e2.sh sweep --experiment E2-02 --split val
bash run_e2.sh sweep --experiment E2-03 --split val
bash run_e2.sh sweep --experiment E2-04 --split val
bash run_e2.sh evaluate --experiment E2-05 --split val --oracle
# After validation selection and user's approval of held-out evaluation:
bash run_e2.sh evaluate --config <locked-resolved-yaml> --split test
bash run_e2.sh compare --report <run-registry>
```

Replace `val` by the actual split naming only consistently. Test cache must not be used by the selection runner; ideally create it only after locking. No long jobs automatically submitted by a coding agent without approval. Use unique directories `results/e2/<run_prefix>/<parent_id>/seed_<seed>/<run-id>/`, logs `logs/e2/<run_prefix>/`. Never overwrite E0/E1 results. Record queued/running/completed/failed status and job IDs in tracker. Check launcher syntax (`bash -n`) and actual dry-run arguments before submitting.

## 15. Unit, integration and regression tests (mandatory)

| Test category | Cases and assertions |
|---|---|
| Geometry kernels | Exact on-surface plane/sphere/cylinder/cone, known distances off-surface, translated/rotated geometry with transformed parameters, cylinder axis-point ambiguity, plane sign/scale invariance, cone behind apex and theta units |
| Decoder | All analytic slices and mappings, invalid radius, zero/NaN axis, unsupported raw type, unknown cone convention; invalid unused slots do not disqualify an otherwise valid prediction |
| Kernel units | d=sigma yields exp(-1/2); d=2, sigma=1 distinguishes exp(-2) from legacy exp(-8); no accidental fourth power in primary |
| Aggregation | Single-member SP equals centroid for all three modes; planar exact patch; curved patch with off-surface centroid; unequal member counts; Jensen inequality mean affinity >= RMS Gaussian for same q/sigma; blockwise vs naive loop parity |
| Matrix | Directed W is intentionally asymmetric; A symmetric, finite, nonnegative, zero diagonal, correct row IDs, invalid/unsupported excluded, no fabricated epsilon edges; handle isolated/all-zero graphs |
| Spectrum | M=1,2,5,20,100; disconnected blocks, tied eigenvalues at cutoff, negative eigenvalues, uniform affinity, all-invalid; verify eigenpair residual and pairwise distances under permutation, not sign-specific vectors |
| Fusion | beta=0 produces exact F and parent labels; degenerate G falls back; constant F policy; inactive rows stay zero; scale formula matches brute-force pairwise RMS; no accidental final normalization |
| Mapping | Permuting nodes and remapping point2sp preserves full-point output partitions up to tie tolerance; point order and counts unchanged; `bincount` matches sp_size |
| Frozen model | checkpoint hash and state unchanged, repeated evaluation deterministic within tolerance, correct eval mode and feature mask/scaler; raw point-type predictions and baseline metrics unchanged |
| Cache | stale checkpoint/scaler/source/manifests/feature schema rejected, missing row fails preflight, atomic write and resume, deterministic member order, cached vs uncached parity |
| No GT leakage | With identical model output and original XYZ/membership, perturb GT labels/params/purity; production W/A/G/H/cluster unchanged; oracle isolated and default test rejects oracle flag |
| Efficiency | E2-06 samples all small SPs exactly; deterministic sample; E2-07 plane moments equal explicit RMS; no production full N×N allocation |
| Evaluator | reuse existing E0/E1 metric regressions; full original point expansion; unmatched GT, negative IDs, empty GT, all unsupported geometry handled; identical evaluated IDs |
| Optional spline | open/closed routing, fixed pretrained digest, deterministic sampling, coordinate recovery, valid q, fit-failure fallback; zero GT inputs |
| Optional entropy | constant dimensions, M=1/2, all equal features, finite weights, no zero denominator, explicit fallback |

In synthetic tests use float64 and strict tolerances (e.g. 1e-9 for simple formulas, 1e-6 for normalized matrix); record production tolerances based on dtype. Test duplicate coordinates and one-node objects. For `W_mean >= W_rms` compare only identical member sets, same candidate and sigma. Build a compact end-to-end fixture with two displaced parallel planes plus a spline/unsupported node. Confirm same-plane affinity is high and displaced-plane affinity decreases with separation. Include a second case of two disjoint coplanar patches to demonstrate the geometry-only limitation, not an expectation that E2 must separate them. Unit tests should never depend on full ABCParts or Slurm.

**Acceptance:** all applicable tests pass, legacy E0/E1 replay passes, and smoke artifacts include matrix heatmaps, candidate validity and full-point predictions. Record commands, pass/fail counts and skipped reasons. Do not mark an unexecuted GPU check as passed.

## 16. Artifact contract and E3 handoff

Each run stores: resolved config/hash; reference lock/checkpoint/cache/scaler digests; code SHA and dirty-state patch/provenance; environment versions; input/manifest hashes; selected validation settings and sweep scores; per-object and per-instance metrics; predicted cluster counts; coverage and fallback reason codes; stage timing/memory; representative predictions, heatmaps and eigenvalue diagnostics; command and Slurm logs. Keep a machine-readable run registry and concise Markdown report. Cache all-object predictions and aggregate metadata; save dense matrices only for selected debug objects unless storage budget supports more. A cached affinity from a different sigma or decoder version is not interchangeable.

Required final handoff `results/e2/E2_HANDOFF.json` plus `docs/E2_Implementation_Report.md`:

- selected deployable E2 ID and validation-based rationale (or explicit decision to retain F-only parent if all variants fail to help);
- frozen E1 reference checkpoint, input schema/scaler, prediction cache, primitive decoder and type mapping;
- selected residual/kernel, sigma/tau, matrix masks/normalization, K, spectral/scaling policy, beta and bandwidth; exact code/config hashes;
- canonical API to produce F, consistency descriptor G, supported/active mask, node order, fallback reason and timing for a single CAD object;
- full-validation and held-out comparisons, test lock provenance, per-type/spline support, known weaknesses and runtime;
- any incomplete optional work and reproducible commands.

For E3 we will add an independent boundary-aware smoothness descriptor `Us` and test `[F, beta*G, gamma*Us]`. Preserve the parent and E2 settings and original member mapping so the contribution of E3 can be measured. Do not implement E3 or point-level boundary graphs in this patch. If E2 has low or negative gains, report that rather than requiring a positive result to proceed; an E3 semantic+smoothness control remains useful.

## 17. Ready-to-use prompts for coding agents

Use these sequentially, with this Markdown file attached to the coding agent's context and access to your actual repository. Each task must produce the handoff before the next task. Do not ask a single agent to modify the entire pipeline and launch all jobs at once.

### Agent Task A — Repository reconnaissance and reference freeze (read-only first)

> Read `HPNet_E2_Geometric_Consistency_Implementation_Spec.md` §§0–5, the E0/E1 plans, EXPERIMENTS.md and completed run reports. Inspect `git status`, current branch/SHA, actual model/data/cache/evaluator APIs and saved validation selections. Identify the defensible frozen E1 reference using validation only, with an E0 fallback only if justified. Verify type IDs, parameter head conventions (especially cone apex/axis), coordinate frame, split manifests, scaler and checkpoint digests. Compare actual code to upstream references and identify unresolved issues. Propose the exact additive file changes and validation protocol; do not edit or launch jobs until the user approves the implementation plan. Return `REFERENCE_DECISION.md` draft and a list of evidence, paths and blockers. Do not infer the best E1 ID or invent results.

### Agent Task B — E2-00 cache and geometric audit

> Implement §§2,5,6 and applicable tests using the approved reference. Load the frozen model exactly as E1 did, verify replay, export node-order-preserving prediction caches and member mappings, separate GT from production APIs, decode analytic candidates, validate parameter conventions and report residual/type/coverage distributions on approved calibration/validation subsets. Implement strict provenance checks, test cache parity and verify no model state change. Write the audit report, candidate failure reason counts and train-only sigma calibration. Run CPU tests and a small authorized smoke check. No full sweep or test scoring. Stop on unresolved parameter convention or reference parity errors and report the corrective path.

### Agent Task C — E2-01/02/03 core affinity, spectral and fusion

> Implement the primary residual kernels, centroid/mean member/RMS aggregation, induced valid graph, symmetric degree normalization, small-graph `eigh`, active centering/zero fill, RMS feature scaling and fixed-weight fusion from §§6–10. Implement synthetic tests in §15 including correct squared-residual units, permutation equivariance, unsupported nodes, repeated eigenvalues and beta=0 parity. Keep the parent semantic clustering path unchanged. Provide naive reference and chunked implementation comparison, representative real-object diagnostic matrices and exact module/API documentation. Do not add smoothness, retrain or use GT to construct production affinity.

### Agent Task D — Validation runner and primary experiments

> Integrate the shared evaluator, configuration registry and sweep/selection runner from §§11–14. Run small fixed validation smoke checks, then after approval execute E2-01, E2-02 and E2-03 under the common search budget and shared-settings comparison. Add E2-04 and validation-only E2-05 with explicit oracle isolation. Log all candidates, fallback/coverage, time and paired metrics. Reproduce the selected configurations and generate the plots. No held-out test before lock. Provide exact commands, run IDs and reproducibility evidence. Treat a negative improvement as a valid result; do not change unrelated parent settings to force gains.

### Agent Task E — Efficiency and legacy-kernel ablations

> Implement E2-06 deterministic sampled members, E2-07 exact plane-moment RMS, and E2-08 legacy fourth-power kernel as separate configurations. Verify equivalence/approximation against E2-02/E2-03 reference at locked settings; use validation-only retuning if predeclared. Report matrix error, spectral distances, partition agreement, mIoU, memory and runtime, with identical evaluated object IDs. Do not claim plane moments reproduce mean affinity. Do not overwrite or replace the primary exact E2-02 implementation. Record any variants not run.

### Agent Task F — Optional spline and entropy extensions

> Only with approval, inspect actual SplineNet dependencies and weights and implement E2-09 using provisional predicted patches and original member points as specified in §12. Never form candidate patches from GT. Handle open/closed types separately, record failed fits and compare coverage and accuracy on validation. Implement E2-10 separately if justified: arbitrary-size guarded entropy weighting with fixed-affinity comparison. Use the same reference and test lock. Report missing dependencies and defer an extension if it cannot be verified; do not block the analytic E2 handoff or silently approximate it.

### Agent Task G — Final selection, evaluation and E3 handoff

> Complete §13 and §16. Freeze the chosen deployable configuration(s) using validation only, store hashes and selection record, and request approval before held-out evaluation. Use the existing full-point metrics and paired IDs; report validation/test separately, raw type accuracy parity, coverage, primitive/support-bin breakdown, timing, uncertainty and failure cases. Keep oracle out of deployable ranking. Produce E2_HANDOFF.json and E2_Implementation_Report.md with exact API, code paths, run commands, results, limitations and any NOT RUN checks. Preserve all prior E0/E1 runs and avoid adding E3 functionality yet.

## 18. Agent completion report template

```markdown
# E2 milestone [A–G] — [title]
- Status: PASS / PARTIAL / BLOCKED / NOT RUN
- Experiment IDs and run prefixes:
- Parent ID, checkpoint SHA256, selection and manifest hashes:
- Git branch, SHA, dirty-tree status:
- Files created / modified (with reason):
- Actual design decisions and deviations from specification:
- Commands executed, environment, Slurm job IDs:
- Tests (pass/fail/skipped; exact command and evidence):
- Results and artifacts (actual paths; distinguish validation/test/oracle):
- Reference replay and frozen-state check:
- GT leakage and mapping checks:
- Coverage, fallbacks and known limitations:
- Open issues or unexecuted work (NOT RUN + reason + command):
- Next recommended task; approvals needed:
```

## 19. Final checklist

- [ ] Parent chosen by validation only; checkpoint and protocol frozen.
- [ ] All original point rows aligned with point2sp and model output order.
- [ ] Analytic parameter layout verified, especially cone.
- [ ] Squared distance convention tested and legacy kernel separate.
- [ ] Exact F-only parent replay and beta=0 parity.
- [ ] E2-01 centroid and E2-02 full-member controlled comparison.
- [ ] E2-03 alternative aggregation and E2-04 geometry-only diagnostic.
- [ ] E2-05 oracle isolated, excluded from deployable ranking.
- [ ] Missing/invalid geometry fallback retains every object and point.
- [ ] E2-06/07/08 completed or explicitly deferred.
- [ ] Optional B-spline and entropy experiments documented, not silently enabled.
- [ ] Validation search and selected settings locked before test.
- [ ] Paired full-point metrics, per-type coverage, runtime and reproducibility report.
- [ ] E3 handoff includes frozen consistency module and chosen configuration.

**Scientific completion criterion:** E2 answers whether predicted primitive geometry supplies useful inter-superpoint information, whether original constituent positions improve on centroids, and whether the accuracy/coverage/cost trade-off justifies keeping the module for E3. No required positive mIoU gain. The most defensible conclusion comes from the same frozen parent, common-settings and equally tuned comparisons, explicit unsupported-node handling, and independent held-out evaluation.
