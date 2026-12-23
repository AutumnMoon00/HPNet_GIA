# HPNet-GIA — E3: Boundary-Aware Smoothness between Superpoints

**Version:** 1.0 · 2026-12-22  
**Status:** Proposed implementation specification for coding agents; no E3 runs executed  
**Project:** Primitive-instance segmentation on ABCParts with HPNet-style superpoint descriptors  
**Repository:** `HPNet_GIA` — extend the verified completed E2 implementation additively  
**Predecessors:** Supplied E0, E1 and E2 implementation specifications and their actual completed run artifacts.  
**Priority:** Time-constrained programme: one engineering audit and only two primary segmentation variants. **Zero new neural-network training runs.**

> **Research question:** Can local geometric continuity across superpoint boundaries improve full-point primitive-instance segmentation beyond the frozen HPNet-GIA E2 representation, and does actual boundary-normal agreement add useful information beyond knowing that two superpoints are spatial neighbours?

---

## 0. Instructions for coding agents (read first)

1. Read the supplied E0/E1/E2 specifications, the actual E2 handoff, repository config and run results. Inspect Git status, active branch, SHA and existing uncommitted changes. Do not assume E2-02 (or another specific ID) won or that the proposed E2 specification exactly matches the deployed code.
2. Keep the existing graph-cut superpoint partition, original point order, checkpoint, E0/E1 inputs/scaler, prediction outputs, E2 settings and full-point evaluator frozen. No new training, fine-tuning, graph-cut changes, new spline-fitting method, primitive-head repair, learned graph layers or point-level label refinement. If frozen E2 already includes per-object spline fitting, reuse its verified outputs or replay its exact existing process when its cache is missing.
3. Reuse existing verified prediction and E2 descriptor caches. Do not run network inference once per E3 variant or hyperparameter trial. If caching is missing, construct it once from the frozen checkpoint.
4. Production E3 uses only original XYZ, original normals, point-to-superpoint membership and frozen model/postprocessor outputs. Ground truth, purity, oracle types/parameters and instance counts are prohibited in production graph construction, affinity, feature scaling and clustering.
5. Implement the two variants with the **same graph, spectral transform, scaling, clustering and validation budget**. Only the edge-weight function differs. Do not introduce additional experimental branches or hyperparameter sweeps without approval.
6. Do not modify source HDF5 files, reset branches, overwrite results, push commits, or submit long Slurm jobs without user approval. Proposed branch: `exp-03`, if approved and available. Use additive modules, new configs, sidecar caches and unique run directories.
7. Run CPU synthetic tests, baseline replay and a small authorized smoke check before a dataset-wide run. Record incomplete work as NOT RUN, never as passed.
8. Keep held-out test data locked during method selection. Do not select parent/configuration using test results. Preserve every evaluated object and every original point, including isolated nodes and unsupported E2 primitive types.

### 0.1 Evidence and limits

The supplied E0/E1/E2 implementation specifications were read to prepare this plan. In particular, E2 §16 reserves an independent boundary-aware smoothness descriptor for E3 and proposes fusion of semantic, consistency and smoothness features. The latest private repository and completed E2 leaderboard/checkpoint were not inspected here. Milestone A must resolve these using actual run artifacts. Formulas, fixed constants, file paths and commands below are **proposed E3 design decisions**, not verified implementation details or reported experimental results. E3 is HPNet-inspired, not a claim of a bit-exact port of the original HPNet smoothness postprocessor.

## 1. Scope and scientific motivation

### 1.1 Progression

| Stage | What information is added? | Representation used for clustering | Network training? |
|---|---|---|---|
| E0 | One node per graph-cut superpoint | Learned semantic feature F | Yes |
| E1 | Internal geometry (PCA, normal variation, etc.) | Learned semantic feature F from selected model | Yes |
| E2 | Predicted primitive-to-superpoint geometric consistency | F + beta G (if retained by validation) | No |
| **E3** | **Local cross-superpoint adjacency and boundary normal agreement** | **Frozen E2 representation + gamma Us** | **No** |
| E4 | Explicit learned relationships (future) | To be decided | Outside this plan |

In E2, a superpoint can agree with a primitive even when the candidate patch is spatially distant: separate trimmed faces may belong to the same infinite underlying plane, sphere or cylinder. E3 provides a *local* relationship. When two superpoints genuinely neighbour each other, do their original point normals agree near the interface? E3 does not use only the two aggregated centroid normals; it uses actual point pairs crossing superpoint membership boundaries.

Example: two nearby superpoints on the same flat face should have consistent cross-boundary normals. Two neighbouring patches across a sharp edge should exhibit an angular discontinuity. A smooth curved surface can have substantially different superpoint mean normals despite similar normals at nearby interface points. The latter is why member-point evidence matters.

Local smoothness is not a proof of same primitive instance: tangentially touching faces, nearby parallel surfaces, sampling gaps and errors in the pre-existing partition can fool the method. A boundary-aware descriptor provides additional evidence, not a hard merge/split rule.

### 1.2 What changes and what stays fixed

**Changes:** build a local point-neighbour graph, keep cross-membership contacts, aggregate to an M-node weighted superpoint graph, derive an independent smoothness spectral descriptor Us, append it to the frozen clustering feature, and run the existing MeanShift postprocessor.

**Unchanged:** all network weights, backbone, feature scaler, inputs, learned outputs, E2 primitive decoder/affinity/consistency descriptor and its weights, superpoint membership, dataset splits, type predictions, metrics and point expansion. Only the small E3 postprocessing module and the explicitly selected global clustering bandwidth may differ.

### 1.3 Hypotheses

- **H3-A:** local adjacency itself provides useful spatial structure beyond the chosen frozen E2 reference.
- **H3-B:** weighting exactly those adjacency edges by actual cross-boundary normal agreement improves the descriptor relative to adjacency-only edges.
- **H3-C:** retaining boundaries through a separate spectral block improves instance segmentation enough to justify the extra processing cost, without reverting to N-by-N point affinity computation.

A negative result is scientifically valid. E3 cannot recover a true instance boundary lying inside a single indivisible superpoint.

## 2. Experiment registry (the entire mandatory programme)

Let `H_ref` be the exact deployed feature matrix passed to MeanShift by the selected E2 configuration, normally `[F, beta * G]`. If E2 did not justify a deployable geometry improvement, lock `H_ref = F` with the original selected E0/E1 reference. This fallback decision must be based on validation.

| ID | Permanent run prefix | Graph edge weights | Representation for clustering | Role |
|---|---|---|---|---|
| E3-00 | `e3_00_boundary_graph_audit` | None for replay; extract and inspect contacts | H_ref (unchanged) | Mandatory audit and smoke tests, no model training |
| **E3-01** | `e3_01_topology_smoothness` | 1 for every observed adjacent SP pair; 0 otherwise | [H_ref, gamma Us_topology] | **Essential topology-only control** |
| **E3-02** | `e3_02_boundary_normal_smoothness` | Mean Gaussian normal-angle similarity over actual cross-boundary contacts | [H_ref, gamma Us_boundary] | **Main E3 method** |

Non-experiment reference rows:
- `REF-E2-LOCKED`: exact E2 (or F-only fallback) at its saved bandwidth b0.
- `REF-E2-BW-CONTROL`: the same unmodified feature H_ref with the small bandwidth grid allowed to the E3 variants. This is a clustering-only control, not a new experiment or model. Reuse existing identical trial scores if available.

### 2.1 Required comparisons

| Contrast | What it establishes |
|---|---|
| E3-01 vs REF-E2-LOCKED / BW-CONTROL | Whether local graph topology alone is useful |
| E3-02 vs E3-01 | Whether **boundary normal information** adds value beyond adjacency, using the same contact graph and transform |
| E3-02 vs REF-E2-LOCKED / BW-CONTROL | Practical incremental value of boundary-aware E3 over the selected prior pipeline |

For the boundary contrast, retain matched operating-point results using identical gamma and bandwidth as well as independently selected configurations under equal budgets. If E2 was rejected, the two E3 variants already test semantic + smoothness; no separate F-only + smoothness experiment is necessary. If E2 was retained, the results address incremental benefit over E2, not a factorial isolation of consistency–smoothness interactions.

**Do not run** separate centroid-normal, kNN-size, angle-scale, graph-depth, curvature, distance/tangent penalty, contact-count weighting, multiscale, spectral-dimension, affinity-product, oracle, entropy, neural-edge or graph-learning ablations in this time-constrained E3. These can be considered later only if the main result warrants it. There are exactly two new segmentation methods to implement and benchmark.

## 3. Freeze and replay the E2 reference (milestone A)

### 3.1 Reference selection

Inspect actual `E2_HANDOFF.json`, E2 reports, run registry, code, cached arrays and resolved configs. Select the completed non-oracle E2 decision according to the pre-existing validation protocol. If a method uses GT or a diagnostic oracle, it cannot be the deployable reference regardless of its score. If the E2 implementation or selection differs from the original E2 spec, inherit the **actual verified** non-oracle path, document the deviation and avoid reimplementing it.

If no E2 variant offers an established validation improvement, use the frozen semantic-only parent only after documenting the validation-based decision; if evidence is missing, ask the user to confirm the reference before long runs. Never invent a winning method, checkpoint or score.

Write `results/e3/reference_lock.json` with:
- actual parent ID / E2 ID, checkpoint path and SHA256, branch/commit and dirty status; model architecture, feature mask/scaler and code/config digests;
- original dataset paths, point/normal coordinate frame, mapping/schema and source revision; exact validation/test manifests and hashes; fixed validation selection subset;
- canonical API or verified cache returning F, H_ref (and G, beta, availability/fallback if applicable), raw type/parameter predictions and model node order;
- actual E2 decoder, kernel, spectral and fusion parameters, clustering implementation/version, **saved bandwidth b0**, type mapping, evaluator and saved metrics;
- validation-based reason for choosing the reference, environment, seed, cache provenance and replay tolerance.

### 3.2 Replay gate

On 10–20 fixed validation fixtures replay the exact reference with b0, using the same node order and dtype. Compare H_ref where available (or representation-equivalent distances if spectral eigenbases rotate), raw type predictions, full-point cluster partitions modulo label permutation and metrics with saved outputs. Ensure `gamma=0` bypasses E3 and calls exactly the same reference clustering path; it must reproduce labels and metrics at b0. Do not concatenate zeros if the existing path is sensitive to dtype or shape; bypass entirely.

If E2 uses an object-specific fallback, preserve its actual frozen feature construction and effective bandwidth policy. At gamma > 0, use the candidate global bandwidth only for objects with a usable Us; if Us cannot be built, call the reference feature at the candidate bandwidth using the same frozen fallback semantics. Document any method-specific exception in the reference lock and apply it identically to E3-01/02 and the bandwidth control. For gamma=0 at b0 the original behavior must be exact.

Stop on unresolved mismatch, changed features, ground-truth dependency, missing checkpoint or mapping incompatibility. No unrelated bug-fixing or retraining in E3 to improve the benchmark.

## 4. Data contract and cache (E3-00)

### 4.1 Logical inputs

One CAD object has N original points and M nonempty superpoints; both vary. Use the actual E0–E2 adapter and HDF5 field names.

| Field | Shape | Use |
|---|---|---|
| `points` | [N,3] | Original XYZ, in one consistent geometry frame |
| `normals` | [N,3] | Original aligned per-point normals, before SP averaging |
| `point2sp` | [N] integer | Contiguous node indices in exact model-output order |
| `sp_size` | [M] integer | Mapping validation, coverage |
| `sp_centroid`, `sp_normal` | [M,3] | Parent inputs / diagnostics only; not used for E3 contacts or angular affinity |
| `F` | [M,D] | Exact parent's semantic feature; no new normalization |
| `H_ref` | [M,D_ref] | Exact chosen reference clustering feature; possibly object-dependent width |
| `raw_types`, `param_pred` | [M,...] | Frozen predictions reused from E2; no E3 re-estimation |
| `gt_instance`, `gt_type` | Original aligned arrays | Evaluator / diagnostic-only, accessed **after** predictions |

Assert N,M >= 1, finite XYZ, valid indices and `bincount(point2sp, minlength=M) == sp_size`; verify the mapping digest and original-row order against the E2 cache. Preserve all N original points. Use original shape geometry, not an augmented/randomly sampled training cloud. If normalization transforms coordinates, apply the corresponding transform to normals or use the verified aligned original geometry frame; distances below are scale-adaptive but require compatible point geometry. Reject invalid XYZ or inconsistent membership as data-contract errors, rather than silently dropping points or changing the manifest. Invalid normals have an explicit policy in §6.

### 4.2 Boundary graph cache

Create an additive per-object sidecar file or use the actual E2 cache infrastructure, without altering dataset files. Recommended:

```text
data_cache/e3/boundary_v1/<source_partition_digest>/<split>/<object_id>.h5
  graph_schema_version, object_id, source_hash, xyz_hash, normals_hash, mapping_hash
  N, M, graph_config_hash, code_version, dtype
  edge_index           [2,E] int64       # unique SP pairs i < j, stable sorted order
  contact_count        [E] int64        # distinct undirected point pairs
  valid_contact_count  [E] int64
  mean_angle_rad       [E] float64      # NaN iff no valid normal pair; diagnostics only
  mean_smoothness      [E] float64      # finite in [0,1], neutral fallback = 1
  graph_audit          metadata
```

E = number of adjacent superpoint pairs. For debug fixtures only, retain point pair indices/distances/angles to visualize contacts. Do not store a dense N-by-N matrix. Most runs need just the aggregated sparse edge list. If writing HDF5, write temporary files atomically, maintain exact completed-ID manifests and reject stale/partial entries. A cache constructed with another k, distance gate, normal convention, angle scale or source geometry cannot be reused without explicit schema/config verification.

Cache F/H_ref using the verified E2 cache; independently cache the two small spectral blocks (or compute both once per object in RAM before all MeanShift trials). Cache keys include graph digest, reference F hash, transform parameters and dtype. Do not regenerate E1 geometric features or E2 primitives during E3 sweeps.

## 5. Local boundary contact graph — one graph for both experiments

### 5.1 Construction rule (fixed; do not sweep)

Build a point k-nearest-neighbour graph in Euclidean XYZ using **all original points**, but keep only local cross-superpoint contacts. Use a KD-tree (e.g. the installed SciPy cKDTree or an equivalent verified spatial index); no full pairwise distance tensor. This is not centroid kNN and not nearest neighbour restricted only to a different superpoint. Searching across the whole cloud first avoids forcing disconnected superpoints to connect. Use one fixed rule, not an alternative graph-cut edge reuse experiment.

1. For N >= 2 let k = min(8, N-1); find k nearest distinct point rows for every point p, excluding itself by row ID, not by zero distance. For N=1 return no contacts. Use exact Euclidean queries and stable output ordering. Handle duplicate coordinates and ties deterministically for the frozen input order (document backend/version and row-ID tie convention; no nondeterministic seeds).
2. Let r_p be the median of strictly positive finite distances among those k neighbours. For a point with none, use the median of positive r values in the same object. If no such scale exists for the entire object, return no contacts and record `no_positive_local_scale`. Compute r before filtering cross-membership contacts. Do not fit scales using labels.
3. Form the undirected union of directed kNN edges, retaining one canonical pair p<q. Preserve valid zero-distance pairs when a positive local scale is available. Apply the proximity gate
   `||x_p - x_q|| <= 2 * min(r_p, r_q)`.
   This is a fixed local-spacing safeguard against long spurious connections; distance and r have the same XYZ units. It is not proof of physical surface contact.
4. Retain only pairs for which `point2sp[p] != point2sp[q]`. For each such point pair, map to its canonical superpoint pair (i,j), i<j.
5. Group contacts by (i,j) to obtain the set C_ij. If |C_ij| > 0, declare the two nodes adjacent. Count distinct point pairs exactly once; do not count both directions. The adjacency is symmetric and has zero diagonal.

No minimum support threshold in E3: one observed contact is sufficient, to avoid systematically removing tiny superpoints. Record one-contact edges and inspect their prevalence. Do not add artificial epsilon edges, connect isolated graph components using centroid distance, or weight edges by contact count/region size in the primary methods.

### 5.2 Pseudocode (illustrative, adapt to actual backend)

```python
neighbors, distances = query_nonself_point_knn(points, k=min(8, N-1))
r = finite_positive_neighbor_medians_with_object_fallback(distances)
if no_positive_scale(r):
    return empty_graph(reason="no_positive_local_scale")
pairs = canonical_unique_undirected_pairs(neighbors)  # p < q; exclude self
p, q = pairs.T
distance = rowwise_norm(points[p] - points[q])
keep = (distance <= 2 * minimum(r[p], r[q]))
keep &= (point2sp[p] != point2sp[q])
p, q = p[keep], q[keep]
i = minimum(point2sp[p], point2sp[q])
j = maximum(point2sp[p], point2sp[q])
# Compute angle weights for each (p,q); aggregate under sorted (i,j).
```

For N=1 or no pairs, take the appropriate early return before indexing. Bound the raw directed edge buffer by N*k. Typical time is dominated by spatial indexing/query and grouping; report actual observed time and memory, not guaranteed KD-tree worst-case complexity. A point graph here is only a sparse geometric preprocessing operation; there is still one network node and one final label per superpoint.

## 6. Edge affinities — the only experimental difference

### 6.1 E3-01 topology-only control

For i != j:

`A_top[i,j] = 1` if C_ij is nonempty, otherwise 0. Set diagonal to zero. This uses the information that regions have nearby point contacts, but no information about their normal directions. It controls for the local graph and its spectral representation.

### 6.2 E3-02 boundary-aware normal affinity (main)

For every retained point contact (p,q), check that both normals are finite and have Euclidean norm > 1e-12. Normalize valid normals in float64. For valid pairs:

$$
\theta_{pq}=\arccos\left(\mathrm{clip}(|\hat n_p^\top\hat n_q|,0,1)\right) \in [0,\pi/2].
$$

Absolute dot product treats normals as unoriented axes, avoiding false discontinuities due to sign flips. This is a deliberate convention; it cannot distinguish antiparallel normal directions. Use **radians** internally. The fixed angular scale is sigma_theta = 20 degrees = pi/9 radians. No angle-scale tuning in E3.

$$
w_{pq}=\exp\left(-\frac{\theta_{pq}^2}{2\sigma_\theta^2}\right),\quad
A_{\mathrm{bnd},ij}=\frac{1}{|C^v_{ij}|}\sum_{(p,q)\in C^v_{ij}}w_{pq},
$$

where C^v_ij is the subset with valid normals. Average the individual affinities, not the angles or superpoint-mean normals. For an adjacent pair with **no** valid normal contact, assign weight 1 (exact topology-only fallback for that edge; record the reason). Otherwise ignore invalid normal contacts in that edge's mean but retain the original graph and report valid-contact fractions. A nonadjacent pair has zero affinity and the diagonal is zero. Mirror weights to make the matrix symmetric.

| Normal angle | Individual contact affinity | Interpretation |
|---:|---:|---|
| 0° | 1.000 | Aligned local surface normals |
| 20° | 0.607 | Moderate deviation |
| 45° | 0.080 | Strong deviation |
| 90° | 0.000040 | Strong discontinuity |

Contact-count normalization prevents a large densely sampled interface automatically producing a larger weight than a small one. It also makes even one contact influential; the audit records this limitation. Do not add an extra distance kernel, tangent-plane jump term, mean-normal term or learned weighting. The proximity gate already controls the contact set and is identical across both methods.

### 6.3 Important distinction from E2

E2 answers “Does the geometry of this superpoint fit that predicted primitive?” E3 answers “Do nearby original point normals remain compatible across this superpoint interface?” E3 does not use predicted primitive type or analytic parameters for affinity calculation. Consequently spline-type nodes and nodes with invalid E2 analytic candidates remain eligible for E3 if local contacts are available. This is broader potential *smoothness coverage*, not evidence of improved spline fitting or segmentation.

## 7. Spectral smoothness descriptor Us (fixed common transform)

Use the same single spectral transform for A_top and A_bnd. Preserve E2's already-computed G unchanged. A direct, small-graph, heat-kernel spectral embedding is proposed here to avoid an extra K/eigenvalue-cutoff grid and preserve absolute weak-versus-strong edge effects. It differs from E2's proposed symmetric degree-normalized positive-mode construction; this choice is shared by E3-01 and E3-02 and is not an extra experiment.

### 7.1 Active set and graph Laplacian

Let R be the nodes with at least one topology contact, J=|R|. Use R **from A_top for both methods**. Do not restrict to E2-valid analytic nodes. For J<2, no contacts or no informative finite graph block, return zero Us and record reference fallback. Isolated nodes are retained in the final features and evaluation, but excluded from this eigensolver.

On the common active topology graph, define the single normalization scale
`d_max = max_i sum_j A_top[i,j]` (>=1).
For either affinity A on R, define weighted degree d_i = sum_j A[i,j] and

$$
L=\frac{\operatorname{diag}(d)-A}{d_{\max}}.
$$

This is a nonnegative-weight, symmetric combinatorial graph Laplacian scaled by the maximum **topological** degree. Use the same d_max in both variants. The eigenvalues lie in [0,2] up to numerical tolerance. In contrast to normalizing each weighted graph by its own degrees, shrinking all boundary edges does not cancel from L. Do not add links to nonadjacent nodes. Diagonal of L is not an affinity self-loop.

### 7.2 Full heat spectral feature

With symmetric eigendecomposition L = Q diag(lambda) Q^T and fixed diffusion time t=2 (dimensionless):

$$
U_R=Q\,\operatorname{diag}\left(e^{-t\lambda_\ell/2}\right),\qquad U_RU_R^\top=e^{-tL}.
$$

Use all J modes, not a truncated arbitrary subset. This preserves invariance to eigenvector signs/rotations inside repeated eigenspaces and works with small or disconnected graphs. Center U_R columnwise over active rows and scatter into U of shape [M,J], with zeros for inactive nodes. No row L2 normalization. This is a variable-width per-object representation; MeanShift already operates on one object at a time. If current code requires fixed width, implement E3 clustering as a per-object caller rather than modifying the model API.

High-weight links tend to smooth relative coordinates; graph distance and alternative paths also affect spectral distances, so this is not a direct threshold-based boundary classifier. Weak links preserve local distinctions. For an isolated two-node active component with topology degree scale 1 and single edge weight w, the squared uncentered (or centered) row distance is `2*exp(-2*t*w)`, demonstrating the difference between weak and strong edges. The full heat representation can emphasize separation when all weights are very weak; the limited fusion weight and evaluation diagnose oversegmentation rather than claiming guaranteed improvement.

### 7.3 Scale relative to semantic features

Let s_F be the RMS pairwise Euclidean distance of exact parent semantic F restricted to R:

$$
s_F=\sqrt{\frac{2}{J-1}\sum_{i\in R}\lVert F_i-\bar F_R\rVert^2}.
$$

Use the same s_F for both E3 variants. If s_F is finite but negligible (<=1e-12 in float64), use fixed fallback 1.0 and log it. Reject nonfinite F through existing reference-validation checks.

Use `Us = U * s_F / sqrt(2)`. Before centering, the heat matrix spectral factor has operator norm <=1; thus any pairwise distance between active rows of U is <=sqrt(2), and scaling bounds the active-pair Us distance by s_F. Centering preserves these active-pair distances. **Do not independently RMS-normalize each Us block**, which would erase absolute strength changes for two-node graphs and could inflate very small differences. The common scaling also keeps gamma interpretable.

Zero-fill for inactive nodes is a defined engineering choice, not pairwise-neutral for active/inactive pairs; report their coverage and failure cases. If Us has no finite informative active variation after centering, return a zero block and fallback instead of amplifying numerical noise. Validate variance tolerance (suggest absolute centered Frobenius norm <=1e-12 before scaling). Structural no-contact cases are valid fallbacks; invalid numerical results from a supposedly valid matrix are errors to diagnose before a full run.

### 7.4 Reference pseudocode

```python
# A_top and A are dense M x M floats constructed once from cached E edges.
R = flatnonzero(A_top.sum(axis=1) > 0)
if len(R) < 2:
    return no_descriptor("insufficient_contacts")
top = A_top[ix_(R, R)].astype(float64)
a = A[ix_(R, R)].astype(float64)
dmax = top.sum(axis=1).max()
L = (diag(a.sum(axis=1)) - a) / dmax
lam, Q = eigh(L)
assert finite_all(lam, Q) and bounds_ok(lam, lo=0.0, hi=2.0)
lam = clip(lam, 0.0, 2.0)   # only roundoff within declared tolerance
U_R = Q * exp(-0.5 * 2.0 * lam)[None, :]
U_R -= U_R.mean(axis=0, keepdims=True)
if frobenius_norm(U_R) <= 1e-12:
    return no_descriptor("degenerate_spectrum")
sF = rms_pairwise_from_centered(F[R])
if sF <= 1e-12:
    sF = 1.0               # recorded fixed fallback
Us = zeros((M, len(R)), dtype=float64)
Us[R] = U_R * sF / sqrt(2)
return Us, R, diagnostics
```

Use a float64 CPU eigensolver and cache both features once. Compare Gram matrices or pairwise distances, not individual eigenvector signs; record final dtype conversion if required by MeanShift. Memory O(M²), dense eigensolver time O(J³) per method, J<=M. The original points contribute through O(N*k) sparse contact buffers, not an N-by-N dense affinity. Audit actual M distribution and runtime before a full run; if unexpectedly large, stop and request a separate approximation plan rather than quietly truncating.

## 8. Feature fusion, clustering and predictions

For each E3 variant:

$$
H_{E3}=[H_{ref},\ \gamma U_s],\qquad H_{ref}=[F,\ \beta G]\ \text{when retained by E2}.
$$

No new trainable fusion layer. Keep beta, G, primitive outputs and E2 feature policy unchanged. Do not combine A_top/A_bnd with E2 affinity, modify E2 spectral normalization or apply new post-concatenation normalization. For Euclidean clustering, squared pairwise distances add gamma² times the Us squared distance to prior distances. This block does not literally pull existing F/G coordinates closer; it adds a relative separation signal. Therefore both E3 variants and reference receive the same limited bandwidth budget.

Use the same existing MeanShift implementation, version, metric, node order, feature conventions, clustering defaults and point expansion. A single global candidate bandwidth per configuration, inherited from §9; no use of true number of primitives. Preserve exact prior behavior for gamma=0, M=1 and degenerate reference features. If no smoothness descriptor is available use the reference path at the agreed candidate bandwidth, retain the object and log fallback. Never drop nodes or apply cluster connectivity splitting, boundary-based hard merge or point-level label refinement.

```python
if gamma == 0:
    return frozen_reference_cluster(H_ref, bandwidth)
Us, diagnostics = load_or_compute_e3_descriptor(...)
if Us is None:
    H = H_ref
else:
    H = concatenate([H_ref, gamma * Us], axis=1)
sp_instance = parent_mean_shift(H, bandwidth=bandwidth)
point_instance = sp_instance[point2sp]
point_type = frozen_raw_type_prediction[point2sp]
```

Actual function signatures must follow the registered parent. For all runs check identical raw point-type predictions and full original-row outputs. If the parent includes a cluster-dependent type metric, distinguish it from raw type-head accuracy.

## 9. Minimal validation and runtime budget

### 9.1 Fixed defaults (not a sweep)

| Parameter | E3 value / policy |
|---|---|
| Partition, parent checkpoint, E2 weights/parameters | Frozen |
| Point kNN k | 8, reduced to N-1 for small clouds |
| Proximity gate | 2 × min(local median positive spacing) |
| Angular kernel scale | 20° (pi/9 rad), fixed |
| Boundary aggregation | Mean contact affinities |
| Graph spectral transform | Common full heat kernel, t=2 |
| Spectral dimension | J active nodes; no K grid |
| Gamma candidates | 0.5, 1.0 |
| MeanShift bandwidth candidates | b0, 1.15*b0, 1.30*b0 (saved reference bandwidth b0) |
| New trainable parameters / training epochs | 0 / 0 |

Freeze these defaults, subset and tie rule in `configs/e3/selection_protocol.yaml` before inspecting E3 validation scores. If reference scale or clustering interface makes the proposed absolute policy incompatible, agree a documented change before running any comparative trial, equally for both variants. Do not run a large hyperparameter grid. A missed optimum is an acceptable time-budget limitation.

### 9.2 Execution sequence and exact selection budget

1. **E3-00 smoke**: fixed 10–20 validation CAD objects, covering a one/few-node object, flat surfaces, sharp boundaries, curved and spline-heavy objects, isolated/weak-contact graphs where available. Unit tests, reference parity, graph/angle diagnostics and timings only; do not use smoke scores to hand-pick better settings.
2. **Freeze selection subset**: reuse the existing E2 validation selection manifest, if small and representative; if absent freeze at most 100 deterministically selected validation IDs (stable seeded selection from the actual manifest; seed 42 proposed). If the existing subset is larger and time prohibits it, choose 100 via a documented fixed rule before looking at E3 results; same subset across all trials. Store its hash. Never select by test labels/results.
3. Generate graph cache, reference features and both Us blocks **once per object** on this subset. Evaluate exactly 2 gamma × 3 bandwidth = **6 combinations per new variant**. Evaluate H_ref at the same three bandwidths as the control (reuse compatible baseline scores). Total at most **15 clustering-only trials**, not 15 networks or training runs; gamma=0 replay is a regression check.
4. Select each variant's best validation-subset configuration using the existing full-point mean object instance mIoU. Within a predeclared tie tolerance of 0.05 percentage points (0.0005 for [0,1] scores), choose lower gamma, bandwidth closest to b0, then stable ID. Baseline selects bandwidth closest to b0 in ties. Implement tie as within tolerance of the best observed value, not sequential comparisons. Save all trials, including timing and fallback counts. For common-settings comparison, save E3-01 and E3-02 results at E3-02's selected operating point and at their shared gamma=0.5,b=b0 point; both already in the grid, no extra trials.
5. **Full validation**: generate/reuse caches on the full identical validation manifest and run one selected configuration for E3-01 and E3-02. Include both reference rows (reuse verified compatible saved metrics where available; if bandwidth control equals locked bandwidth, one result suffices). Do not resweep on full validation. If selected settings differ, matched-operating-point results are available on the selection subset; a full-validation common-setting topology replay is a single cached extra clustering pass, recommended only if practical and needed for a strong boundary-specific claim. Mark if omitted. Full validation is confirmation of selected candidates, not an independent test if it includes the selection subset.
6. **Decision / held-out**: lock IDs, resolved settings, code/cache/checkpoint hashes, evaluation protocol and test manifest before test access. If E3-02 is not better than topology or reference, report that rather than expanding experiments. Select the final deployable method by full-validation score (tie prefers simpler/reference, then lower cost); record rationale. With approval, score the two locked E3 configs and same reference rows on held-out data once if time permits. Minimum for a claim of held-out boundary-specific improvement is E3-01, E3-02 and the relevant reference with matched protocol; if only winner/reference are evaluated or the test is deferred, clearly limit the claims and label the remainder NOT RUN. Never select or re-tune by test.

### 9.3 Compute-saving priorities

- No new GPU training, no optimizer or epoch loop. If the E2 cache exists, boundary preprocessing/eigensolver/clustering can be CPU-only; frozen forward is needed only for missing prediction cache.
- Generate both edge weights from a single point contact search and group-by. Reuse topology, active set, scaling and graph cache. Compute each small eigendecomposition once per object independently of gamma/bandwidth; cache both blocks.
- Run a timing pilot before committing wall time. Use a small authorized split chunk, CPU multiprocessing only if proven deterministic/memory-safe, avoid oversubscription (cap BLAS threads per worker). Record N/M/contact-size distributions, peak RSS and stage timings.
- Reuse the same manifest and reference predictions rather than regenerate them. No exhaustive comparison across all E0, E1 or E2 configurations; no new seeds/checkpoints. Report single-checkpoint scope.
- If wall time is exhausted, prioritize E3-00 and the paired E3-01/02 selection-subset comparison. A partial validation result with explicit denominators is better than skipping the control or claiming results on missing objects. Full-validation and held-out work remain separately labeled incomplete.

## 10. Evaluation and reporting

### 10.1 Keep the actual E0–E2 metric semantics

Use the existing evaluator and full original-point expansion via point2sp. The supplied E2 specification describes mean per-object Hungarian-matched instance mIoU, unmatched GT instances scored zero and negative/ignored GT masked. Verify actual evaluator/version rather than implementing a new metric. Use exactly the same object identifiers, point rows, denominators, type mapping and handling of ignored labels as the locked reference.

Required:
1. **Primary:** full-point primitive-instance mIoU, mean across objects, and paired delta vs locked/BW control in percentage points.
2. Raw point-level type accuracy (must match frozen parent; any change signals a regression). Keep any cluster-dependent type metric separate.
3. Existing per-type instance IoU/recall, especially planar, curved and spline primitives; support-bin recall (1, 2, 3–5, >5 SPs) if already implemented. Do not create a new extensive metrics implementation.
4. Number of predicted clusters vs GT, split/merge diagnostics, per-object delta/win/tie/loss counts; distinguish oversegmentation from wrongly merging different primitives.
5. Graph/coverage: number of adjacent SP pairs, connected components, isolated nodes, active nodes and represented-point coverage; contact count and valid normal coverage; all-invalid normal edge count; affinity distribution; usable Us/fallback object count and reasons. Include E2 analytic availability to check whether E3 helps nodes unavailable to E2.
6. Timings (cold graph build, normal affinity aggregation, both eigensolves, feature fusion, clustering, point expansion, end-to-end cold and cache-warm); peak CPU RSS, GPU usage if a cache forward is required. Synchronize accelerator timings as in parent. Indicate which runtime includes preprocessing. Report same hardware and evaluated IDs when comparing.

No new model training losses. No new purity masking or object exclusion. Partition accuracy ceiling from E0 remains a diagnostic only, never an mIoU upper bound.

### 10.2 Minimal boundary-specific diagnostic (essential, no extra training)

On labeled validation objects only, after predictions, inspect each existing cross-SP contact (p,q). Consider contacts for which both GT instance labels are known per the actual evaluator. Mark whether the GT instances agree. For each adjacent node edge compute the fraction of labeled contacts with matching GT instance IDs; no use of these labels in graph generation, weight selection or prediction.

Report:
- number of edges and contacts with valid labels/normals;
- median/quantiles of A_bnd for high-match edges (>=0.9) and low-match edges (<=0.1), with counts; keep mixed edges as a separate bin;
- optional compact visualization of weights vs labeled-contact agreement for the same graph.

This diagnostic checks whether local normal agreement actually discriminates instance interfaces, including impure superpoints, without treating majority SP label as the entire boundary's ground truth. Tangential contacts may correctly have high geometric smoothness despite different instance labels. Do not tune the fixed angular scale using this diagnostic in the primary run. GT contact diagnostics should live in evaluation code or a separate script, never in production feature generation.

### 10.3 Minimal figures

- One paired CAD fixture: original GT, superpoint partition, frozen E2/reference, topology-only E3-01, boundary-aware E3-02.
- Same node order and scale for A_top and A_bnd heatmaps, and local raw point contacts colored by angle/affinity; show a smooth join and a sharp interface if present.
- At least three representative biggest gains and three biggest regressions of E3-02 vs reference (or all if small subset), with object IDs and cluster counts. Include a spline-heavy or low-E2-coverage example if available. These are diagnostic examples, not aggregate claims.

Use existing visualization/export utilities. Do not spend limited compute on exhaustive figures or save verbose matrices for all objects.

### 10.4 Results table (fill only with actual outputs)

| ID | Parent ID | gamma | BW | Selection mIoU (%) | Full-val mIoU (%) | Test mIoU (%) | Raw type acc. (%) | Active SP / point coverage | E3 fallback count | Cold / warm time |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| REF-E2-LOCKED | TBD | 0 | b0 | TBD | TBD | TBD/NOT RUN | TBD | — | — | TBD |
| REF-E2-BW-CONTROL | same | 0 | TBD | TBD | TBD | TBD/NOT RUN | TBD | — | — | TBD |
| E3-01 | same | TBD | TBD | TBD | TBD | TBD/NOT RUN | same | TBD | TBD | TBD |
| E3-02 | same | TBD | TBD | TBD | TBD | TBD/NOT RUN | same | TBD | TBD | TBD |

Add a short paired comparison at shared gamma/bandwidth, including evaluated subset/number of objects and per-object differences. A meaningful improvement relative to locked reference but not bandwidth control cannot be attributed confidently to the descriptor. A gain of E3-02 over reference alone does not establish boundary weights are responsible: compare E3-01. No test claim based on subset scores. If time permits, report fixed-seed paired object bootstrap 95% interval without new training; otherwise explicitly note single-checkpoint/no uncertainty estimate.

## 11. Proposed repository integration and config

Inspect actual paths and adapt rather than forcing these names; preserve existing modules.

```text
HPNet_GIA/
  configs/e3/
    selection_protocol.yaml
    e3_00_boundary_graph_audit.yaml
    e3_01_topology_smoothness.yaml
    e3_02_boundary_normal_smoothness.yaml
  utils/
    sp_boundary_graph.py          # point kNN, local gating, cross-membership aggregation
    sp_boundary_smoothness.py     # both edge weighting modes, common heat spectral block
  scripts/
    audit_sp_e3.py
    evaluate_sp_e3.py             # wrap frozen reference and existing evaluator
    sweep_sp_e3.py                # only the fixed limited grid
    compare_sp_e3.py              # reports and graph diagnostics
  tests/
    test_sp_boundary_graph.py
    test_sp_boundary_smoothness.py
    test_sp_e3_integration.py
  run_e3.sh
  docs/E3_Implementation_Report.md
  EXPERIMENTS.md
```

Proposed API: `build_contacts(points, point2sp, config)` -> stable point pairs; `aggregate_boundary_graph(pairs, normals, point2sp, config)` -> cached edge list and statistics; `smoothness_descriptor(graph, F, mode, config)` -> Us, common active mask, diagnostics (or documented fallback); `postprocess_e3(reference_output, graph, config)` -> SP labels + point predictions by existing evaluator. Production APIs must not accept GT. Expose NumPy/CPU fixtures without CUDA, checkpoint or entire dataset.

### 11.1 Example E3-02 resolved config schema

```yaml
experiment_id: E3-02
run_prefix: e3_02_boundary_normal_smoothness
reference_lock: results/e3/reference_lock.json
mode: inference_only
graph:
  source: original_member_xyz_knn
  k: 8
  local_scale: median_positive_knn_distance
  distance_gate_factor: 2.0
  gate_scale: min_endpoint_scale
  undirected: union_deduplicated
  contact_minimum: 1
  within_superpoint_edges: false
edge:
  mode: boundary_normal
  normal_convention: unoriented_abs_dot
  normal_eps: 1.0e-12
  angle_sigma_deg: 20.0
  aggregation: mean_valid_contact_affinity
  no_valid_contact_policy: topology_weight_one
spectral:
  method: topology_scaled_combinatorial_heat
  active_set: topology_nonisolated
  diffusion_time: 2.0
  modes: all
  center_active_rows: true
  inactive_fill: zero
  dtype: float64
  eig_tol: 1.0e-8
fusion:
  reference: frozen_exact
  scale: semantic_active_rms_div_sqrt2
  constant_semantic_scale: 1.0
  gamma: null             # selection runner resolves to 0.5 or 1.0
clustering:
  method: frozen_reference_meanshift
  bandwidth: null         # selected from b0 multiples
selection:
  protocol: configs/e3/selection_protocol.yaml
  test_locked: true
```

E3-01 differs in ID/prefix and `edge.mode: topology` only. Both variants construct exactly the same contact list; normal weights are computed once for the shared cache. The topology mode does not use them. Do not add unused free parameters. Locked evaluator refuses unresolved gamma/bandwidth or stale cache/reference hashes; gamma=0 replay may bypass graph computation explicitly. Save a fully resolved immutable config and checksum, including exact b0 in numeric form.

### 11.2 Proposed CLI and execution

Reuse existing L40S launcher/env conventions where needed for the frozen forward (inspect actual Conda environment; do not assume CUDA/Slurm account/partition). CPU tests and graph cache should not require allocating a GPU; benchmark before submitting. These are interfaces for the agent to implement and verify, not commands known to exist today.

```bash
bash run_e3.sh test
bash run_e3.sh audit --reference results/e3/reference_lock.json
bash run_e3.sh smoke --split val
bash run_e3.sh sweep --split val --subset <locked-selection-manifest>
# sweep runs REF bandwidth control and both six-setting variants together.
bash run_e3.sh evaluate --split val --config <locked-E3-01-yaml>
bash run_e3.sh evaluate --split val --config <locked-E3-02-yaml>
bash run_e3.sh compare --registry <run-registry>
# Only after final validation selection and user's approval:
bash run_e3.sh evaluate --split test --config <locked-config-yaml>
```

Use actual split naming and resolved paths. Reuse boundary/reference caches in all commands. Validate launcher syntax (`bash -n`), CLI dry-run, log directories and job arguments. Unique results directories `results/e3/<run_prefix>/<reference_id>/<run-id>/`; logs under `logs/e3/`. Record exact execution commands and Slurm job IDs. Do not launch all jobs automatically.

## 12. Mandatory tests and acceptance gates

| Test | Required behaviour |
|---|---|
| Contacts / mapping | Nonself kNN, proximity gate, deduplication (p,q)/(q,p), no intra-SP edges, stable SP pair sorting; contact count matches explicit naive fixture; one SP or disconnected SPs handled; duplicate points and N=1 safe |
| Geometry / graph | Rigid transform and uniform positive scale preserve contacts away from distance ties/gate thresholds; nonadjacent entries exactly zero; no N-by-N production allocation; node-permutation equivariance with remapped point2sp |
| Angular affinity | Parallel and antiparallel valid normals -> 1; orthogonal -> exp(-0.5*(90/20)^2); 20° -> exp(-0.5); finite clipped dot; invalid normal pairs excluded from average; no valid normals -> weight 1 |
| Boundary aggregation | Unequal contact counts and mixed angles give mean of per-contact affinities, not angle-of-mean or centroid-normal similarity; topology A identical for two methods; A_bnd symmetric and within [0, A_top] |
| Spectral | M=1/2/5/20, disconnected graphs and isolated nodes; Laplacian symmetric PSD with eigenvalues in [0,2]; tied eigenspace comparisons use Gram/distances; two-node formula matches analytic result at w=1 and w≈0; zero/contact fallback; inactive rows zero |
| Fusion | gamma=0 exact frozen reference at b0; same sF across modes; active-pair bound; constant F fixed fallback; no postfusion normalization; shape and finite values correct |
| Frozen model / leakage | No optimizer/backprop; checkpoint and state unchanged; E2 cache/hash unchanged; raw point-type predictions identical; perturb/remove GT, purity or predicted primitive types/params from boundary module inputs and verify graph/Us unchanged given same points/membership/F |
| Cache / full-point evaluator | Stale source/map/normal/config/reference hash rejected; cached and uncached distances/partitions equivalent; all points predicted; all objects counted, including unsupported E2 nodes and graph fallbacks; parity with prior evaluator |
| Performance | Raw point contacts O(N*k), only M-sized spectral matrices; no hidden network passes per sweep; cache reuse verified; measured timings on actual smoke fixtures before long run |

Synthetic geometry fixtures:
- Two adjacent coplanar SPs: contacts exist and A_bnd equals A_top with valid parallel normals; Us pairwise distances identical between E3 modes.
- Two contacting perpendicular patches: with valid cross contacts, weight is near zero; show lower affinity and a larger two-node spectral distance than the topology case.
- A smooth curved patch split into neighbouring SPs: interface normals agree better than global patch means in a suitable constructed fixture.
- Spatially separated coplanar patches beyond the gate: no adjacency; no E3 link despite potential E2 consistency.
- A spline/unsupported E2 node bordering another node: E3 contacts computed normally; no analytic type masking.
- Invalid normals, single contact, one-node and disconnected objects: finite graph or explicit fallback, no removed points.

Unit tests float64 with declared tolerances (1e-9 for simple analytic cases, 1e-6 for pair distances/evaluator as appropriate). For kNN ties test determinism for the same original row order; node-ID permutations must not change point contacts. Designs relying on row-ID tie breaks need not claim arbitrary point-row permutation invariance in tied kNN cases. If test fails, fix the implementation, not thresholds solely to hide the failure.

**Acceptance gates:** verified reference replay; mandatory CPU tests pass; real-object smoke artifacts show sensible contacts, weights and fallback counts; freeze validation protocol before any sweep; then authorized paired runs. Missing full/test runs remain NOT RUN.

## 13. Coding-agent work packages (sequential, minimal)

**A — Read-only audit and reference lock.**  
> Read E0/E1/E2 and this E3 spec. Inspect repository status, actual completed E2 deployments and validation selections, prediction/consistency caches, point-normal/member schema, MeanShift and evaluator. Resolve non-oracle H_ref, F, b0 and exact hashes. Identify actual file paths and proposed additive changes. Draft reference lock and timing/selection plan. Do not edit or launch long jobs until approved. Stop if replay inputs or selection provenance are missing.

**B — E3-00 + both edge variants + spectral integration.**  
> Implement §§4–8 using the verified reference. Build a single original-point sparse contact graph, aggregate binary topology and mean contact-normal weights, cache them, implement shared full heat spectral descriptor and gamma=0 bypass. Write §12 tests and run CPU tests plus authorized validation smoke. Verify reference replay, no GT input, unchanged E2 predictions, original-row mapping and timing. Return code paths, API, test evidence, graph diagnostics, exact commands and estimated remaining compute from measured smoke time. No extra variants.

**C — Limited sweep, report and locked evaluation.**  
> Implement §9's common six-setting search for each of E3-01/02 and bandwidth-only control. Cache reference/graph/Us once per object. After approval, execute the subset sweep, select configurations, confirm on full validation if time permits, and lock final settings before held-out access. Produce paired comparisons, boundary contact diagnostic, coverage, timings, example figures and handoff. Request separate approval before held-out work. Report omitted work explicitly; do not extend grids or train a model.

Execute these work packages sequentially. Each hands its actual resolved config, API, files and evidence to the next before execution; do not assume the previous package passed.

## 14. Artifacts, completion report and E4 handoff

For each run save reference lock, resolved config and SHA, manifest hashes/evaluated IDs, code SHA/dirty provenance, environment, cache digests, every trial score, per-object metrics (and predicted partitions using existing tooling), fallback/coverage stats, timings, diagnostics/plots, commands and job logs. Use a machine-readable run registry and no silent skipped objects.

Produce `docs/E3_Implementation_Report.md` and `results/e3/E3_HANDOFF.json`:
- chosen deployable configuration or explicit decision to retain E2 / semantic parent; validation-based rationale;
- exact frozen representation H_ref and checkpoint/cache/config hashes, graph construction, weights, transform and fusion settings;
- canonical boundary graph and descriptor API, edge list schema and validity masks; preserves local cross-SP edges for future E4;
- results of topology vs boundary weighting, vs locked and bandwidth-matched reference; selection subset vs full val vs held-out clearly labeled;
- boundary contact diagnostic, fallback/coverage, runtime overhead, failure examples and limitations;
- exact reproduction commands, incomplete checks or deferred experiments, approvals needed. E4 learned graph relationships remain out of scope.

### Agent completion report template

```markdown
# E3 milestone [A/B/C] — [title]
- Status: PASS / PARTIAL / BLOCKED / NOT RUN
- Experiment IDs and parent reference:
- Git SHA / dirty state / checkpoint and manifest hashes:
- Files created / modified:
- Exact implementation decisions and deviations:
- Commands, environment, tests and job IDs:
- Reference replay / type parity / GT leakage checks:
- Validation subset, full validation, held-out results (separate):
- Graph coverage, fallback reasons, paired comparisons and timing:
- Artifacts and reproducibility instructions:
- NOT RUN items, reasons and next approval needed:
```

## 15. Final checklist

- [ ] Actual non-oracle E2/semantic parent frozen and replay verified.
- [ ] E3-00 contact graph audited on original points, with exact point2sp mapping.
- [ ] E3-01 topology-only control and E3-02 boundary-normal method use identical graph and transform.
- [ ] Gamma=0 reproduces the saved reference; raw type predictions unchanged.
- [ ] No GT or E2 analytic eligibility used in production boundary affinity.
- [ ] No new training, no repartition, no N-by-N production affinity, no extra experimental grid.
- [ ] All objects/points retained, graph masks and fallbacks recorded.
- [ ] Six settings per E3 variant at most on selection subset; same bandwidth budget for reference.
- [ ] Paired boundary-specific comparison plus end-to-end mIoU and runtime.
- [ ] Full-val and held-out scores correctly separated or marked NOT RUN.
- [ ] E3 handoff saved and E4 not started.

**Scientific completion criterion:** Establish whether local adjacency improves the selected HPNet-GIA pipeline, and whether actual cross-boundary normal agreement adds benefit beyond adjacency at comparable operating settings. The most useful conclusion is a controlled result, positive or negative, obtained from the same frozen checkpoint and original partition. With the available time, two well-controlled experiments are preferable to an incomplete suite of ablations.

**Design provenance:** Supplied `HPNet_E0_Superpoint_Implementation_Spec(2).md`, `HPNet_E1_Geometric_Features_Implementation_Spec(2).md`, `HPNet_E2_Geometric_Consistency_Implementation_Spec(2).md` (especially E2 §§1, 10, 13, 16). E3's particular local graph, kernel, shared heat embedding, weights, grid and budget are proposed in this document; they should not be attributed verbatim to the original HPNet paper or claimed to match its code without verification.

**End of E3 implementation specification.**
