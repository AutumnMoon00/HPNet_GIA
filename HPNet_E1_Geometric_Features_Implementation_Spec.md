# HPNet-GIA — E1: Internal Geometric Features for Superpoints

**Version:** 1.0 · 2026-12-03  
**Status:** Proposed implementation specification for coding agents; E1 not yet executed  
**Project:** Primitive-instance segmentation on ABCParts with HPNet-style superpoint descriptors  
**Repository:** `HPNet_GIA` — inspect the completed E0 branch and commit before creating an E1 working branch  
**Predecessors:** `HPNet_E0_Superpoint_Implementation_Spec.md`, `E0-01_Implementation_Plan.md`, `E0-02_Implementation_Plan.md`, completed E0 run artifacts.

> **Research question:** Can explicit geometric statistics computed from the original points inside each fixed superpoint recover information lost by representing the superpoint only by its centroid and mean normal, and thereby improve primitive-instance segmentation without increasing the number of network nodes?
>
> E1 is a controlled feature-representation study. It is not a new partitioning method, a spectral consistency experiment, or a boundary graph experiment. A reproducible negative result is scientifically valid.

## 0. Instructions for coding agents (read first)

1. Inspect the checked-out repository, `git status`, branch, commit SHA, E0 experiment tracker, saved run configurations and completed results. Do not assume that filenames proposed below already exist. Preserve user changes and the point-level and E0 paths.
2. Do not reset branches, overwrite uncommitted changes, rewrite the original/prepared HDF5 dataset, push commits, or launch large Slurm jobs without the user's approval. Use an additive feature cache and versioned configs. Branch from the actual completed E0 commit (suggested branch name `exp-01` only if available and approved).
3. Freeze the E0 reference before designing or training E1. Use validation, not held-out test results, to select it. Do not silently change its loss weighting, purity mask, neighborhood, optimizer, split or metric implementation.
4. Implement one named experiment at a time; each ID identifies a particular scientific intervention. Use run IDs and config hashes for repetitions. Changes to feature definitions or model topology require a new version/variant, not overwriting a completed run.
5. Keep original member-point coordinates and normals in preprocessing only. E1 forwards superpoint-level inputs; no original point is an additional model node. Ground truth, purity and parameter targets may not influence any input feature, neighborhood, normalization or feature-cache contents.
6. Fit feature normalization using the frozen training set only; reuse it for validation, test and later inference. Never choose features, hyperparameters or the E1 winner using test metrics.
7. Run tests and small pilots before full training. Mark every unexecuted check `NOT RUN` with an exact command and blocker. Do not report proposed work as completed.
8. At each milestone, give a concise handoff: changes, checks, measured results, artifacts, departures from this spec, and next task. Do not perform broad unrelated refactors.

### 0.1 Evidence and limits

The E0 parent spec and E0-01 plan were inspected. The available E0-02 plan describes the paired weighting intervention and records the completed E0-01 reference. The latest `HPNet_GIA` tree and complete final E0 leaderboard were not available during authoring. Therefore the E1 experiment definitions below are proposals, and the coding agent must verify actual APIs and completed E0 results. The user's statement that E0 is finished is accepted; this is not a request to repeat E0 training.

## 1. Scope and hypotheses

### 1.1 What changes in E1

- Retain the graph-cut partition and exactly one node per existing superpoint.
- Retain the E0 centroid and aggregated normal (six channels).
- Add scalar geometric descriptors calculated from the original member points: covariance eigenvalues, PCA shape ratios, normal variation and point count.
- Learn to fuse these descriptors into the existing DGCNN representation before its three prediction heads.
- Train the trainable models from scratch under the selected E0 protocol; cluster the learned 128D descriptor only.
- Compare individual feature families, their combination, and a capacity control. Optionally compare early versus late fusion and local-scale curvature summaries.

### 1.2 What does NOT change

- No re-partitioning, point sampling inside the network, point-level encoder or point-level refinement.
- No geometric consistency affinity matrix or eigenvectors of an affinity matrix (E2).
- No boundary smoothness matrix or point-level cross-superpoint edges (E3).
- No explicit superpoint adjacency GNN, learned edge head or transformer (E4).
- No new supervised loss, purity threshold, point-count weighting policy or type mapping unless inherited from the frozen E0 reference.
- No direct clustering of the handcrafted feature vector in the main experiments; clustering remains on the learned semantic descriptor.

**Terminology:** the three covariance eigenvalues used here describe the spatial distribution *within one superpoint*. They are not HPNet's spectral embeddings of inter-point or inter-superpoint affinity matrices. The latter remain excluded.

### 1.3 Hypotheses

| ID | Hypothesis |
|---|---|
| H1-PCA | Internal point distribution provides useful shape and extent cues beyond a centroid and mean normal. |
| H1-N | Normal dispersion distinguishes smoothly curved or irregular regions from approximately planar regions. |
| H1-S | Region size/support contains useful context, although point count can also encode sampling-density bias. |
| H1-F | Combining the three feature families provides complementary information. |
| H1-C | Gains should exceed those from simply adding a feature-fusion MLP with no additional geometry. |
| H1-L | Optional local-scale variation may improve the representation of curved patches whose global PCA resembles a plane. |

Do not assume these hypotheses are true. Assess improvements, regressions, runtime, support-dependent behavior and partition limitations.

## 2. Freeze the E0 reference (mandatory milestone A)

### 2.1 Known E0 reference and actual baseline selection

The E0-02 plan records E0-01 seed 42, full Slurm job `4372`, 150 epochs, selected epoch 60 and mean-shift bandwidth 0.5. It reports 64.98% matched mIoU on the 100-object selection subset, 61.97% on all 3,999 validation objects, 61.73% on all 4,111 test objects, and 78.46% test point-type accuracy. These are historical reference values, not newly reproduced measurements. Verify the saved artifacts rather than relying on rounded numbers.

E0-02 changes supervision weighting to `point_count` (embedding centers, pull, type and analytic parameter reductions), rather than changing the forward input. Other E0 variants investigate kNN, purity masks and input/backbone changes. Their final scores are not established in this specification.

Primary E1 parent selection:

1. Inventory all completed E0 variants, seeds, exact manifests, checkpoints and validation results. Compare only runs with compatible evaluation policies and splits.
2. Freeze one completed **XYZ + normals, DGCNN** reference using full-validation point-instance mIoU and a predeclared tie rule (prefer the simpler E0-01 if tied). Prefer E0-01 for continuity if the comparison is incomplete or the user explicitly wants the canonical baseline. An XYZ-only or PointNet result is informative but not the primary architectural parent of this E1 study.
3. Write `results/e1/reference_lock.json` and a short decision report with actual experiment ID, run/seed, checkpoint SHA256, config checksum, manifest hashes, metric version, kNN, weighting, masks, parameter reduction, initialization, optimizer, schedule, bandwidth grid, selection subset IDs and full validation score. Record why it was chosen and keep E0-01 as a historical comparator.
4. Re-run the frozen checkpoint on a small saved validation subset using the existing evaluator to check parity. Do not reselect its checkpoint or bandwidth. If parity fails, stop and diagnose before E1. Do not tune against the test data.
5. Use the same frozen parent for **all** primary E1 variants. If the parent is E0-02, every primary E1 run inherits count-weighted supervision; using point count as an input is still a separate intervention. If the parent uses purity masks, preserve them exactly. Do not mix parent protocols in one table.

### 2.2 Split and dataset provenance

E0-00 reported 23,996 of 24,000 train objects verified, 3,999 validation and 4,111 test. Four missing training IDs were `04722`, `10317`, `21759`, `22497`. Use the **actual frozen completed E0 manifests**, including its resolution of these four cases; do not silently regenerate objects or adopt the attempted-ID audit lists as passed lists.

The audit reported mean per-object partition accuracy ceilings of 95.48%, 95.52%, 95.63% (train/val/test), with about 27% of points in impure superpoints. These are contextual audit values, not instance-mIoU ceilings. Reuse the matching per-object audit data; verify split hashes and actual coverage. No feature extraction step may change point membership or node ordering.

## 3. Named E1 experiment registry

All primary trainable variants use the frozen E0 reference, identical data, loss policy and evaluation. `P`, `N`, `S` are feature families defined in Section 4. The primary late-fusion module always has nine geometry slots; inactive slots are zero **after** standardization, so model dimensions and parameter counts match across E1-01–05.

| ID | Permanent run prefix | Active additional features | Actual informative input channels | Fusion | Role |
|---|---|---|---:|---|---|
| E1-00 | `e1_00_geometry_audit` | Extract and audit all P/N/S | — | — | Mandatory; no training |
| E1-01 | `e1_01_pca_late` | P: eigenvalues + shape ratios (7) | 13 | Late | PCA family only |
| E1-02 | `e1_02_normalvar_late` | N: mean normal deviation (1) | 7 | Late | Normal family only |
| E1-03 | `e1_03_size_late` | S: log point count (1) | 7 | Late | Size family only |
| E1-04 | `e1_04_allgeom_late` | P + N + S (9) | 15 | Late | Full primary E1 model |
| E1-05 | `e1_05_fusion_control` | None (9 standardized zeros) | 6 | Late | Architecture/capacity control |
| E1-06 | `e1_06_allgeom_early` | P + N + S (9) | 15 | Early | Optional fusion-location ablation |
| E1-07 | `e1_07_allgeom_multiscale_late` | P + N + S + local variation summaries (4) | 19 | Late | Optional curvature-proxy extension |

**Recommended execution order:** A (freeze E0) → E1-00 → E1-05 and E1-04 (smoke both, then paired pilots) → E1-01/02/03 → full primary comparisons → optional E1-06/07. E1-05 is numbered after the main feature variants but should be run early. Do not infer the best individual group from the full model alone.

For E1-01–05 the physical forward interface is always `(xyz[M,3], normal[M,3], geom[M,9])`; the table counts non-masked input channels. E1-06 uses the same nine geometry slots. E1-07 requires an explicitly versioned 13-slot schema and a matched 13-slot control with the extra four slots zero (separate run ID suffix `localoff`, same model topology). Record the input mask in the resolved configuration. No randomly generated feature noise is required.

### 3.1 Comparison matrix

| Contrast | Interpretation |
|---|---|
| E1-05 vs frozen E0 | Effect of adding the fusion architecture without informative new features |
| E1-01 vs E1-05 | Effect of PCA family under fixed architecture |
| E1-02 vs E1-05 | Effect of normal dispersion |
| E1-03 vs E1-05 | Effect of size as model input, not weighting |
| E1-04 vs E1-05 | Combined effect of informative geometry under matched topology |
| E1-04 vs frozen E0 | Practical overall gain over existing pipeline |
| E1-04 vs E1-01/02/03 | Whether combined features outperform isolated families |
| E1-06 vs E1-04 | Early vs late integration (capacity and learned graph changes may also differ; report them) |
| E1-07 vs E1-07-localoff | Incremental benefit of local-scale features |

These are feature-family comparisons, not a complete factorial analysis. If interactions are important, add separately named leave-one-family-out variants (`e1_08_all_minus_pca`, `e1_09_all_minus_normalvar`, `e1_10_all_minus_size`) only after the primary results. Do not change the existing IDs.

## 4. Mathematical feature specification

### 4.1 Geometry and notation

For object `o`, let `P[N,3]` and `normal[N,3]` be the original aligned points and normals in the **same coordinate frame used in E0**. `point2sp[N]` maps each row to a contiguous model-node index in `[0,M-1]`. Let `S_i = {p : point2sp[p] = i}`, `n_i = |S_i|`, `c_i` be its centroid, and `u_i` its E0 aggregated unit normal. Require `n_i >= 1`. Reuse the E0 deterministic normal cancellation fallback; never silently replace the normal aggregation or centroid computation. Verify all features are label independent.

### 4.2 Family P: covariance and PCA (7 channels)

Compute the population covariance using every original member point, not just superpoint centroids or a random subset:

$$c_i = \frac{1}{n_i}\sum_{p\in S_i}p,$$

$$\Sigma_i = \frac{1}{n_i}\sum_{p\in S_i}(p-c_i)(p-c_i)^\top.$$

Use float64 for accumulation and the symmetric eigensolver (`numpy.linalg.eigvalsh`). Sort descending: $\lambda_1\ge\lambda_2\ge\lambda_3\ge0$. Clip only tiny negative eigenvalues attributable to floating-point error; substantial negative values indicate a bug. For numerical tolerance, use a documented scale-aware near-zero trace test, e.g. `tau = 1e-12 * max(object_extent_squared, 1e-12)` in the frozen coordinate frame. Do not insert a large epsilon that distorts valid small-scale ratios. If trace is below tolerance, set ratios to zero and record a degenerate flag. A singleton has zero covariance and zero ratios by definition of this engineering policy.

| Name | Formula | Interpretation |
|---|---|---|
| `lambda1` | $\lambda_1$ | Largest positional spread (squared units) |
| `lambda2` | $\lambda_2$ | Second directional spread |
| `lambda3` | $\lambda_3$ | Smallest directional spread |
| `linearity` | $(\lambda_1-\lambda_2)/\lambda_1$ | Line-like distribution |
| `planarity` | $(\lambda_2-\lambda_3)/\lambda_1$ | Plane-like distribution |
| `scattering` | $\lambda_3/\lambda_1$ | Volumetric/isotropic spread |
| `surface_variation` | $\lambda_3/(\lambda_1+\lambda_2+\lambda_3)$ | PCA surface-variation proxy |

For nondegenerate covariance, linearity + planarity + scattering = 1 (within tolerance); surface variation is in [0,1/3]. Eigenvalues have squared-coordinate units; ratios are dimensionless. Do not normalize each member cloud to unit size before computing the eigenvalues: that would erase the size information in this proposed baseline. Preserve raw eigenvalues initially; any log/sqrt transform is a separately documented later ablation. The seven quantities are deliberately redundant in part; this study compares feature families rather than asserting independence.

PCA shape ratios are **not exact differential curvature**. They also depend on region extent, sampling distribution and impurity. A small cylindrical or spherical patch can appear nearly planar.

### 4.3 Family N: normal variation (1 channel)

Use the same normal orientation convention as E0. Normalize each valid nonzero member normal to unit length for the statistic, and use the exact E0 representative normal `u_i` (renormalize for numerical safety only). For valid member normals $v_p$:

$$a_p=\arccos(\operatorname{clip}(v_p^\top u_i,-1,1)),$$
$$g_{N,i}=\frac{1}{n_{i,valid}}\sum_{p\in S_i,valid}a_p.$$

Units: radians, range [0, pi]. This measures internal orientation dispersion, not the normal similarity of neighboring superpoints. A singleton with its own normal has zero deviation. A cancellation fallback still defines a reference direction; calculate dispersion against it and retain a diagnostic flag rather than treating cancellation as a perfectly flat region. Log the resultant length `||mean(v_p)||`, fraction of valid normals, and fallback use. They are diagnostics, not extra model channels.

If no valid member normals or no valid representative normal exist, flag the object/node; the primary pipeline should fail preflight for unexpected invalid records (E0 reported valid aggregated normals). If the audited E0 policy permits missing normals, define a train-only neutral imputation after standardization (zero) and report counts; no silent zero-as-flat substitution. Do not quietly change the E0 normal input.

Optional later test for unoriented scans: replace the dot product by its absolute value, or use the orientation tensor `mean(v v^T)`. This is a separate feature-definition variant; do not mix it into E1-02 or E1-04. Normal orientation robustness will matter when transferring to bridge scans.

### 4.4 Family S: region support (1 channel)

$$g_{S,i}=\log(1+n_i).$$

Use exact counts from `bincount(point2sp)`; verify they equal E0 `sp_size`. This is a geometry-derived observable, not a label. A node with 100 points and a node with 20 points can now receive different features even when their centroids and normals coincide. Point count may reflect sampling density as much as physical extent. Report the risk when later using scans with nonuniform density. Never use count to change the loss in this family ablation: loss weights remain the frozen E0 setting.

### 4.5 Frozen feature schema v1

```text
xyz_normal:   [cx, cy, cz, nx, ny, nz]           # E0, unchanged
geom_v1:      [lambda1, lambda2, lambda3,         # indices 0:3
               linearity, planarity, scattering, # indices 3:6
               surface_variation,                # index 6
               normal_var_rad, log_point_count]  # indices 7,8
P mask:       [1,1,1,1,1,1,1,0,0]
N mask:       [0,0,0,0,0,0,0,1,0]
S mask:       [0,0,0,0,0,0,0,0,1]
ALL mask:     [1,1,1,1,1,1,1,1,1]
CONTROL mask: [0,0,0,0,0,0,0,0,0]
```

Store raw feature names/order and units with the cache and checkpoint. Compute features in float64, export `float32[M,9]`. No purity, majority vote, instance IDs, type IDs, fit-to-GT residual or ground-truth parameter may appear in the model feature vector. Do not use absolute point row indices or file identifiers as features.

### 4.6 Reference extraction pseudocode

Illustrative algorithm; adapt array names and the E0 normal/invalid-data policy to actual code. Prefer grouped indexing once per object over repeated `points[point2sp == i]` scans.

```python
import numpy as np


def geometry_row(P, V, u, tau):
    P = np.asarray(P, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    assert len(P) > 0 and P.shape == V.shape
    assert np.isfinite(P).all()
    Q = P - P.mean(axis=0)
    C = Q.T @ Q / len(P)
    ev = np.linalg.eigvalsh(C)[::-1]
    if ev.min() < -tau:
        raise ValueError('Covariance is not PSD')
    l1, l2, l3 = np.maximum(ev, 0.)
    trace = l1 + l2 + l3
    if trace <= tau:
        L = Pl = Sc = Sv = 0.
    else:
        L, Pl, Sc = (l1-l2)/l1, (l2-l3)/l1, l3/l1
        Sv = l3/trace
    lengths = np.linalg.norm(V, axis=1)
    valid = np.isfinite(V).all(axis=1) & np.isfinite(lengths) & (lengths > 1e-12)
    unorm = np.linalg.norm(u)
    if not valid.any() or not np.isfinite(unorm) or unorm <= 1e-12:
        raise ValueError('Invalid normal support; apply documented E0 policy')
    unit = V[valid] / lengths[valid, None]
    ang = np.arccos(np.clip(unit @ (u/unorm), -1., 1.)).mean()
    row = np.array([l1,l2,l3,L,Pl,Sc,Sv,ang,np.log1p(len(P))], np.float32)
    assert np.isfinite(row).all()
    return row
```

Production extractor must also return diagnostic flags and support counts; the function above is a numerical reference, not a complete loader. Cache the full symmetric covariance separately if inexpensive (`[M,3,3]` or six independent entries) for future E2 plane residuals, but do not feed it into E1.

## 5. Data preparation and feature cache (E1-00)

### 5.1 Data contract

Reuse E0's HDF5 adapter and aligned source point cloud. Preserve E0's fields, split handling and target semantics. Do not overwrite prepared HDF5 or force new GEON keys. Use a sidecar cache in HDF5 (consistent with existing data workflows), or the actual validated E0 cache convention if it is more suitable; document format.

| Logical field | Shape/dtype | Role |
|---|---|---|
| `sp_centroid` | `[M,3] float32` | E0 network input unchanged |
| `sp_normal` | `[M,3] float32` | E0 network input unchanged |
| `point2sp` | `[N] int` | Exact E0 original-row mapping |
| `sp_size` | `[M] int` | Count check, input family S, or inherited weighting |
| `sp_geom_raw` | `[M,9] float32` | New raw geometry features |
| `sp_cov` (optional) | `[M,3,3]` or `[M,6]` | Future-use raw moments, not model input |
| `sp_pca_degenerate`, `sp_normal_fallback`, `sp_normal_valid_count` | `[M]` each | Audit only |
| E0 instance/type/parameter targets and masks | same as E0 | Loss only |
| Original labels and type IDs | same as E0 | Evaluation only |

Metadata per object: object ID, source/prepared-data identity or checksums, mapping digest, feature schema/version, coordinate convention, normal policy, tolerance, extractor code/config hash, node count, feature names/order/units. Validate membership before trusting the cache. Use atomic writes, unique output files, restartability and an explicit success manifest. Cache extraction must not depend on GT or use it to discard nodes. Compute optional label-conditioned plots separately after extraction.

Example sidecar path: `data_cache/e1/geom_v1/<object_id>.h5`. Keep feature normalization stats in a separate training-fit artifact, not fit per object or saved differently for each split. Do not duplicate raw points/labels unless necessary. Ensure new cache files are excluded from Git.

### 5.2 Extraction workflow

1. Read the frozen E0 manifests, verify disjoint IDs and point ordering against the E0 adapter.
2. For each object, retrieve original XYZ/normals, `point2sp`, E0 centroids/normals and counts; verify all nodes exist and mapping coverage.
3. Compute grouped covariance, eigenvalues, ratios, normal variation, and size; store the raw matrix in exact E0 node order. Compute flags and diagnostics separately.
4. Re-extract a representative set uncached, compare with cached arrays and IDs. Permute original rows and mapping jointly on a synthetic fixture; aggregation should be invariant within numerical tolerance.
5. Fit training-set scaler (Section 6); create feature distributions and audit report. For validation/test feature extraction the same geometry code is used; only training data contribute normalization statistics. Do not inspect held-out test quality to choose feature groups.
6. Before full extraction, time a representative CPU batch, estimate disk and RAM from actual object/node counts, select workers conservatively. Log errors with ID and reason, never silently skip objects. Validate expected manifest coverage.

### 5.3 Required E1-00 audit artifacts

- `AUDIT.md`, `summary.json`, split coverage, failed-record CSV, feature schema JSON, scaler JSON + digest, cache manifest and provenance.
- Training and validation histograms/quantiles per channel, constant/near-constant channel counts, degenerate PCA and normal fallback frequencies.
- Training-only correlation matrix (including eigenvalue/ratio redundancy), scatter of normal variation vs surface variation, log-count vs extent; stratify by SP support and purity for analysis only.
- Label-conditioned training/validation distributions by primitive category, using majority-instance labels and showing sample counts. Do not use labels during extraction or scaling.
- Example planar, cylindrical, spherical, conical and spline regions; inspect constituent-point geometry and feature values. Include small, impure and large SP examples.
- CPU extraction runtime, cache bytes, cached loader timing versus E0. Use the fixed same-object sample for both timings.

**Gate:** coverage matches frozen manifests, all expected feature rows are finite, node-order and source identity checks pass, train scaler is reproducible and unit tests pass. Unexpected records fail preflight. Feature separation by GT type is not a required pass condition.

## 6. Feature normalization and leakage prevention

Use the unchanged E0 coordinates and normals; do not standardize these six channels with the new scaler. Compute a population mean and standard deviation for each of the nine scalar channels across **training superpoints, equally weighted by node**, including nodes with masked targets. This choice is independent of whether the inherited loss is count-weighted. Use stable streaming statistics in float64 (Welford or equivalent).

$$\mu_j=\frac{1}{T}\sum_{i\in train}g_{ij},\qquad s_j=\sqrt{\frac{1}{T}\sum_i(g_{ij}-\mu_j)^2},$$
$$z_{ij}=(g_{ij}-\mu_j)/s_j.$$

Use a documented near-constant threshold (initial `std <= 1e-12` in stored feature units); make such channels zero for all splits, mark them inactive, and log any nonconstant values later encountered. Avoid silently clipping extreme valid test values. For primary E1 use no z-score clipping; if clipping is later needed, set its rule from train/validation only as a separate protocol revision. Check numerical stability on the pilot.

Apply the experiment mask **after** scaling:

```python
z = scaler.transform(raw_geom)  # training-fitted scaler, same order
z[:, constant_channels] = 0
z = z * feature_mask[None, :]    # zeros for inactive groups
```

Thus inactive features cannot leak sample-specific information through a nonzero standardized value. Validate cache and scaler version/digest when loading a checkpoint. Preserve scaler fit IDs, sample count, mean/std, constant mask, names/order, dtype, extractor version, manifest hash and data provenance. Transform must not have a `fit` side effect.

All primary variants reuse the same scaler and feature cache. For E1-07 fit the four new channels separately on the same training nodes. Never recompute statistics from test, validation, an individual CAD object, or per-run subset unless explicitly conducting a separately named diagnostic.

## 7. Architecture — controlled late fusion (E1-01 through E1-05)

### 7.1 Keep the actual E0 backbone and prediction heads

Expected E0 model (`models/sp_dgcnn.py` according to E0-01 plan): variable-size DGCNN with normal-aware first graph, dynamic learned-space later neighborhoods, local/global feature aggregation and three separate heads. Input two tensors `[1,M,3]`; outputs `[1,M,128]`, `[1,M,10]` and `[1,M,22]`. Verify actual widths, normalization, type mapping and parameter head before changes. Do not revert to upstream fixed 7,000 points or k=80. Preserve frozen effective k and singleton policy; all nodes, including ignored ones, participate in the forward pass.

Late fusion is inserted **after the existing E0 shared backbone feature and before all three prediction heads**. If the E0 implementation exposes no shared feature interface, refactor it minimally into `encode_nodes()` and `predict_heads()` while retaining its old `forward()` exactly. Replay E0 outputs before and after the refactor with the same weights and inputs.

```text
XYZ + aggregated normal [1,M,6]             Raw geometry [1,M,9]
                |                                      |
       E0 DGCNN encoder                      train-only z-score + mask
                |                                      |
       shared feature H [1,M,D]                  shared MLP: 9->32->32
                |                                      |
                +---------------- concat [1,M,D+32] --+
                                      |
                       fusion: Linear(D+32,D) + activation
                                      |
                        H_fused [1,M,D] (same head width)
                          /              |              \
             embedding 128        type logits C      params 22
                          \              |              /
                        unchanged E0 supervised losses
                                      |
              inference: semantic embedding -> mean shift -> point2sp
```

Proposed implementation: geometry MLP `Linear(9,32) -> ReLU -> Linear(32,32) -> ReLU`; fusion residual `H_fused = H + W2(ReLU(W1(concat(H,G))))` with `W1: D+32 -> D`, `W2: D -> D`. Use this **residual fusion** as the primary definition (the diagram simplifies the residual block). No BatchNorm in the new branch; per-node Linear operations are singleton safe. No new dropout initially. Preserve E0 normalization in the backbone and heads. Initialize using the same documented initialization family across seeds; optionally initialize final residual weights to a small nonzero scale, but freeze the choice before primary training. Report actual `D`, parameter counts and dimensions; `D` is not assumed to be 256 unless confirmed.

```python
# Conceptual PyTorch interface; adapt to actual E0 tensor orientation.
class GeometryFusion(nn.Module):
    def __init__(self, D, geom_dim=9):
        super().__init__()
        self.geom = nn.Sequential(nn.Linear(geom_dim, 32), nn.ReLU(),
                                  nn.Linear(32, 32), nn.ReLU())
        self.delta = nn.Sequential(nn.Linear(D+32, D), nn.ReLU(), nn.Linear(D,D))

    def forward(self, h, z):  # both [B,M,*], B=1
        g = self.geom(z)
        return h + self.delta(torch.cat([h, g], dim=-1))

# h = e0_model.encode_nodes(xyz, normals)
# h_fused = fusion(h, geom_scaled_masked)
# embedding, type_logits, param_pred = e0_model.predict_heads(h_fused)
```

No geometry values may be used for kNN or pooling in the E0 backbone in the primary late-fusion variants. With fixed weights and XYZ/normal inputs, changing `geom` must leave the pre-fusion shared tensor and all DGCNN neighbor indices identical. After training, different variants may of course learn different backbone features and dynamic graphs through gradients; this is not a test failure.

### 7.2 Capacity control (E1-05)

Use the *identical* late-fusion network, initializers, tensor shapes and training protocol as E1-04, but force the nine geometry inputs to zero after scaling. The MLP still has biases and the fusion residual still transforms H. This controls nominal parameter count and topology, though constant-input branch weights may not receive informative gradients; it does not prove perfect equality of effective capacity. Compare both E1-04 vs E1-05 and E1-04 vs E0 to make this distinction explicit.

### 7.3 Optional early fusion (E1-06)

Feed concatenated `[XYZ, normal, standardized geometry]` (15 channels) into a modified E0 EdgeConv stack. The first graph must still be constructed from XYZ + normal only under the frozen E0 metric; pass the selected indices to the wider first EdgeConv and build its edge features from all 15 channels. If E0 uses concatenated `(x_j-x_i,x_i)`, the first EdgeConv receives 30 instead of 12 channels. Later graphs use learned features as usual. Preserve E0 shared feature/head widths and disable the late fusion branch in E1-06.

Do not pass 15 channels to a legacy helper that interprets channels 3:6 as normals and accidentally changes the distance calculation. Test first-layer indices against E0. Report changes in parameter count and runtime; this is a fusion-location comparison, not a strictly matched-capacity comparison. Geometry-aware first-neighbor metrics are out of scope unless given a separate ID and hypothesis.

### 7.4 Outputs and checkpoint compatibility

- `embedding[1,M,128]`, `type_logits[1,M,C]` (normally C=10 in E0), `param_pred[1,M,22]`; exact E0 output order and conventions.
- Preserve analytic slices: sphere ID 5 `[0:4]`, plane ID 1 `[4:8]`, cylinder ID 4 `[8:15]`, cone ID 3 `[15:22]`, subject to verified E0 conventions. Do not add B-spline parameter regression.
- E0 checkpoints must still load and evaluate without a geometry input or new scaler. E1 checkpoints must record architecture variant, feature mask/schema, scaler digest and frozen parent protocol. Reject mismatches loudly.
- Train from scratch, rather than warm-starting E1 from a trained E0 checkpoint, for the main controlled study. A later transfer-learning variant must have a separate ID and equivalent fine-tuned control.

## 8. Training objectives and controlled protocol

### 8.1 Losses (unchanged from frozen E0)

$$L=L_{pull}+L_{push}+\lambda_t L_{type}+\lambda_p L_{param}.$$

Use the existing `utils/sp_losses.py` or its verified successor. E0-01 used hinge margins 0.5 and 1.5, type weight 1.0 and parameter weight 0.1. Preserve the actual frozen E0 values and reductions, including active analytic slices, supervision masks, empty-loss handling, and gradient accumulation. Do not copy upstream loss code if the E0 implementation already fixes its behavior.

If the frozen parent is uniform, use the same equal-node reductions, instance-average pull, and distinct-instance-pair push. If it is count weighted, preserve the E0-02 weighted centers, pull, type and parameter reductions and unweighted distinct-instance-pair push. The new input `log_point_count` does not independently modify supervision. Do not add a curvature loss, normal loss, graph loss or auxiliary reconstruction target. Masked nodes still contribute to the graph and feature computation.

### 8.2 Common training configuration

The E0-01 plan proposed the settings below, and the E0-02 plan requires copying the completed baseline protocol. **The exact saved E0 reference configuration takes precedence over this historical starting table.** Record any mismatch and its reason before launching the comparison.

| Setting | Historical E0-01 plan / starting reference |
|---|---|
| Input | Centroid XYZ + aggregated normal, plus E1 masked geometry |
| Backbone | Variable-size DGCNN |
| Neighborhood | k=8 capped by node count; freeze selected E0 k |
| Output | 128 embedding, 10 type logits (verify), 22 parameters |
| Optimizer | Adam; initial LR 0.001; weight decay 0 |
| Batching | One CAD object; accumulation over 8 contributing objects |
| Augmentation | Disabled |
| Seed | 42 for pilot/first comparison; 123, 3407 for multi-seed confirmation |
| Training budget | Completed E0-01 full run: 150 epochs; reproduce saved schedule and stopping/selection rules |
| Loss masks and weighting | Inherit from frozen parent |
| Validation | Same saved selection subset, cadence and full-validation confirmation |
| Clustering | Existing raw embedding Euclidean mean shift, or exact frozen parent policy |
| Bandwidth grid | [0.3, 0.5, 0.7, 0.85, 1.0, 1.3] in E0 plans; verify actual saved grid |

Use the same object order for a given seed across variants where practicable. Separate RNG streams for initialization, data ordering and any stochastic training operations, so adding a module does not unintentionally alter the sample order. Log optimizer steps, LR, epoch count, accumulation tails, mask coverage and valid object counts. New layers receive gradients through the existing three heads. Do not freeze the backbone for the primary runs.

Use pilot runs only to catch numerical or integration issues. If a necessary common protocol change is discovered, apply it consistently to all compared models and rerun affected references or label the comparisons non-equivalent. Do not optimize the training budget separately for each feature family using test metrics. The main comparison can use the actual E0 selection/stopping protocol even when it differs from the original written plan.

### 8.3 Checkpoint and bandwidth selection

- Use the exact same saved validation-selection IDs, cadence, bandwidth grid, clustering implementation and mean-IoU scoring as the frozen E0 protocol. If the E0 reference used a 100-object selection subset, reuse that fixed subset and confirm the selected checkpoint on all 3,999 validation objects (or verified frozen count).
- Select each E1 variant's **own** checkpoint and one global bandwidth by maximum selection validation matched mIoU; use the frozen tie rule (historically earliest epoch, then lowest bandwidth). Do not use a per-object bandwidth or ground-truth cluster count.
- Save every sweep and the selected pair. Replay it independently with the saved config and scaler. Compare the parent using its own previously selected pair. As a secondary diagnostic, report E1 performance with the parent's bandwidth held fixed on validation to distinguish representation gains from bandwidth recalibration.
- Freeze all feature definitions, selection and ranking decisions before held-out evaluation. Test can be reported for predeclared variants after selection, but may not be used to select the E1 parent for E2. If test has already been used repeatedly during E0 development, disclose that limitation rather than presenting it as an untouched blind test.

### 8.4 Computational setup

Reuse the actual working environment and Slurm conventions. E0-01 plan named `hpnet_l40s`; confirm the environment, installed PyTorch, CUDA, GPU partition, QoS, available data paths, and scheduler settings. Request one L40S (or the same model of GPU used by E0) for training; use CPU workers for feature extraction. Size resources from a smoke job, not from assumptions. Preserve host/GPU identity and software versions in provenance. Do not upgrade dependencies just to implement E1 without documenting and approving the change.

## 9. Individual experiment implementation plans

### E1-00 — Geometry extraction and audit

**Prefix:** `e1_00_geometry_audit`  
**Question:** Are point-derived geometric features correctly calculated and reliable across the existing fixed partition?

**Implementation:** build the v1 extractor, cache, train-only scaler and diagnostics (Sections 4–6). Reuse original aligned coordinates, normals and `point2sp`. Confirm every geometry row belongs to its original E0 node. Include full-coverage and synthetic geometric checks. Use CPU, no neural training.

**Outputs:** cache, manifests, schema, scaler, audit report, plots, timing and failed-record list. Report distributions by region size; identify features that are almost constant or strongly correlated. Do not remove any planned feature just because it has low correlation with a label; this decision would change the experiment.

**Completion:** verified finite cache for all frozen objects, deterministic replay, no leakage, no changed partition, unit tests passed.

### E1-01 — PCA family only

**Prefix:** `e1_01_pca_late`  
**Features:** E0 six channels + seven PCA features; nine-slot input mask P, normal dispersion and count slots zero.  
**Architecture:** common late fusion, all three E0 heads. Train from scratch.

**Question:** Does internal point distribution improve segmentation beyond centroid and mean normal? Compare with E1-05 and frozen E0. Evaluate type-specific gains, especially planes versus curved primitives, and performance on low-support and degenerate regions. PCA of a small patch can be nearly planar even for a cylinder; report this rather than treating PCA ratios as exact primitive indicators.

**Acceptance:** standard pipeline gates; changing masked N/S channels does not change outputs; same architecture parameter count as E1-04/05. Report paired per-object differences and feature audits.

### E1-02 — Normal variation only

**Prefix:** `e1_02_normalvar_late`  
**Features:** E0 six + mean angular deviation of member normals; mask N.  
**Architecture:** common late fusion, same training protocol.

**Question:** Does internal normal variation provide information lost by average normals? Compare with E1-05, particularly cylinders, spheres, cones and B-splines versus planes. Examine fallback-normal and low-support examples and whether noisy or impure patches have unusually high deviation. Keep oriented-normal convention fixed; sign-invariant normal variation is a later robustness variant.

**Acceptance:** angular tests pass, units documented, normal fallback behavior matches E0; P/S masked. Record primitive-type and instance results separately.

### E1-03 — Point count as an input

**Prefix:** `e1_03_size_late`  
**Features:** E0 six + log(1+member count); mask S.  
**Architecture:** common late fusion.

**Question:** Does explicit region support help segmentation? This is not E0-02: E0-02 changes loss weighting, whereas E1-03 changes only the forward input. If the parent is E0-02, weighting remains active for both E1-03 and its controls.

**Analysis:** compare small-instance recall and largest-node-share groups; inspect effects on unusually large or tiny superpoints. Do not assume point count is physical area, particularly for later nonuniform bridge scans.

**Acceptance:** counts match the exact mapping; P/N masked; loss policy unchanged; count-based weighting tests remain valid.

### E1-04 — Full geometric representation (main E1 model)

**Prefix:** `e1_04_allgeom_late`  
**Features:** all nine P/N/S channels, combined with XYZ and aggregated normal (15 informative inputs).  
**Architecture:** common late fusion; same output heads and training budget.

**Question:** Are the geometry families complementary? Compare with frozen E0, E1-05, and E1-01/02/03. Report the full result even if the single-family models perform better. Track whether improvements arise mainly from type classification or from improved semantic clustering; parameter regression should be examined too because E2 depends on predicted primitive geometry.

**Acceptance:** full pipeline replay, parameter and feature provenance, full validation and held-out reports under frozen protocol. Run a feature-mask test to show that extra geometry can affect the fused output without entering the pre-fusion graph.

### E1-05 — Architecture/capacity control

**Prefix:** `e1_05_fusion_control`  
**Features:** E0 six, geometry branch receives nine exact zeros for every node.  
**Architecture:** same parameters/topology as E1-04; train from scratch.

**Question:** Do extra neural layers alone explain apparent improvements? This is a mandatory control for claiming gains from the added geometric information. Compare E1-05 with frozen E0 and E1-04 with E1-05. A gain of E1-04 over E0 but not over E1-05 is weak evidence for the feature hypothesis.

**Acceptance:** matched parameter count, shared initialization policy, all geometry channels masked regardless of raw cache values, no extra node information. Log that constant inputs reduce effective capacity of part of the branch despite matched nominal parameters.

### E1-06 — Early fusion (optional)

**Prefix:** `e1_06_allgeom_early`  
**Features:** all nine P/N/S concatenated with E0 six at the first EdgeConv.  
**Architecture:** widen first EdgeConv input; use XYZ/normal-only first kNN; preserve later dynamic graphs and head widths; no late branch.

**Question:** Is it better for geometry to influence neighborhood feature extraction early rather than being fused just before the heads? Compare with E1-04, including parameter counts and runtime. Later learned-space graphs can differ. This is intentionally a different integration architecture, so do not claim a pure feature-only comparison.

**Acceptance:** first graph indices are identical to E0 with fixed geometric inputs; output shapes and node order preserved; legacy E0 path unaffected.

### E1-07 — Local-scale surface variation (optional, after primary study)

**Prefix:** `e1_07_allgeom_multiscale_late`  
**Motivation:** whole-superpoint PCA conflates curvature and patch extent. Add summaries of point-level local surface variation at two fixed neighborhood scales without introducing point nodes in the trainable model.

For each original member point p, use the k nearest **other member points** plus p itself within the same superpoint. Cap k by member count minus one; exclude self explicitly, retain deterministic tie handling. The primary proposal is k=8 and 24, evaluated only on nodes with adequate support. Compute local covariance and surface variation `lambda_min / trace` with the same degeneracy convention. Aggregate the mean and population standard deviation at each scale within the superpoint, adding four channels:

```text
[mean_sv_k8, std_sv_k8, mean_sv_k24, std_sv_k24]
```

These are local PCA curvature *proxies*, not principal curvatures. For a meaningful scale require at least three distinct finite points in the local support and nondegenerate covariance trace. Use documented validity thresholds; exclude invalid local estimates when aggregating and log support fractions. When no valid estimate exists for a node/scale, mark missing, fit the new channel scaler on valid training estimates only, and use neutral zero after scaling. Do not silently interpret missing estimates as perfectly flat. Treat the two scales as potentially identical in very small superpoints and report the fraction. No cross-superpoint edges; that belongs to E3.

Use a new feature schema, 13-slot geometry MLP, train-only scaler and a capacity-matched `e1_07_allgeom_multiscale_late_localoff` control (same 13 slots, last four zero). Treat them as two run variants under E1-07. Compare against both E1-04 and localoff. If local variation motivates a future quadratic surface fit or principal-curvature experiment, name it separately rather than silently changing the formula.

**Acceptance:** deterministic point-neighborhood extraction, no cross-membership edges, finite/imputed features, synthetic planar versus curved patch test (with matched scales and sampling), support counts and preprocessing overhead reported. No mandatory training before the E1 primary models are complete.

## 10. Evaluation and reporting (same semantics as E0)

### 10.1 Predictions and scoring

At inference, only the permitted geometry tensors reach the model. Cluster the learned 128D embeddings using the existing MeanShift implementation and frozen normalization policy. In E0-01 the starting policy was raw embeddings with Euclidean distance and `bin_seeding=False`; verify actual completed protocol. No GT or analytic parameter predictions may affect clustering in E1.

```python
pred_sp_instance = cluster(embedding, bandwidth=selected_bandwidth)
pred_sp_type = type_logits.argmax(axis=-1)
pred_point_instance = pred_sp_instance[point2sp]
pred_point_type = pred_sp_type[point2sp]
```

Reuse E0's full-point evaluator, not the upstream sampled-point metric. The E0 plans specify rectangular Hungarian matching maximizing total IoU, unmatched GT instances scored zero, every nonnegative original instance included (including small instances), negative GT points masked, and equal-object averaging of per-object instance means. Verify these details against actual code; do not silently modify E0 metrics. Preserve surplus cluster accounting, raw primitive ID mapping, point-type accuracy on known valid GT labels and empty-GT handling. Keep E0-01/E0-02 and E1 metrics comparable; any additional metric must be separately named and calculated on all reference models.

$$IoU(P_j,G_k)=\frac{|P_j\cap G_k|}{|P_j\cup G_k|},\qquad
mIoU_o=\frac{1}{K_o}\sum_{k=1}^{K_o}IoU(P_{\pi(k)},G_k),$$

with zero for unmatched GT, followed by equal-object mean over evaluable CAD objects. This is not the same as point-type accuracy, semantic class mIoU, or the upstream metric that may use a different matching/filtering convention. Label the metric clearly. Do not compare the historical 61.73% directly to HPNet's published Seg-IoU as if the protocols were identical.

### 10.2 Required metrics

| Metric | Reporting rule |
|---|---|
| Point-level matched instance mIoU | Primary, selection/full validation/test separately |
| Point-wise primitive-type accuracy | Existing E0 known-type policy; report denominators |
| Per-type instance IoU | Same E0 aggregation/type mapping; counts by primitive type |
| Small-instance recall | Matched IoU >= 0.5; GT instances touching 1, 2, 3–5, >5 SPs |
| Split/merge diagnostics, cluster counts | Same definitions for reference and variants |
| Pull, push, type, param losses | Same reductions; compare validation components as well as training curves |
| Analytic parameter quality | Existing loss and per-type valid support; optional geometry-only residual diagnostic evaluated separately |
| Point-weighted purity / partition accuracy ceiling | Reuse E0 audit; never call it an mIoU ceiling |
| Efficiency | Synchronized forward GPU time, end-to-end time with stated I/O/export scope, peak allocated GPU memory |
| Additional E1 overhead | Offline feature extraction CPU time, cache size, read overhead, optional cold-start inference time |

For parameter quality, avoid drawing conclusions solely from MSE on geometric parameters with equivalent sign/axis representations. If adding a residual diagnostic for predicted planes/spheres/cylinders/cones, use the frozen E0 parameter convention, evaluate on original member points and report the validity/coverage and units. Do not use that diagnostic to alter clustering or add E2 functionality. Optional diagnostic only; not a new loss or primary selection metric.

### 10.3 Paired comparisons and scientific interpretation

Join runs by split and original object ID, per-instance records by object + original GT ID. Verify identical GT support and partition ceiling. Report signed percentage-point differences and paired per-object distributions, not only aggregate mIoU. Compare object groups by number of superpoints, SP size, purity and primitive category. Use the existing E0-02 largest-node-share grouping if applicable (`max(sp_size)/sum(sp_size)`, train-set 90th percentile threshold), and use the exact same threshold in every compared model.

Use seed 42 for initial comparisons. For a stronger claim, repeat the frozen parent, E1-04, E1-05 and any selected best single-family model under seeds 123 and 3407 (reuse existing compatible runs if available). Report per-seed scores, mean ± sample standard deviation, and paired seed differences. Single-seed results must be identified as such. Optional paired bootstrap over objects can quantify object-level variability, but is not a substitute for seed variability. No p-values or claims of statistical significance without an explicit method and assumptions.

### 10.4 Tables and figures

Maintain a machine-readable run registry and the following report table (values below are placeholders; never invent metrics):

| Experiment | Parent | Seed(s) | Selection mIoU | Full-val mIoU | Test mIoU | Test type acc. | Params | Forward ms | E2E ms | GPU MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen E0 | — | — | — | — | — | — | — | — | — | — |
| E1-05 control | — | — | — | — | — | — | — | — | — | — |
| E1-01 PCA | — | — | — | — | — | — | — | — | — | — |
| E1-02 normals | — | — | — | — | — | — | — | — | — | — |
| E1-03 size | — | — | — | — | — | — | — | — | — | — |
| E1-04 all | — | — | — | — | — | — | — | — | — | — |
| E1-06 early (optional) | — | — | — | — | — | — | — | — | — | — |
| E1-07 local (optional) | — | — | — | — | — | — | — | — | — | — |

Required figures: training/validation curves with selected checkpoint; feature histograms and correlations; per-type instance IoU; recall by SP support; paired mIoU differences versus parent and control; mIoU versus purity and SP count; runtime/memory comparison. Export the same representative original point clouds for all compared methods with GT, original SP partition, instance predictions and type predictions. Use stable object IDs and colors across comparisons. Include fixed representative examples and, separately, largest paired gains and losses; do not cherry-pick only successful cases.

## 11. Proposed integration files, config and launcher

Paths are suggestions based on E0 plans. Prefer the actual common E0 runner and its config/parser rather than creating duplicate training and evaluation pipelines. Confirm names and APIs in the repository before implementing.

| Path | Responsibility |
|---|---|
| `utils/sp_geometric_features.py` | Pure label-independent geometry functions; schema v1 and optional v2 |
| `scripts/prepare_sp_e1_features.py` | Frozen-manifest feature extraction, resume, audit, scaler fit |
| `utils/sp_feature_cache.py` | Cache validation and scaler transform (or extend existing E0 cache module) |
| `dataloader/SuperpointABCDataset.py` / `scripts/sp_e0_data.py` | Optional geometry cache access without changing E0 records |
| `models/sp_dgcnn.py` | Narrow shared-feature/head interface preserving old forward behavior |
| `models/sp_geom_fusion.py` | Late fusion wrapper, optional early variant |
| `scripts/train_sp_e0.py`, `scripts/evaluate_sp_e0.py` | Extend common runners with E1 configuration/model factory, or use thin E1 wrappers |
| `utils/sp_losses.py`, `utils/sp_clustering.py`, `utils/sp_metrics.py` | Reuse unchanged; regression tests required if any change unavoidable |
| `configs/e1/` | One config per named variant; inherit/copy frozen E0 config |
| `tests/test_sp_geometric_features.py` | Analytic geometry, degeneracy and invariance fixtures |
| `tests/test_sp_feature_cache.py` | Alignment, source hashes, training-only scaling, mask tests |
| `tests/test_sp_geom_fusion.py` | Model and gradient tests, graph invariance, E0 replay |
| `run_e1_geometry_audit.sh`, `run_e1.sh` | CPU prep and configurable Slurm jobs |
| `EXPERIMENTS.md`, `docs/E1_Implementation_Plan.md` | Tracker and actual implementation notes |
| `results/e1/` | Immutable run reports and reference lock |

### 11.1 Example experiment configuration (adapt keys to actual parser)

```yaml
experiment_id: E1-04
run_prefix: e1_04_allgeom_late
parent_protocol: results/e1/reference_lock.json
# Inherit exact E0 protocol, manifests, optimizer, loss and evaluator.
data:
  geometry_cache: data_cache/e1/geom_v1
  geometry_schema: geom_v1
  scaler: results/e1/e1_00_geometry_audit/train_scaler.json
model:
  geometry_fusion: late_residual
  geometry_dim: 9
  geometry_hidden: 32
  feature_mask: [1, 1, 1, 1, 1, 1, 1, 1, 1]
  # D comes from verified E0 shared feature width.
postprocessing:
  use_semantic: true
  use_consistency: false
  use_smoothness: false
training:
  seed: 42
  # Inherit remaining settings; do not silently use new defaults.
```

`E1-05` differs only in the feature mask and experiment identity; E1-01–03 use masks in Section 4.5. Implement config resolution explicitly and save a fully resolved config with inherited fields expanded. Check that the only primary variant differences are declared identity and mask. All E1-01–05 share model architecture settings. Reference E0 vs E1 includes the intentional fusion module addition.

### 11.2 Proposed command interface

The following are implementation targets, not claims that these commands already exist. Agents should adapt them to the existing E0 launcher and report exact runnable commands after implementation. Never launch expensive jobs merely because a command is listed.

```bash
# From repository root, after approval for edits:
bash run_e1_geometry_audit.sh test
bash run_e1_geometry_audit.sh smoke
bash run_e1_geometry_audit.sh full

bash run_e1.sh E1-05 test
bash run_e1.sh E1-04 overfit-one
bash run_e1.sh E1-04 overfit-ten
bash run_e1.sh E1-04 smoke
bash run_e1.sh E1-05 pilot --seed 42
bash run_e1.sh E1-04 pilot --seed 42
bash run_e1.sh E1-01 full --seed 42
bash run_e1.sh E1-02 full --seed 42
bash run_e1.sh E1-03 full --seed 42
bash run_e1.sh E1-04 full --seed 42
bash run_e1.sh E1-05 full --seed 42
# After validation selection and protocol lock:
bash run_e1.sh E1-04 evaluate --checkpoint <selected_path> --split test
```

If E0's workflow uses `sbatch` directly, follow that pattern. Create log directories before submission; avoid job output collisions. Ensure launcher validates environment and data roots, resolves experiment IDs to explicit configs, records queued/running/completed/failed status, preserves exit codes and writes reproducible command lines. Resume only if optimizer, scheduler, RNG, config, scaler and checkpoint state match.

### 11.3 Artifact layout

```text
results/e1/
  reference_lock.json
  REFERENCE_DECISION.md
  e1_00_geometry_audit/
    AUDIT.md
    summary.json
    cache_manifest.csv
    feature_schema.json
    train_scaler.json
    figures/
  e1_04_allgeom_late/seed_42/full-<job-id>/
    resolved_config.yaml
    provenance.json
    manifests/
    training.csv
    validation_sweep.csv
    selection.json
    checkpoint.*
    full_validation/
    held_out_test/
    figures/
    REPORT.md
  E1_COMPARISON.csv
  E1_FINAL_REPORT.md
```

For every run record reference lock hash, source snapshot/commit, dirty-tree provenance, dataset and cache digests, scaler hash, architecture, mask, actual parameter count, environment, seed, optimizer steps, LR schedule, selection and metrics, prediction exports and timing definitions. Ensure evaluation reads the saved protocol, not whichever config is currently in the working tree. Keep pilot and full outputs separate. Record unexecuted tests explicitly.

## 12. Tests and acceptance gates

### 12.1 Geometry and feature correctness

- [ ] Singleton, duplicate points, collinear, symmetric planar grid and symmetric 3D fixture: expected eigenvalues/ratios and finite results.
- [ ] For nondegenerate shapes: covariance symmetric PSD, eigenvalues descending, trace equals sum of variances, ratios within defined bounds, L+P+S approximately 1.
- [ ] Translation and rigid rotation of member coordinates preserve covariance eigenvalues/ratios; joint rigid rotation of points and normals preserves normal variation. Scaling coordinates by factor a multiplies eigenvalues by a^2; ratios unchanged. These are unit tests, not augmentation changes.
- [ ] Normal tests: equal normals produce angle 0; known angles yield expected radians; opposite/canceling normals handled with documented fallback, invalid support handled explicitly.
- [ ] Joint row permutation of P, normals and point2sp does not change node features within tolerance; node-ID permutation permutes output feature rows correspondingly.
- [ ] Point count equals bincount; raw feature names/order/dtypes match schema; no mutation of original or prepared files.
- [ ] Changing GT instance/type/parameter labels and purity while keeping geometry fixed leaves computed features and inference outputs unchanged.
- [ ] If optional multiscale is enabled: local k cap, missing-support flags, no outside-SP neighbors, deterministic row mapping, planar/curved sanity fixtures.

### 12.2 Scaler and cache tests

- [ ] Synthetic training fixture matches analytical mean/std; constant-channel policy finite; no fit during val/test transform.
- [ ] Alter validation/test raw data and show the saved training scaler is unchanged. Confirm training-manifest checksum and fit counts.
- [ ] Masked feature slots are exact zeros after transform. Raw masked value changes do not influence output with fixed weights.
- [ ] Wrong source/partition hash, schema version, node count, row order or missing file fails explicitly. Cached and uncached results equivalent.
- [ ] Re-run extraction/scaler fit with identical inputs and verify output data/hash parity within declared numeric/serialization tolerance. Avoid using timestamps as part of content identity.

### 12.3 Model and training tests

- [ ] Old E0 checkpoint loads; refactor preserves its predictions, losses and clustering on a fixed sample. Legacy point-level path unaffected.
- [ ] Forward/backward for M=1,2,5,20,37,100 and a real large object; shapes `[1,M,128]`, `[1,M,C]`, `[1,M,22]`, all outputs finite, exact order. No BatchNorm singleton failure.
- [ ] E1-01–05 have equal nominal parameter counts and same topology. With fixed weights, changing geometry leaves pre-fusion DGCNN features and indices identical.
- [ ] Active channels can change fused feature/predictions on a nondegenerate fixture; new branch and shared backbone have finite gradients in a real-object training step. All-zero control need not produce nonzero gradient on every geometry input weight.
- [ ] Masking targets does not remove nodes from input/graph; loss weighting and masks unchanged; reuse E0 tests for empty analytic targets, single instances, accumulation tails and all-masked windows.
- [ ] If early fusion enabled, widened first convolution works and first kNN indices match frozen E0 rule for fixed inputs.
- [ ] Checkpoint reload reproduces predictions with stored scaler/mask; mismatches rejected; standalone evaluator works on both E0 and E1.

### 12.4 Integration stages

| Gate | Required demonstration before proceeding |
|---|---|
| A — Reference lock | Verified actual E0 parent, saved config/manifests, validation replay |
| B — E1-00 | Full cache/scaler audit, tests, source alignment and coverage |
| C — Model | E0 parity, geometry unit tests, forward/backward, capacity control |
| D — Small runs | Fixed one-object and ten-object overfit with loss improvement and meaningful embedding separation; inspect any failure before scaling |
| E — Smoke | Saved config, Slurm/environment, cache, train/val/eval, checkpoint/scaler replay and exported predictions |
| F — Pilot | E1-04 and E1-05 on same fixed protocol; finite stable training, runtime estimate; no held-out tuning |
| G — Primary study | E1-01–05 full paired comparison, full validation confirmation, frozen held-out reporting |
| H — Final | Multi-seed confirmation where feasible, optional variants clearly separate, research report and E2 handoff |

For overfit diagnostics, use same selected E0 training IDs if suitable, at least two eligible primitive instances in the one-object check, varying node counts in the ten-object check. Save initialization and final metrics using the same diagnostic bandwidth/grid. There is no arbitrary minimum E1 mIoU. A valid result can be worse than E0; distinguish scientific regression from a software bug.

## 13. Coding-agent task decomposition and ready-to-use prompts

Give the agent this entire Markdown file and the actual repository context. Execute the following prompts sequentially; do not instruct a single agent to change every module and start every job simultaneously. Each task has a bounded deliverable and handoff. For read-only or coding tasks, no full GPU job is authorized by the prompt alone.

### Agent Task A — Repository reconnaissance and E0 reference lock (read-only first)

> Read this E1 specification and inspect the current HPNet_GIA working tree, E0 experiment configs, completed result artifacts and tracker. Do not edit code or launch jobs initially. Identify actual file paths and model interfaces, dataset keys, cache scheme, shared feature width, loss weighting/masks, kNN, evaluation definitions, saved split checksums, and completed E0 validation scores. Recommend and justify a single XYZ+normal DGCNN parent based on validation only. Verify historical E0-01 job 4372 artifacts if available. List any conflicts with this spec and propose a narrow implementation plan. After approval, create the reference lock and run a fixed-subset checkpoint parity check. Report actual commands and results. Do not touch held-out test selection.

### Agent Task B — E1-00 feature engineering and audit

> Implement the label-independent v1 P/N/S extractor using original aligned member points, normals and point2sp. Reuse E0 coordinate/normal conventions and HDF5 adapter, with an additive restartable sidecar cache. Implement training-only streaming normalization, schema/digest checks and diagnostics. Add analytic geometry, permutation, degeneracy, scaler and leakage tests. First run unit tests and a small CPU smoke extraction; report timing, expected storage and proposed full-audit command. Run full extraction only with approval. Produce E1-00 audit artifacts and explicitly confirm no partition, labels, or E0 files were modified.

### Agent Task C — Common late fusion and E0 regression

> Implement E1 late residual fusion in the actual E0 model and common runner, using the nine-slot feature mask, 32D geometry MLP and unchanged E0 heads/losses. Preserve E0's forward/checkpoint path; prove replay parity on a fixed sample. Add E1-01–05 configs derived from the reference lock. Test variable M, singleton, node order, feature-mask invariance, pre-fusion graph invariance, matched parameter counts, backward and checkpoint/scaler compatibility. Do not implement E2/E3/E4 or change training/evaluation semantics. Stop with a code diff and test report; no full training.

### Agent Task D — Training and validation integration

> Wire the E1 feature cache, scaler, masks, model factory and saved protocol into the existing E0 train/evaluation workflow. Keep the point-level metric implementation and bandwidth-selection policy unchanged. Implement launch commands and unique artifact directories. Run one-object and ten-object overfit tests and a short train-to-validation smoke job (with approval if scheduler resources are required). Verify checkpoint reload, selection replay, point2sp expansion, mask coverage and prediction exports. Report failures and exact commands; do not start all full jobs.

### Agent Task E — Paired pilot and primary ablations

> With the approved frozen E0 reference and E1-00–04 integration gates passed, run E1-05 and E1-04 paired pilots under the same seed/protocol. Check training stability, runtime and gradient behavior. Once the protocol is frozen and full training is approved, execute E1-01, E1-02, E1-03, E1-04 and E1-05, one named configuration per run, with identical data and training settings. Select checkpoints and bandwidths by validation only and replay each selection. Produce paired full-validation comparison and predeclare the final test evaluation. Do not tune against test. Keep failed runs and deviations in the tracker.

### Agent Task F — Results, confirmation and E2 handoff

> Evaluate selected frozen runs on the held-out split under the same evaluator. Join E0/E1 outputs by original object/GT ID, report all metrics, paired differences, support-bin recall, primitive-type performance, parameter diagnostics, plots and efficiency including preprocessing cost. Distinguish E1-04 vs E0 from E1-04 vs E1-05. Repeat selected comparisons across available predeclared seeds after approval. Keep optional E1-06/07 separate and add only if motivated by validation results or the predeclared hypothesis. Write E1_FINAL_REPORT.md and freeze the E1 parent for E2 using validation and documented tradeoffs, not test scores. Explain any unresolved blockers and mark NOT RUN checks.

### Optional Agent Task G — Early or local-scale extension

> Implement only the approved optional experiment (E1-06 early fusion or E1-07 multiscale and its localoff control). Read its mathematical definition and tests; preserve the primary E1 models. Give it its permanent prefix and unique configs, document architecture/parameter count or feature schema changes, run targeted tests and smoke before training. Compare with E1-04 and relevant matched controls. Do not conflate E1 local statistics with E3 cross-superpoint edges.

## 14. Agent completion report template

```markdown
# Milestone [A/B/C/D/E/F/G] — [title]

- Status: PASS / PARTIAL / FAIL / NOT RUN
- Experiment IDs and run IDs:
- Repository branch / commit / working-tree status:
- Frozen E0 reference and reference-lock digest:
- Actual files added/changed:
- Config, data manifests, feature schema and scaler digests:
- Decisions and differences from specification:
- Commands executed (including Slurm job IDs):
- Test and integration results, with PASS/FAIL counts:
- Metrics (selection, full validation, held-out only when authorized):
- Runtime, memory and cache/preprocessing overhead:
- Artifacts and report paths:
- Unexecuted checks, reason and exact command:
- Known limitations, failures and next required task:
```

## 15. Exit criteria and preparation for E2

E1 is complete when the frozen E0 reference is verified, all primary variants E1-01–05 have comparable results, the geometry cache/scaler is reproducible, and the report answers whether each feature family adds useful information. Optional E1-06/07 may be deferred. Confirm whether additional geometry improves instance embeddings, type and parameter predictions, or neither; report whether improvements justify preprocessing and model overhead. Explicitly discuss impurity and low-support regions: no handcrafted features can remove the point-label ceiling imposed by a hard fixed partition.

Choose the E2 parent on validation from the completed E1 models (and E0 if no E1 variant justifies adoption). Record its architecture, mask, scaler, checkpoint, bandwidth, validation results and cost tradeoffs. Preserve all original points, normals and mapping for E2 superpoint-to-primitive compatibility and E3 boundary graphs. Optional raw covariance moments may support an efficient analytic plane residual in E2, but no consistency matrix should be constructed as part of E1.

**Scientific conclusion to aim for:** demonstrate with controlled evidence whether the original member points contain valuable information that can be retained as a compact superpoint descriptor while keeping one node per superpoint. If the gain is small or absent, that is a reason to investigate primitive-aware consistency or boundary relationships in E2/E3, not to silently alter E1's design.

## 16. References and design provenance

- Internal: `HPNet_E0_Superpoint_Implementation_Spec.md` (v1.0, 2026-11-20); E0-01 and E0-02 implementation plans and actual completed run artifacts. The E0-02 plan records E0-01 full job 4372 and its historical validation/test metrics. Current E0 winner must be verified by the agent.
- Yan et al., *HPNet: Deep Primitive Segmentation Using Hybrid Representations*, ICCV 2021: https://arxiv.org/abs/2105.10620 ; upstream code: https://github.com/SimingYan/HPNet . E1 retains its supervised descriptor-learning principle and excludes spectral postprocessing.
- Landrieu and Simonovsky, *Large-scale Point Cloud Semantic Segmentation with Superpoint Graphs*, CVPR 2018: https://openaccess.thecvf.com/content_cvpr_2018/html/Landrieu_Large-Scale_Point_Cloud_CVPR_2018_paper.html . Motivation for compact geometric regions and region representations; its full graph architecture is not being reproduced in E1.
- Robert, Raguet and Landrieu, *Efficient 3D Semantic Segmentation with Superpoint Transformer*, ICCV 2023: https://arxiv.org/abs/2306.08045 . Motivation for efficient hierarchical superpoint representations; E1 does not implement SPT.
- Wang et al., *Dynamic Graph CNN for Learning on Point Clouds*: https://arxiv.org/abs/1801.07829 . DGCNN principle retained from E0.

The exact nine-channel feature schema, residual late-fusion module, mask-based capacity control, optional local-scale descriptors, run naming and selection rules are **proposed research decisions**, not claims that the cited papers used these exact choices. They are specified to make the experiment reproducible and interpretable.
