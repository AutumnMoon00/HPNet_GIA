# HPNet-GIA — Experiment E0: Superpoint-Only Baseline

**Status:** Implementation specification for coding agents  
**Version:** 1.0 · 2026-11-20  
**Project:** HPNet adaptation for primitive-instance segmentation using ABCParts superpoints  
**Repository:** `HPNet_GIA` (target working branch: inspect the currently checked-out experiment branch before proceeding)  
**Scope:** **E0 only**. E1 internal geometric descriptors, E2 geometric consistency, E3 boundary smoothness, and E4 graph learning are explicitly **out of scope**.

> **Primary research question:** Can HPNet learn useful primitive-instance embeddings when each input element is a graph-cut superpoint represented only by its centroid XYZ and aggregated surface normal?
>
> **Success means a reproducible, end-to-end baseline with credible point-level evaluation, not necessarily high mIoU.** The result is the reference for future E1–E4 ablations.

---

## 0. Instructions for coding agents (read first)

1. **Inspect before editing.** Confirm the active Git branch, working-tree status, actual repository layout, existing superpoint HDF5 schema, training/evaluation entry points, and installed Python/PyTorch environment. The architecture and file paths below are an integration target, **not evidence that every path exists in the user's current branch**.
2. **Never overwrite uncommitted work, reset branches, delete data, or push to GitHub without explicit approval.** Prefer additive files and narrow patches. Keep the original point-level HPNet pipeline runnable.
3. **Treat the prepared superpoint HDF5 files as the primary dataset.** Reuse their actual keys and naming conventions, including any current GEON-compatible conventions. Use a schema adapter rather than blindly rewriting all 32k files.
4. **No ground-truth leakage:** instance/type/parameter labels and purity are for losses and analysis only; they are **not** E0 model input. At test time only centroid XYZ and normal may enter the network.
5. **Implement one named experiment at a time.** E0-01 is the mandatory baseline. E0-02 onward are controlled ablations that must change only the parameter(s) listed in the experiment matrix.
6. **Use a common evaluation pipeline.** For each superpoint prediction, broadcast its predicted instance ID to all original member points; compute point-level metrics against original point-level labels. Do not score only centroids.
7. **Preserve reproducibility.** Record Git SHA, environment, configuration, seed, dataset manifests, label mapping, normalization statistics, selected checkpoint, clustering bandwidth, and timing definition.
8. **Do not claim a change was implemented or tested without running its unit/integration test.** If unable to execute, mark it `NOT RUN` and provide exact commands and blockers.
9. **Iterative handoff:** After each milestone, report files changed, tests run and results, known assumptions, blockers, and the next small task. Ask approval before broad refactors or destructive operations.

### Source code references (original upstream)

- [HPNet upstream repository](https://github.com/SimingYan/HPNet)
- [`dataloader/ABCDataset.py`](https://github.com/SimingYan/HPNet/blob/main/dataloader/ABCDataset.py) — original `points`, `normals`, `labels`, `prim`, `T_param` loading; filters original primitive instances with **more than 100 points**.
- [`models/dgcnn.py`](https://github.com/SimingYan/HPNet/blob/main/models/dgcnn.py) — DGCNN, XYZ+normal input, 7,000-element sampling, large kNN neighborhoods, and three heads.
- [`train.py`](https://github.com/SimingYan/HPNet/blob/main/train.py) — network forward, supervised losses, inference-time spectral postprocessing, mean-shift.
- [`utils/loss_utils.py`](https://github.com/SimingYan/HPNet/blob/main/utils/loss_utils.py) — embedding pull/push, type NLL, analytic primitive parameter loss, existing matching/mIoU.
- [`utils/abc_utils.py`](https://github.com/SimingYan/HPNet/blob/main/utils/abc_utils.py) — original affinity, entropy and mean-shift functions.
- [`trainer.py`](https://github.com/SimingYan/HPNet/blob/main/trainer.py), [`option.py`](https://github.com/SimingYan/HPNet/blob/main/option.py).

**Verification note:** These are verified behaviors of the original *public* repo. The current user's `HPNet_GIA` branch may already differ. Inspect and report actual code paths rather than automatically replacing them.

---

## 1. Precise scope, hypotheses, and exclusions

### What E0 **will** do

- One node per existing graph-cut superpoint; number of nodes `M` varies by CAD object.
- Node input: **centroid XYZ + one mean surface normal** → **6 channels** (except explicit XYZ-only ablation).
- A trainable HPNet-style backbone with **three output heads**, each predicting **per superpoint**:
  - descriptor `embedding`: `[M, 128]`;
  - primitive-type logits/log-probabilities: `[M, C]` (`C` follows repository mapping; upstream uses 10 output channels);
  - primitive parameters: `[M, 22]` (supervise only supported parameter slices).
- Supervised pull/push embedding loss, type classification loss, and primitive-parameter loss.
- **Inference:** cluster *learned semantic embeddings only* using mean shift; one predicted instance per superpoint.
- Broadcast superpoint predictions back to original points and evaluate on original ABCParts labels.
- Preserve member-point map and original points for future experiments but **do not feed** member-point geometry into E0.

### What E0 **will not** do

- No eigenvalue, curvature, planarity, count or other engineered geometry as model input (**E1**).
- No primitive-to-superpoint geometric consistency or spectral eigenvectors (**E2**).
- No point-boundary normal graph or smoothness spectral features (**E3**).
- No superpoint adjacency GNN, attention or learned edge head (**E4**).
- No use of GT instance labels/types/parameters to choose graph neighborhoods at inference.
- No joint/differentiable clustering loss; mean shift is evaluation/postprocessing only.
- No point-level refinement. The output remains **one instance label for each indivisible superpoint**.

### E0 hypotheses

- **H0a — feasibility:** Training, inference and full-point expansion work for variable-size superpoint objects without the upstream fixed 7,000-point assumption.
- **H0b — learning:** Learned superpoint embeddings separate primitive instances better than an untrained or geometric-only clustering sanity check.
- **H0c — weighting:** The effect of treating all superpoints equally differs from weighting supervision by the number of member points.
- **H0d — neighborhood sensitivity:** A very small superpoint set is sensitive to the DGCNN neighbor count.
- **H0e — label uncertainty:** Suppressing supervision from impure superpoints may help, but loses training samples.
- **H0f — input representation:** Normal channels and the backbone choice may materially affect E0 viability.

---

## 2. Named experiment registry (mandatory naming)

> Every run ID is permanent. **Never reuse an ID for a changed configuration.** A run is identified by `experiment_id + seed + Git SHA + config checksum`. All entries use exactly the same train/validation/test object splits.

| ID | Short name / run prefix | Input | Backbone | kNN | Supervision | Single change relative to E0-01 | Priority |
|---|---|---|---|---:|---|---|---|
| **E0-00** | `e0_00_data_audit` | N/A | N/A | N/A | N/A | Dataset audit + label/purity ceiling; **no training** | Mandatory first |
| **E0-01** | `e0_01_xyz_n_k8_uniform` | XYZ+normals | HPNet-style DGCNN | 8 | Majority labels; equal superpoint weights | **Canonical E0 baseline** | Mandatory |
| **E0-02** | `e0_02_xyz_n_k8_countweighted` | XYZ+normals | Same | 8 | Point-count-weighted per-node supervision | Weighting policy only | High |
| **E0-03** | `e0_03_xyz_n_k4_uniform` | XYZ+normals | Same | 4 | Same as E0-01 | k=4 instead of 8 | High |
| **E0-04** | `e0_04_xyz_n_k8_purity090` | XYZ+normals | Same | 8 | Mask nodes with purity < 0.90 | Purity masking only | High |
| **E0-05** | `e0_05_xyz_n_k8_purity095` | XYZ+normals | Same | 8 | Mask nodes with purity < 0.95 | Purity masking only | High |
| **E0-06** | `e0_06_xyz_only_k8_uniform` | XYZ only | Same architecture adapted to 3 channels | 8 | Same as E0-01 | Remove normals from input | Medium |
| **E0-07** | `e0_07_xyz_n_pointmlp_uniform` | XYZ+normals | Simple PointNet/shared-MLP baseline | N/A | Same as E0-01 | Alternative backbone; optional if sparse DGCNN is unstable | Optional |

### Controlled experiment rules

- For all `E0-01` through `E0-07`: same node centroids, same normal aggregation (where used), same label definitions, same data splits, same optimizer and loss coefficients, same augmentation policy, same checkpoint selection and evaluation metric.
- E0-02 changes **loss weighting**, not the input; the model must not receive `sp_size` as an input feature.
- E0-04 and E0-05 change **training supervision masking only**. Keep every node in the forward pass, and keep every original point in evaluation. They must not produce a pruned graph input.
- E0-03 changes only kNN count. All model depths/heads remain identical.
- E0-06 removes normal input from the model; normals may still be stored in HDF5 but cannot influence E0-06 graph construction or model forward.
- E0-07 is a fallback/extra baseline, not a replacement for E0-01.
- At minimum complete **E0-00, E0-01, E0-02 and E0-03** before proceeding to E1. If compute is available, complete the purity and normals ablations too.

**Suggested order:** E0-00 → E0-01 one-object overfit test → E0-01 full training → E0-02/E0-03 → E0-04/E0-05 → E0-06 → E0-07 if needed.

---

## 3. Required data contract and preparation

### 3.1 Object and array definitions

- `N`: original point count of the CAD object (often ~10,000 in ABCParts).
- `M`: **variable** number of graph-cut superpoints (perhaps 20–100 or more; **never assume a fixed value**).
- `point2sp[p]`: integer in `[0, M-1]`, identifying which superpoint contains the **p-th original point**. The position in the array is the original point's identity; an explicit point ID column is not required.
- `sp_members(i)`: indices for which `point2sp == i`.
- `sp_size[i]`: number of member points in superpoint `i`.

**Invariant:** `len(point2sp) == N`, every valid original point maps to exactly one superpoint, `sum(sp_size) == N`; IDs are contiguous after remapping, and `sp_size[i] >= 1`.

### 3.2 Logical fields (map to real HDF5 keys via an adapter)

This is a **logical schema**, not an assertion about field names in your current GEON-compatible H5 files. Preserve actual names when they already exist; document the mapping.

| Logical field | dtype / shape | Stored or derived? | Network input? |
|---|---|---|---|
| `points` | float32 `[N,3]` | Existing original H5 or source link | **No** (only used to derive centroids) |
| `normals` | float32 `[N,3]` | Existing original H5 or source link | **No** (used to derive means) |
| `labels` | int64 `[N]` | Original primitive-instance GT | No |
| `prim` | int64 `[N]` | Original primitive-type GT | No |
| `T_param` | float32 `[N,22]` | Original primitive parameters | No |
| `point2sp` | int64 `[N]` | Existing graph-cut partition | No |
| `sp_centroid` | float32 `[M,3]` | Computed mean of member XYZ | **Yes** |
| `sp_normal` | float32 `[M,3]` | Computed aggregate unit normal | **Yes** in XYZ+N variants |
| `sp_size` | int64 `[M]` | Member count | **No** (training/eval metadata) |
| `sp_instance_gt` | int64 `[M]` | Majority instance among members | No |
| `sp_type_gt` | int64 `[M]` | Type of selected majority instance | No |
| `sp_param_gt` | float32 `[M,22]` | Parameters of selected majority instance | No |
| `sp_purity` | float32 `[M]` | Fraction of points matching majority | No |
| `sp_label_valid` | bool `[M]` | Valid GT + optional purity criterion | No |
| `sp_param_valid` | bool `[M]` | Consistency/availability of parameter target | No |

Recommended strategy: keep source `.h5` records unchanged and add a derived superpoint `.h5` alongside each original object, with a reliable shared object name and/or explicit original-file link. If the existing superpoint H5 files already carry source point arrays, do not duplicate large arrays unless required by E0 evaluation or future E2/E3. **No ambiguous array ordering.**

### 3.3 Centroids

For superpoint `S_i`:

\[
\mathbf c_i=\frac{1}{|S_i|}\sum_{p\in S_i}\mathbf p.
\]

Ensure all experiments use the **same coordinate frame**. Follow the original dataset's existing normalization and any reference-frame conventions; document the choice. Do not independently center/scale every superpoint.

### 3.4 Mean normals and validity

For a consistently oriented surface-normal field:

\[
\bar{\mathbf n}_i=\frac{\sum_{p\in S_i}\mathbf n_p}{\|\sum_{p\in S_i}\mathbf n_p\|+\epsilon}.
\]

The source normals may not share consistent sign. Preprocessing requirements:

- Verify the norms of source normals and orientation consistency for representative objects.
- If consistent, compute normalized vector mean as above.
- If cancellation makes the result unreliable, use **a predeclared, deterministic fallback**: align member normal signs to a representative orientation before averaging, or use the principal axis of `sum(n n^T)` with a deterministic sign convention. Treat this as part of E0 preprocessing, **do not secretly change it between experiments**.
- Store a `sp_normal_valid` flag or an audit count; don't interpret a zero vector as an ordinary measured normal.
- Do not use primitive-type or instance GT to choose the representative normal orientation.
- Validate norm `≈1` for all nondegenerate output normals, and check for NaN/Inf.

### 3.5 Ground-truth labels from majority instance

For each superpoint:

\[
y_i = \operatorname*{argmax}_{k}\sum_{p\in S_i}\mathbb{1}[I_p=k],\qquad
q_i=\frac{\#\{p\in S_i:I_p=y_i\}}{|S_i|}.
\]

- Resolve ties deterministically (e.g., smallest original label ID) and record policy.
- Apply the original dataset's label validity convention for unlabelled/background instances; do **not** treat missing/ignored instance IDs as a genuine class.
- Within each object, remap **valid primitive instance IDs** to contiguous IDs `[0, ..., K-1]` for the embedding loss, while preserving source labels for point-level evaluation. Never treat instance IDs as globally meaningful between CAD objects.
- Determine `sp_type_gt` from points belonging to the **selected majority instance**, not independently from the whole impure superpoint (otherwise type and instance target can disagree).
- Obtain `sp_param_gt` from consistent valid parameters belonging to that majority instance; **never average parameters from different primitive instances**. If there is no valid/single consistent parameter target, set `sp_param_valid=false` and mask only that parameter loss. For analytic primitives, the original loss uses type-specific slices; spline parameters are not directly covered by its analytic 22D parameter regression loss.
- In `E0-01`, all superpoints with valid majority labels are supervised, even if impure; record how many are impure. `E0-04/05` impose additional purity threshold masks.

### 3.6 Partition purity ceiling (E0-00 audit)

For one indivisible predicted instance per superpoint, the maximum achievable **point-level label accuracy** given the partition is:

\[
\mathrm{Accuracy}_{ceiling}=\frac{\sum_{i=1}^M \max_k |S_i\cap I_k|}{N}.
\]

**This is not an upper bound equal to instance mIoU**. Report it as a partition diagnostic only.

E0-00 must report per split (train, validation, test): number of CAD objects, distribution of `M`, `sp_size`, `sp_purity`, per-object accuracy ceiling, fraction of impure SPs by count and by points, number of distinct primitive instances per object, and SPs per ground-truth primitive instance. Report label/type/parameter anomalies and examples of especially impure objects.

### 3.7 Splits and leakage

- Reuse **object-level** ABCParts split manifests where available. Do not randomly split superpoints from one CAD object between train and test.
- If there are only upstream train/test lists, create a fixed **validation subset from train objects**, record its manifest and seed, and preserve a strictly held-out test set.
- Avoid re-splitting or regenerating a different partition between experiment variants.
- No normalization parameters fitted from validation/test labels or feature statistics.
- At inference, input is only E0's node features; GT is evaluator-only.

### 3.8 Augmentation

**Version 1 baseline: disable augmentation** so geometry, normal and primitive parameter targets remain aligned. A later, separately identified E0 extension could enable rotation/scale/translation augmentation, but only if all of the following transform consistently: XYZ centroids, normal directions, and type-dependent geometric parameter targets. Do not add independent coordinate jitter without documenting its effect on labels/params.

---

## 4. Model contract and upstream modifications

### 4.1 Expected single-object tensor interfaces

Start with **batch size = 1 CAD object** until variable `M` is handled safely. Tensor examples:

```text
sp_xyz           [1, M, 3] float32
sp_normals       [1, M, 3] float32
sp_size          [1, M]    int64    (metadata; not input to E0-01)
sp_instance_gt   [1, M]    int64    (contiguous for each object; -1=ignore)
sp_type_gt       [1, M]    int64    (-1=ignore)
sp_param_gt      [1, M,22] float32
sp_purity        [1, M]    float32  (loss masking only for E0-04/05)
sp_label_mask    [1, M]    bool
sp_param_mask    [1, M]    bool
point2sp         [N]       int64    (evaluation only)
orig_instance_gt [N]       int64    (evaluation only)
orig_type_gt     [N]       int64    (evaluation only)

model outputs:
embedding        [1, M,128]
type_logits      [1, M,C]
param_pred       [1, M,22]
```

`C` should match the actual internal HPNet type mapping. The original `PrimitiveNet` constructs a 10-channel primitive head. Do not silently collapse labels to 6 classes without verifying all upstream and downstream mappings.

### 4.2 Required DGCNN fixes

Upstream HPNet's `PrimitivesEmbeddingDGCNGn.forward` randomly samples up to 7,000 points, even when `N < 7000`; `DGCNNEncoderGn` uses `nn_nb=80`, which is invalid for objects with fewer neighbors. Fix E0 as follows:

1. Add a **superpoint mode / model adapter** that consumes every node; do not modify the original point-model behavior unintentionally.
2. Remove/disable random 7,000-element subsampling **for superpoint mode**. The original point array is not the E0 network input.
3. Support `M` from 1 upward without `.topk(k)` failing. Use `k=min(configured_k, M-1)` when excluding self; for `M=1`, provide a documented self-only edge fallback or skip objects with a tracked reason (prefer self-only).
4. In the first XYZ+normal graph, use upstream-compatible normal-aware neighbor construction if available; otherwise document any departure. Later layers can use learned-feature dynamic kNN as in the DGCNN structure.
5. Remove assumptions that all objects have 7,000 outputs; do not gather GT using an outdated random index. If keeping `sub_idx` for compatibility, it must be the identity index `[0..M-1]`.
6. Remove hardcoded `.cuda()` in new code; use tensor `.device` to permit test execution on CPU.
7. For `batch_size>1`, explicitly exclude padded dummy nodes from kNN, max pooling, loss and clustering. The initial safe implementation can use **batch 1** or per-object processing; do not pad silently.
8. E0-06 must use 3-channel input with a valid corresponding graph/encoder; **do not** leave a 6-channel conv in place or feed zero normals and call it XYZ-only without documenting it.
9. Keep the original analytic parameter-vector slice/normalization semantics consistent with `models/dgcnn.py` and `utils/loss_utils.py`.
10. Make the forward signature explicit and test all three output shapes.

### 4.3 Head semantics

- **Embedding head** (128D): train on instance grouping via discriminative loss. This is the **only feature used for E0 mean-shift clustering**.
- **Type head**: predict one primitive type per superpoint; supervise with valid labels. Preserve upstream internal-ID mapping and produce a human-readable canonical type mapping for reports.
- **Parameter head** (22D): retain original analytic parameter slices (sphere, plane, cylinder, cone). Mask invalid and unsupported cases; do not fabricate 22D GT parameters for B-splines.
- **Normal head:** the upstream mode-5 model can emit a normal prediction, but **do not train an extra normal head loss unless explicitly specified as a separate experiment**. E0 already supplies mean normals as input. If a mode-5 normal output is present, ignore it for the E0 objective and record that fact.

### 4.4 Train/validation forward pseudocode

```python
# Illustrative, not plug-and-play source code.
batch = load_one_sp_object(h5_path)
xyz = batch['sp_xyz'][None].to(device)       # [1,M,3]
norm = batch['sp_normal'][None].to(device)   # [1,M,3]

outputs = model(xyz, norm)                   # E0-01/02/03/04/05
# E0-06: use the explicitly XYZ-only model interface.
emb = outputs['embedding']                   # [1,M,128]
type_logits = outputs['type_logits']         # [1,M,C]
params = outputs['param_pred']               # [1,M,22]

loss = supervised_e0_loss(outputs, batch, config)
# No spectral affinity matrices here.
```

---

## 5. Supervision and loss specification

### 5.1 Total loss

\[
\mathcal L_{E0}=\mathcal L_{embed}
+\lambda_t\mathcal L_{type}
+\lambda_p\mathcal L_{param}.
\]

Use upstream public default starting weights `lambda_t=1.0`, `lambda_p=0.1`, embedding coefficient `1.0`. These are starting values; maintain the same choice for controlled E0 comparisons. Use **one consistent optimizer and schedule** for all variants.

### 5.2 Discriminative embedding pull/push

For one CAD object, let valid instance groups be `G_1 ... G_K`; embeddings `z_i`, superpoint weights `w_i`:

\[
\mu_k = \frac{\sum_{i\in G_k}w_i z_i}{\sum_{i\in G_k}w_i}.
\]

A suitable HPNet-style pull term is:

\[
\mathcal L_{pull} = \frac1K \sum_{k=1}^K
\frac{\sum_{i\in G_k}w_i\,[\max(\|z_i-\mu_k\|_2-\delta_{pull},0)]}{\sum_{i\in G_k}w_i}.
\]

A suitable instance-center push term is the average over **distinct** valid instance pairs:

\[
\mathcal L_{push}=\frac{1}{K(K-1)}\sum_{a\ne b}
\max(\delta_{push}-\|\mu_a-\mu_b\|_2,0).
\]

For consistency with upstream, start `delta_pull=0.5`, `delta_push=1.5` and preserve the exact upstream margin convention after source verification. These formulas describe the intended adapted loss; code should be tested for numerical parity with upstream on an all-valid, uniform-weight synthetic input.

- **E0-01** (`uniform`): `w_i = 1`.
- **E0-02** (`countweighted`): `w_i = sp_size[i]` for valid superpoints. **Do not input sp_size into the network**.
- Handle 0 valid instances, 1 valid instance (push=0), singleton instances (pull=0 if at center), and all-masked objects without NaN.
- **Exclude ignore/masked nodes entirely from instance-center calculation.** Do not let `-1` become a background cluster that participates in the pull/push loss.
- Aggregate losses per CAD object, then average over batch objects, to avoid objects with more superpoints automatically dominating a batch.

### 5.3 Primitive-type loss

- Use cross-entropy on logits, or NLL on log-softmax outputs, consistently with the actual model interface. Do not apply NLL directly to unnormalized logits.
- Mask invalid labels and, in E0-04/05, nodes below the purity threshold.
- For E0-02, point-count weight valid per-node losses and normalize by total valid point-count weight. For other variants, equal per-node weights.
- Do not compute the type loss on an empty mask; return a differentiable zero or skip that component safely.

### 5.4 Primitive-parameter loss

- Match the original 22-parameter layout and type-specific slices, checked against current repository code. Upstream maps analytic types approximately as sphere `5:[0:4]`, plane `1:[4:8]`, cylinder `4:[8:15]`, cone `3:[15:22]` (verify current type-ID conventions).
- For each valid superpoint, compare the predicted slice with majority-instance GT slice using the repo's parameter loss semantics. Mask unsupported types, missing/invalid parameter values and low-purity nodes as appropriate.
- For E0-02 weight valid per-node contributions by `sp_size`; for E0-01 use equal weights. Document whether you aggregate within each primitive type before averaging types: keep this fixed across variants.
- **Important:** upstream parameter loss skips cases with unavailable/invalid values and some hardcoded outlier conditions. Do not silently reproduce divide-by-zero or undefined `tmp_pred` behavior when a small batch contains no eligible analytic primitive. Document any corrected edge-case behavior.

### 5.5 E0 purity-mask variants

`label_valid_i = (majority_label_is_valid_i) AND (sp_purity_i >= threshold)` for E0-04/E0-05.

- E0-01/02/03/06/07: do not apply additional purity threshold.
- Only supervision masking changes. All nodes remain model input, participate in context pooling, and receive inferred predictions.
- For parameter supervision additionally require `sp_param_valid`.
- Log masked SP fraction and masked original-point fraction per epoch and split.

---

## 6. Training protocol, validation, and experiment fairness

### 6.1 Reproducible initial training configuration

Use the actual supported environment on the L40S server. Avoid unnecessary dependency upgrades or GPU-architecture workarounds without evidence of a specific error.

| Item | Recommended initial setting | Notes |
|---|---|---|
| Device | One L40S GPU if available | CPU-compatible smoke tests required |
| Optimizer | Adam | Same across all variants |
| Initial learning rate | `1e-3` | Starting point, not guaranteed optimal |
| Weight decay | `0` to match upstream initial default | Select once and freeze |
| Batch size | **1 CAD object** initially | Variable-`M` safe; use gradient accumulation if needed |
| Effective batch | Choose and record e.g. 8 via 8 accumulation steps | Same for all variants |
| kNN | `8` for E0-01, except E0-03 `4` | Cap by valid M |
| Embedding size | 128 | Matches upstream `--out_dim` |
| Epochs | One-object overfit → 50-epoch pilot → full schedule | Full run with early stopping |
| Validation frequency | Every 3–5 epochs | Also at final checkpoint |
| Primary selection metric | Point-level instance mIoU on **validation objects** | Do not choose by training loss alone |
| Seeds | `42`, `123`, `3407` | Pilot with one, final results with all three |
| Augmentation | Off for E0 v1 | Keeps primitive targets aligned |
| Eval subset | Fixed validation manifest | Never random `val_skip` changing between runs |

**Learning-rate schedule / early stopping:** define in YAML before beginning the first full E0-01 run, then reuse unchanged. An example is 100–200 maximum epochs, LR reductions at fixed milestones or on a validation plateau, and early stopping after 20 validations without improvement. Treat these as *starting policy choices*, not hard scientific requirements. Record checkpoint-selection and stopping policy verbatim.

### 6.2 Mandatory sanity sequence before long training

1. **Data audit:** run E0-00. Reject files with invalid mapping, non-finite features, impossible GT type IDs, or mismatch in original point counts.
2. **Forward smoke test:** one object with very small `M`, ordinary `M`, and large `M`; assert all output shapes.
3. **Backward smoke test:** nonzero finite losses and gradients on one object.
4. **Overfit 1 object:** deliberately train on a CAD object with ≥2 valid instances until pull/push improves and the predicted clusters are meaningfully aligned. This verifies data/label/forward paths; it is **not** a generalization result.
5. **Overfit 10 objects:** ensure training is not blocked by variable node counts or unstable labels.
6. **Full E0-01 pilot:** one seed, frozen training manifest and validation manifest.
7. **Evaluate with frozen test policy** only after the validation pipeline is credible.

### 6.3 Cluster semantic embeddings only

At inference for E0:

```text
original point cloud + partition
       -> sp_centroid [M,3], sp_normal [M,3]
       -> trainable E0 backbone
       -> embedding [M,128]
       -> (documented embedding normalization)
       -> MeanShift on [M,128]
       -> sp_pred_instance [M]
       -> point_pred_instance = sp_pred_instance[point2sp]  # [N]
       -> full-original-point evaluation
```

Do **not** concatenate predicted primitive parameters, semantic types, normal statistics, spectral descriptors or GT labels into the clustering vector. Type and parameter outputs are auxiliary supervised heads and are reported separately.

### 6.4 Mean-shift settings

- Upstream uses `sklearn.cluster.MeanShift(bandwidth=..., bin_seeding=False, ...)` in `utils/abc_utils.py`; keep method and record settings.
- The original default `bandwidth=0.85` was tuned for different inputs. Define a small, fixed **validation-only** bandwidth grid after deciding on embedding normalization (e.g., `[0.3, 0.5, 0.7, 0.85, 1.0, 1.3]`); refine as needed.
- Use **a single bandwidth selected on validation** for the main fair E0 comparison, unless an explicitly declared variant is studying per-model bandwidth tuning. Report both the chosen value and the selection rule. For strict control, freeze the E0-01-selected bandwidth across other variants and optionally report a *secondary* per-model-tuned result.
- Fix random seeds and clustering implementation version. Protect singleton objects and degenerate all-equal embeddings.

### 6.5 Separate three evaluation regimes

1. **Train metrics:** losses and supervised head statistics on train objects; do not report as generalization.
2. **Validation metrics:** used for checkpoint/hyperparameter selection, visual debugging, and early stopping.
3. **Held-out test metrics:** evaluate a **single time after protocol selection** (or a precommitted final evaluation), and do not retune on results.

---

## 7. Evaluation contract (critical)

### 7.1 Full point-level expansion

Given `sp_pred_instance [M]` and `point2sp [N]`, calculate:

```python
point_pred_instance = sp_pred_instance[point2sp]
assert point_pred_instance.shape == (N,)
```

Predicted instance IDs are arbitrary cluster labels. Match predicted clusters to ground-truth instances per CAD object using Hungarian assignment and **intersection-over-union** as the matching score. Preserve a consistent policy for unmatched GT instances and predicted extras. The principal report must avoid hiding failures due to unmatched instances.

### 7.2 Metrics to report

**Primary:** per-object **point-level primitive-instance mIoU**, then the mean across CAD objects. Clearly define whether unmatched GT instances contribute 0 (recommended) and how ignored/unlabelled points are handled. Include a separate aggregate-by-points view if useful.

**Secondary:**

- Per-point primitive-type accuracy (type head broadcast via `point2sp`; exclude genuinely invalid source labels), with the original primitive-type mapping documented.
- Type-IoU / type correctness of matched predicted instances, if implementing a source-compatible metric.
- Instance mIoU by primitive type (plane, sphere, cylinder, cone, open/closed B-spline).
- Recall of small primitive instances grouped by number of constituent superpoints (1, 2, 3–5, >5).
- Difference from point-weighted partition purity/accuracy ceiling, **without conflating ceiling accuracy and mIoU**.
- Number of predicted clusters vs GT primitive instances, fragmentation/merging diagnostics.
- End-to-end inference time per object, including or excluding preprocessing as explicitly stated; standalone network-forward time; peak GPU memory. Synchronize GPU before/after timing.

**Compatibility metric:** optional computation of the original public `compute_miou` for codebase continuity, **but explicitly distinguish** it from your rigorous full-point metric. Upstream's handling of matching and unmatched instances should be reviewed; do not assume it is identical to the new full-point protocol.

### 7.3 Output artifacts for each evaluated CAD object

Recommended `.npz` (or H5, if consistent with your existing tooling) export fields:

```text
object_id
point2sp            [N]
sp_centroid         [M,3]
sp_normal           [M,3]
sp_size             [M]
sp_purity           [M]
sp_instance_gt      [M]
sp_type_gt          [M]
sp_pred_instance    [M]
sp_pred_type        [M]
point_pred_instance [N]
point_pred_type     [N]
embedding           [M,128]   (optional, for limited debug samples)
```

The debug export may also contain the original XYZ/GT arrays or a stable reference to the source file. Limit verbose exports to a **fixed visualization subset** to avoid excessive disk use.

### 7.4 Required figures

- Histograms of superpoints per object and points per superpoint, separated by split.
- Point-weighted purity / accuracy-ceiling distribution.
- One CAD object rendered with original instance GT, superpoint partition, and E0 predicted instances.
- Predicted number of clusters versus ground-truth number, per object.
- Validation mIoU and training losses versus epoch.
- Failure analysis: at least 5 objects with worst mIoU and 5 representative strong objects, with object IDs and superpoint counts.

---

## 8. Testing requirements and acceptance criteria

### Unit tests (must pass)

| Test | Fixture | Pass criteria |
|---|---|---|
| `test_point2sp_integrity` | Synthetic N points, M SPs | Every point maps once; IDs contiguous; sizes sum to N |
| `test_centroid` | Known coordinates | Centroids exactly match expected mean within tolerance |
| `test_normal_aggregation` | Unit normals, sign-aligned and cancellation cases | Finite, properly normalized or explicitly marked invalid |
| `test_majority_label` | Pure, impure, tied labels, invalid labels | Correct deterministic target, purity and validity |
| `test_param_target` | Mixed-primitive superpoint | Never averages different instances; invalid params masked |
| `test_forward_variable_m` | M=1,2,5,20,100 | No kNN/topk error; outputs `[1,M,*]` |
| `test_no_sampling` | M=37 with known node order | Exactly 37 predictions; order preserved |
| `test_loss_zero_valid` | All labels masked | Finite differentiable zero; no divide by zero |
| `test_loss_single_instance` | One valid primitive | Finite loss; push term exactly zero |
| `test_weight_policy` | SP sizes 1 and 100 | E0-02 weighted terms differ as expected, E0-01 does not |
| `test_purity_mask` | q=.89,.90,.94,.95,1.0 | Correct threshold inclusive behavior; nodes not deleted |
| `test_no_gt_leakage` | Identical features, changed GT | Model forward unchanged; only loss/eval changes |
| `test_expand_predictions` | Explicit map `[0,0,1,2,2]` | Correct full-point labels and lengths |
| `test_hungarian_miou` | Perfect match with permuted cluster IDs; fragmented prediction | Perfect result=1; fragmentation penalized |
| `test_reproducible_eval` | Same checkpoint/data/seed | Same predictions/metrics within deterministic tolerance |

### Integration / acceptance gates

**Gate A — Data readiness**
- [ ] At least 100 randomly selected H5 files pass mapping/shape/dtype checks; use an appropriate smaller set if fewer exist.
- [ ] Whole-split audit finishes with a summary of invalid/missing files.
- [ ] Train/validation/test object manifests are persisted with no overlap.

**Gate B — Model readiness**
- [ ] E0-01 forward/backward works with `M < 8`, `M≈20–30`, and `M≥100`.
- [ ] E0-01 does not use `:7000` sampling or hardcoded `80` neighbors in superpoint mode.
- [ ] No padded or invalid nodes affect predictions or losses.
- [ ] One-object overfit sanity succeeds, with outputs visualized.

**Gate C — Experimental readiness**
- [ ] E0-01 train and validation loops run end to end from a saved config.
- [ ] Training and validation plots, best checkpoint, and logs are produced.
- [ ] Full-point instance predictions are exported for visualization.
- [ ] E0-02 and E0-03 can be run by switching *only* config values.

**Gate D — Scientific comparison**
- [ ] E0-01/02/03 use identical splits and evaluation scripts.
- [ ] Final multi-seed results report mean±std for primary mIoU and secondary metrics.
- [ ] Failure cases explicitly address one-SP primitives, low-purity SPs, and excessive clustering splits/merges.
- [ ] Findings, limitations, and reproducibility metadata are summarized in a single E0 report.

---

## 9. Suggested repository structure (adapt rather than force)

```text
HPNet_GIA/
├── dataloader/
│   ├── ABCDataset.py                     # Preserve original point-level loader
│   └── SuperpointABCDataset.py          # NEW: H5 schema adapter + SP loader
├── models/
│   ├── dgcnn.py                         # Original implementation retained
│   ├── sp_dgcnn.py                      # NEW or narrow reusable adapter for E0
│   └── sp_pointmlp.py                   # Optional E0-07 only
├── utils/
│   ├── sp_targets.py                    # NEW: majority labels, purity, masks
│   ├── sp_losses.py                     # NEW: robust equal/count-weighted losses
│   ├── sp_metrics.py                    # NEW: original-point expansion + evaluation
│   ├── sp_clustering.py                 # NEW: semantic-only mean shift
│   └── sp_debug.py                      # Optional visualization/export
├── configs/
│   └── e0/
│       ├── e0_01_xyz_n_k8_uniform.yaml
│       ├── e0_02_xyz_n_k8_countweighted.yaml
│       ├── e0_03_xyz_n_k4_uniform.yaml
│       ├── e0_04_xyz_n_k8_purity090.yaml
│       ├── e0_05_xyz_n_k8_purity095.yaml
│       ├── e0_06_xyz_only_k8_uniform.yaml
│       └── e0_07_xyz_n_pointmlp_uniform.yaml
├── scripts/
│   ├── audit_superpoint_dataset.py
│   ├── train_sp_e0.py
│   ├── evaluate_sp_e0.py
│   ├── export_sp_e0_predictions.py
│   └── run_e0_suite.sh                  # Optional, after single-run validation
├── tests/
│   ├── test_sp_targets.py
│   ├── test_sp_dataset.py
│   ├── test_sp_model.py
│   ├── test_sp_losses.py
│   └── test_sp_metrics.py
└── results/
    └── e0/
        ├── e0_00_data_audit/
        └── e0_01_xyz_n_k8_uniform/
            └── seed_42/
                ├── resolved_config.yaml
                ├── git_sha.txt
                ├── metrics.csv
                ├── best_checkpoint.pt
                └── predictions_debug/
```

Separate model training from evaluation, and use a shared `SuperpointABCDataset` for all E0 variants. If your existing GEON/HPNet training pipeline already has corresponding modules, extend them without duplicating code. Respect existing packaging/import conventions.

---

## 10. Example E0 configuration and CLI contract

The following YAML is a **proposed target config**, not proof that the existing runner accepts these flags. Implement the config parser/runner or adapt names to your branch.

```yaml
experiment_id: E0-01
experiment_name: e0_01_xyz_n_k8_uniform
seed: 42

data:
  format: h5
  train_manifest: data/splits/train_objects.txt      # example path
  val_manifest: data/splits/val_objects.txt          # example path
  test_manifest: data/splits/test_objects.txt        # example path
  feature_keys: [sp_centroid, sp_normal]
  label_policy: majority_instance
  purity_threshold: null
  use_all_superpoints: true
  coordinate_normalization: existing_abc_convention
  augmentation: none

model:
  backbone: sp_dgcnn
  input_channels: 6
  knn: 8
  embedding_dim: 128
  num_type_classes: 10          # Verify with current label mapping
  parameter_dim: 22
  sample_nodes: false

loss:
  embedding_weight: 1.0
  type_weight: 1.0
  param_weight: 0.1
  pull_margin: 0.5
  push_margin: 1.5
  node_weighting: uniform       # E0-02 -> point_count
  ignore_invalid_labels: true

train:
  optimizer: adam
  lr: 0.001
  weight_decay: 0.0
  batch_size_objects: 1
  grad_accum_steps: 8
  max_epochs: 150               # pilot first; adjust protocol before full runs
  validate_every_epochs: 5
  early_stop_patience_validations: 20
  checkpoint_metric: point_instance_miou
  deterministic_seed: true

inference:
  feature_source: semantic_only
  embedding_normalization: documented_default
  clustering: mean_shift
  bandwidth: 0.85               # Placeholder until selected on val
  bandwidth_selection: validation_grid
  bandwidth_grid: [0.3, 0.5, 0.7, 0.85, 1.0, 1.3]
  full_point_expansion: true

output:
  root: results/e0
  save_debug_objects: 20
```

Example planned command interface:

```bash
# From the repository root; commands will work only after corresponding scripts exist.
python scripts/audit_superpoint_dataset.py --config configs/e0/e0_01_xyz_n_k8_uniform.yaml
python -m pytest tests/test_sp_dataset.py tests/test_sp_model.py tests/test_sp_losses.py tests/test_sp_metrics.py -q
python scripts/train_sp_e0.py --config configs/e0/e0_01_xyz_n_k8_uniform.yaml --seed 42
python scripts/evaluate_sp_e0.py --config configs/e0/e0_01_xyz_n_k8_uniform.yaml \
  --checkpoint results/e0/e0_01_xyz_n_k8_uniform/seed_42/best_checkpoint.pt --split val
```

For the L40S Slurm server, request one GPU and the correct CPU/memory allocation per cluster policy. Provide a Slurm job script only **after** confirming actual conda environment, partition, module setup, filesystem paths and source command.

---

## 11. Per-experiment implementation notes

### E0-00 — Data Audit and Partition Ceiling (no model)

**Build:** dataset schema reader, alignment checks, SP size/purity statistics, original-label/type mapping, fixed split manifests and plot script.  
**Produce:** `results/e0/e0_00_data_audit/summary.json`, `summary.csv`, `manifest_issues.csv`, `figures/`, and a brief audit markdown report.  
**Decision rule:** Block training if source point order does not match `point2sp`, if many objects have no valid supervision, or if normal aggregation is severely degenerate. Do not patch those errors by silently discarding objects.

### E0-01 — Canonical XYZ+Normal, k=8, Uniform Supervision

**Implement:** 6-channel superpoint backbone, three heads, equal-weight pull/push/type/parameter losses, semantic-only mean shift, point-level expansion and evaluation.  
**Training labels:** majority primitive instance, valid GT. No extra purity threshold.  
**Save:** best validation checkpoint and predictions from a fixed representative sample.  
**Main questions:** Does the model train? Is the learned embedding useful? How much does sparsity limit instance recovery?

### E0-02 — Count-Weighted Supervision

**Only change:** `loss.node_weighting: point_count`. For valid nodes use `sp_size` for weighted embedding centers/pull and per-node type/parameter terms; keep the instance-pair push averaging policy fixed.  
**Do not change:** network input, `k`, purity threshold, number of epochs or data split.  
**Main comparison:** E0-02 vs E0-01 on **point-level** mIoU, small-instance performance, and sensitivity to unusually large SPs.  
**Interpretation caution:** count weighting might improve total point coverage but reduce attention to small primitive instances.

### E0-03 — Neighborhood-size Sensitivity, k=4

**Only change:** `model.knn: 4`; cap by valid `M`.  
**Main comparison:** E0-03 vs E0-01, especially grouped by number of SPs per object.  
**Record:** Mean effective k, isolated/singleton cases, training stability.  
**Question:** Is a smaller neighborhood more useful when only ~20–30 nodes represent a CAD object?

### E0-04 — Purity-Masked Supervision (q >= 0.90)

**Only change:** `data.purity_threshold: 0.90`.  
**Implementation:** Mask loss contributions from low-purity superpoints, retaining all nodes for forward inference and full-point evaluation.  
**Record:** Fraction of SPs and fraction of original points that cease contributing to training loss.  
**Question:** Does removing ambiguous labels outweigh lost training supervision?

### E0-05 — Strict Purity-Masked Supervision (q >= 0.95)

**Only change:** `data.purity_threshold: 0.95`.  
**Main comparison:** E0-05 vs E0-04 and E0-01.  
**Failure guard:** A batch may have no eligible labels after filtering; it must not create NaNs or silently perform a nonsensical optimizer step.  
**Question:** Is stricter label quality helpful or too costly in dataset coverage?

### E0-06 — XYZ-Only Node Features

**Only change:** Model receives XYZ rather than XYZ+normal, with the appropriate 3-channel first layer. Preserve all other settings.  
**Main comparison:** E0-06 vs E0-01, especially curved surface types and low-SP-count objects.  
**Question:** Are aggregated normals essential to the sparse-superpoint baseline?

### E0-07 — Shared-MLP / PointNet-Style Backup

**Only change:** Replace DGCNN feature extraction with a simpler pointwise MLP plus global context pooling; retain output heads and losses.  
**Proposed structure:** `[M,6] -> shared MLP(64,128,256)`; global max/mean pooling over the M nodes; concatenate global + local feature; 128D shared trunk; three same heads. Use no full point-level encoder.  
**Main comparison:** E0-07 vs E0-01.  
**When useful:** If dynamic kNN on very small graphs is unstable or if a simpler node encoder performs comparably. Treat added network-depth/capacity differences as a limitation when interpreting results.

---

## 12. Result table template and analysis questions

**Do not fill with guessed results.** Every number must be from an identifiable run and clearly label the split.

| Experiment | Seed | Best val epoch | Val point-instance mIoU ↑ | Test point-instance mIoU ↑ | Type accuracy ↑ | Time/object ↓ | Peak GPU memory ↓ | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| E0-01 | 42 | — | — | — | — | — | — | Canonical |
| E0-02 | 42 | — | — | — | — | — | — | Weighted |
| E0-03 | 42 | — | — | — | — | — | — | k=4 |
| E0-04 | 42 | — | — | — | — | — | — | purity=.90 |
| E0-05 | 42 | — | — | — | — | — | — | purity=.95 |
| E0-06 | 42 | — | — | — | — | — | — | XYZ only |
| E0-07 | 42 | — | — | — | — | — | — | MLP fallback |

**Multi-seed report:** After protocol is frozen, rerun selected key variants with seeds 42, 123, 3407. Publish mean ± std, per-class/per-instance breakdowns, and representative visualization comparisons. Avoid using repeated test evaluation to select the best model.

Interpret all results against:

- SPs per instance and per object: one-SP instances cannot be subdivided by the model.
- Partition purity ceiling: hard assignment creates unavoidable point errors for impure SPs.
- Node count imbalance: equal superpoint supervision and point-count-weighted supervision answer different optimization questions.
- Ambiguous coplanar/disjoint primitive patches: E0's descriptor-only clustering may merge or split them; that is a motivation for E2/E3, not an E0 implementation bug by itself.
- Neighbor count: `k=8` on 20 nodes is considerably denser than k=8 on 200 nodes.

### Exit criteria for the entire E0 programme

- [ ] E0-00 dataset audit and reproducible split manifests committed or saved.
- [ ] E0-01 trains and evaluates without fixed 7,000-point or 80-neighbor assumptions.
- [ ] E0-02 and E0-03 are working single-variable ablations.
- [ ] Purity masking, XYZ-only, and simple-backbone variants either completed or explicitly marked postponed with reason.
- [ ] Results include point-level predictions, primary mIoU, type metrics, seed/config/environment metadata, plots and failure analysis.
- [ ] Original point-level HPNet remains functional.
- [ ] A concise `results/e0/E0_REPORT.md` states what was learned and which E0 checkpoint/config should be the basis for E1.

---

## 13. Coding-agent task decomposition and ready-to-use handoff prompts

**Important:** Assign **one milestone at a time** and require a short implementation report before starting the next one. If using coding agents with repository access, attach this file or point them to its committed path.

### Agent task A — repository reconnaissance (READ-ONLY)

> Read `HPNet_E0_Superpoint_Implementation_Spec.md` completely. Inspect the current `HPNet_GIA` branch, Git status, existing ABCParts/superpoint HDF5 keys and dataset readers, `models/dgcnn.py`, the current training/evaluation scripts, type-ID mappings and installed environment. **Do not edit code.** Give me: (1) a verified file map, (2) actual H5 schema and sample shapes, (3) every fixed-7,000/fixed-k assumption, (4) labels/parameters pitfalls, (5) a minimal change plan to implement E0-00 and E0-01, and (6) any decisions blocked by missing data. Distinguish verified facts from assumptions.

**Done when:** audit memo and suggested implementation plan are reviewed.

### Agent task B — data contract, audit and tests (E0-00)

> Implement the E0-00 data audit and a robust `SuperpointABCDataset` adapter according to the specification, using the actual current H5 schema. Preserve original datasets. Derive or validate `sp_centroid`, `sp_normal`, `point2sp`, majority-instance/type/parameter targets, purity and masks. Add unit tests and fixed train/val/test manifests. Run representative H5 checks and report counts, anomalies, and purity ceilings. **Do not implement the neural model yet.**

**Done when:** Gate A is satisfied and the output schema is documented.

### Agent task C — baseline model and losses (E0-01)

> Implement only E0-01: variable-M DGCNN using superpoint XYZ+mean normals, k=8 with small-M safeguards, 128D instance embeddings, original-compatible type and 22D parameter heads, robust uniform supervision losses. Keep the original point-level HPNet path functional. Add forward/backward, single-instance, all-mask, no-sampling and leakage unit tests. Run an overfit-one-object sanity test and report observed results. **Do not implement E1/E2/E3/E4 or add spectral features.**

**Done when:** Gate B is satisfied and E0-01 can overfit a representative object.

### Agent task D — inference, evaluation and first full run (E0-01)

> Implement semantic-embedding-only mean-shift inference, superpoint-to-original-point prediction expansion, strict full-point Hungarian matched instance mIoU, type metrics, reproducible checkpointing and validation. Use a fixed validation manifest to select bandwidth. Run E0-01 with one seed and save config, checkpoint, metrics, sample predictions and visualizations. Report what was actually executed and any deviations. Keep E0 loss/training unchanged.

**Done when:** Gate C is satisfied and full-point evaluation works.

### Agent task E — controlled ablations (E0-02 through E0-06)

> Starting from the working E0-01 implementation, add configuration-controlled E0-02 (point-count weighting), E0-03 (k=4), E0-04 (purity>=.90), E0-05 (purity>=.95) and E0-06 (XYZ-only). Ensure each variant changes only its registered factor. Add targeted tests, run a one-seed validation comparison on identical splits, and produce a table with real metrics and explicit limitations. Do not tune on the test split. Do not add geometric descriptors to the network input.

**Done when:** ablation outputs are reproducible and model changes are isolated.

### Agent task F — optional architecture check (E0-07) + final report

> If E0-01's sparse-graph DGCNN is unstable or a useful alternative baseline is warranted, implement E0-07 shared-MLP/PointNet-style encoder with identical supervision and evaluation. Complete multi-seed runs for selected E0 variants, generate figures and `E0_REPORT.md`, include failure cases and a recommendation for E1. Do not move on to E1 without closing E0's acceptance checklist.

**Done when:** Gate D and the E0 exit criteria are satisfied.

---

## 14. Agent completion report template

Coding agent must end each milestone with this exact section structure:

```markdown
## Milestone report: [A/B/C/D/E/F]
**Branch / Git SHA:** ...
**Files created:** ...
**Files modified:** ...
**Verified dataset/schema details:** ...
**Tests run (command → result):** ...
**Training/evaluation actually run:** ...
**Artifacts / metrics produced:** ...
**Deviations from spec:** ...
**Known issues or blockers:** ...
**Next recommended atomic task:** ...
**Uncommitted changes remaining:** ...
```

If work was not run, say **NOT RUN** with the reason. Never invent a test outcome, checkpoint, dataset size, runtime or mIoU.

---

## 15. Research interpretation and decisions after E0

The goal is to finish with actionable answers to:

1. Can a sparse superpoint representation support trainable primitive-instance embeddings at all?
2. How much of the observed error is irreducible because of impure or overly coarse superpoints?
3. Does point-count-weighted supervision improve full-point performance, or harm small-instance recall?
4. Is DGCNN's neighborhood size critical for CAD objects containing very few superpoints?
5. Are mean normals essential, or can XYZ-only learn comparable groupings?
6. Does masking ambiguous superpoint labels improve generalization despite reducing supervision?
7. Which checkpoint and preprocessing policy should be frozen before starting **E1**?

**Decision to proceed to E1:** E0-01 must be reproducible, and at least E0-02/E0-03 must yield interpretable comparisons. E1 should then test geometric descriptors against the chosen E0 reference without changing the data split or evaluation metric.

---

**End of E0 implementation specification.**
