# E1-07 implementation plan · Local-scale surface variation

Implement the optional `e1_07_allgeom_multiscale_late` experiment and its required `e1_07_allgeom_multiscale_late_localoff` control. E1-07 adds four summaries of local PCA surface variation to E1-04's nine geometry channels. Both variants use the same 13-slot residual late-fusion network. Compare the active variant with localoff to measure the contribution of the local features at matched architecture and with E1-04 to measure the overall change from the completed nine-channel model. These summaries are curvature proxies whose values also depend on sampling and neighborhood scale. [E1-07 definition](../HPNet_E1_Geometric_Features_Implementation_Spec.md#e1-07--local-scale-surface-variation-optional-after-primary-study)

The user requested this implementation plan. Code, extraction and training are future stages. Record each executed gate and its evidence during implementation. Keep E1-02/E1-03 and E1-06 progress in the experiment registry alongside the optional E1-07 study.

## A. Freeze the references and protect previous experiments

Use the frozen E0-02 protocol and E1-00 audit as the data and training foundation. E1-04 `full-6634` is the primary historical comparator, with epoch 80, bandwidth 0.5 and 64.08% full-validation mIoU. Verify the saved identities before coding or launching work. [Reference lock](../results/e1/reference_lock.json) · [E1-00 audit](E1-00_Milestone_Report.md) · [E1-04 selection](../results/e1/e1_04_allgeom_late/seed_42/full-6634/selection.json)

1. Capture the starting Git HEAD, status, diff and SHA256 manifest of all existing source and configs, including untracked files. Archive a versioned working-tree snapshot and verify its contents. Inventory existing E0/E1 checkpoints and active Slurm jobs. Treat the original/prepared HDF5 files, existing caches, scalers, reference locks and completed run artifacts as read-only inputs.
2. Keep implementation additive. Use the new paths below and import verified helpers where their interfaces fit. Existing model classes, launchers, protocol registries, extractors, schemas, configs and shared tests retain their saved contents. Verify their hashes after implementation. Record E1-07 progress in its new milestone report and an append-only tracker entry.
3. Give extraction, training and evaluation unique run directories. A restart may reuse a validated cache entry only when its input, schema and payload identities match. Preserve failed artifacts for diagnosis and use fresh output directories for retried evaluations. Archive every imported source dependency with the new runs, including the final E1-07 config, schema, tests and launch scripts.

| New path | Responsibility |
|---|---|
| `utils/sp_local_surface_variation.py` | Pure local-neighborhood feature extraction, schema and validity diagnostics. |
| `utils/sp_local_feature_cache.py` | Versioned local sidecars, atomic publication, validity-aware scaler and 13-channel assembly. |
| `scripts/prepare_sp_e1_07_features.py` | Frozen-manifest CPU extraction, restart checks, train-only scaler and coverage/efficiency audit. |
| `configs/e1/e1_07_feature_audit.yaml` | Fixed scales, cache root, numerical policy and frozen audit references. |
| `configs/e1/e1_07_allgeom_multiscale_late.yaml` and `e1_07_allgeom_multiscale_late_localoff.yaml` | Two identities with explicit architecture, masks and audit references. |
| `models/sp_geom_multiscale_fusion.py` | 13-slot residual late fusion. |
| `experiments/e1_07/{data,protocol,train,evaluate,compare}.py` | New data composition, protocol resolution, training, saved-checkpoint evaluation and paired reporting. |
| `run_e1_07_features.sh`, `run_e1_07.sh` | CPU preparation launcher and variant-specific experiment launcher. |
| `tests/test_local_surface_variation.py`, `tests/test_multiscale_fusion.py` | Geometry, cache, scaler, model and integration regression tests. |
| `docs/E1-07_Milestone_Report.md` | Actual changes, commands, results, deviations and remaining work. |

The test filenames sit outside the current legacy launchers' `test_sp_*.py` and `test_e1_*.py` patterns. The dedicated E1-07 launcher explicitly runs them alongside the existing regression suite. The E1-06 plan provides the additive implementation pattern. [E1-06 plan](E1-06_Implementation_Plan.md)

## B. Define the four local features

Use each superpoint's original aligned member coordinates in the frozen ABC frame. Original points participate in offline extraction. The trainable model receives one node per existing superpoint.

For each member point and each scale `k ∈ {8,24}`, select the `min(k,n-1)` nearest other member rows by Euclidean distance within that same superpoint, then include the query point itself. Exclude the query by its row identity so duplicate coordinates remain valid neighboring rows. Group membership once per object. Process queries in bounded chunks or use a deterministic spatial search with explicit boundary-tie resolution. Benchmark the largest observed superpoints and keep peak memory bounded.

Freeze the following numerical choices in the new schema before extraction.

- Use float64 distances, covariance and eigenvalue calculations. Break equal-distance ties by original member-row ID. Preserve that ID when reordering arrays during extraction and permutation tests. It serves only as a deterministic tie breaker. Test rigid transformations on fixtures without cutoff ties and test ties separately for reproducibility.
- Use population covariance of the query and its selected neighbors. Define `tau = 1e-12 * max(object_extent_squared, 1e-12)` from the squared diagonal of the full object's bounding box, consistent with the existing E1 extractor. Clip negative eigenvalues within that tolerance and fail on larger violations.
- A local estimate is valid when the selected support contains at least three distinct finite coordinate triples and covariance trace exceeds `tau`. Define distinctness by exact equality in the stored coordinates and record that rule. A collinear support with adequate distinct points and positive trace is valid and can have surface variation zero. Invalid source coordinates fail preflight.
- Compute `sv = lambda_min / trace`. Verify values lie in `[0,1/3]` within numerical tolerance. Exclude invalid local estimates from the node's aggregation. For each node and scale, record valid query count, total query count, valid fraction and a missing flag. One valid query yields population standard deviation zero.
- Aggregate the mean and population standard deviation of valid estimates at each scale. If there are zero valid estimates, store finite placeholder values together with the missing flag and force the corresponding normalized inputs to zero. Persist counts and flags as diagnostics.

The new model schema is the ordered `geom_v1` nine channels followed by:

```text
mean_sv_k8, std_sv_k8, mean_sv_k24, std_sv_k24
active mask   = [1,1,1,1,1,1,1,1,1,1,1,1,1]
localoff mask = [1,1,1,1,1,1,1,1,1,0,0,0,0]
```

Name the composite schema `geom_v2_local_sv_8_24`. Record names, order, dtypes, units, scales, support rules, tie policy, aggregation and tolerances in its digest. Report the fraction of nodes whose two scales select the same support because of the member-count cap. Also report valid and missing fractions by scale and node size. [Feature and support rules](../HPNet_E1_Geometric_Features_Implementation_Spec.md#e1-07--local-scale-surface-variation-optional-after-primary-study)

**Pass when** extraction is deterministic, label-independent, finite with explicit missingness, restricted to each superpoint, and correctly mapped back to original node order.

## C. Build the new sidecars and scaler

Use a new versioned root such as `data_cache/e1/local_sv_8_24_v1/`. Store raw local features as `float32[M,4]`, valid query counts and fractions as `[M,2]`, and missing flags as `bool[M,2]`. Bind each sidecar to the original object and split, source geometry and membership digests, node order/count, composite schema, extraction configuration and extractor identity. Verify integrity before reuse. Publish validated temporary files atomically, handle concurrent publication by checking the winner's identity, and reject partial, corrupt or incompatible entries.

Reuse the verified nine-channel raw cache and the production scaler at `results/e1/e1_00_geometry_audit/full-4938/`. Its scaler SHA256 is `6824834c28bba359f7a75c03583a34dad0fb51da19e1c3fc5f59dad2fb52ff30`. The current `read_cache`, `publish`, `fit_scaler` and `transform` functions enforce `geom_v1` and nine channels. Import their schema-independent digest helpers and implement local-cache validation and scaling in the new module. The new data adapter should compose with the existing E1 records using an explicit nine-channel all-active config, then append the four local inputs. Verify original membership and local geometry identity on first access. [Existing cache implementation](../utils/sp_feature_cache.py) · [Existing data adapter](../experiments/e1/data.py)

Fit the four new channel statistics on valid node summaries from the frozen 23,996-object training manifest, equally weighted by node. Each scale's missing nodes are excluded from both associated channel fits. Use streaming population mean and standard deviation in float64. Store fit counts per channel, constant-channel flags, ordered train IDs and their checksum. A channel with zero valid training nodes is inactive for every split and reported explicitly. Set constant channels with `std <= 1e-12` to zero and report later departures. Apply missing-value neutralization after scaling, then the variant mask. Both E1-07 variants share this scaler, including localoff.

Save a composite scaler manifest that references the frozen nine-channel scaler and the new four-channel scaler by digest. Verify assembled channels `0:9` are bitwise equal to the E1-04 adapter output. Changes to validation/test data must leave all fitted statistics identical.

Run unit tests, then a small CPU extraction covering low-support, degenerate and large nodes. Measure wall time, worker RSS and cache bytes before the approved full extraction. Full coverage is 23,996 train, 3,999 validation and 4,111 test objects. Training alone contributes scaler statistics. Save ordered inventories, schema, scalers, source hashes and an audit pass marker under `results/e1/e1_07_feature_audit/<run-id>/`. Isolate any smoke-fit scaler from the production audit.

## D. Implement the 13-slot late-fusion model and runtime

Keep the existing E0 encoder topology and its three heads. Use a new model with geometry MLP `Linear(13,32) → ReLU → Linear(32,32) → ReLU` and residual `H + Linear(256,256)(ReLU(Linear(288,256)(concat(H,G))))`. Preserve the 256-channel trunk and the existing embedding, type and normalized analytic-parameter outputs. Cluster only the learned 128D descriptor.

Expected trainable parameters are `1,461,120`, including `141,280` fusion parameters. Both E1-07 variants have the same topology and count, with 128 additional weights relative to E1-04. Measure the actual counts. Freeze a common seed and deterministic layer-construction order for active and localoff, verify identical initial state dictionaries, and train both from scratch.

Reuse the verified E0-02 loss and optimizer-update helpers, E1 tensor forwarding and model-agnostic scoring functions. Provide dedicated protocol and checkpoint entry points because the existing E1 and E1-06 resolvers enforce specific experiment/architecture identities and dimensions. Each checkpoint records the composite schema, base and local inventory digests, both scaler digests, mask, architecture, reference lock, resolved protocol and ordered manifests. Instantiate the correct model from the saved identity and load strictly. Checkpoints and config overrides with inconsistent dimensions, masks, scales, scalers or manifests must fail before scoring.

| Test group | Acceptance |
|---|---|
| Local extraction | Singleton, duplicate-only, two-distinct-point, collinear, planar and curved fixtures. Verify the k cap, self-exclusion, deterministic ties, absence of outside-superpoint neighbors, partial validity and zero-valid aggregation. Compare plane and curved patches with matched extent and sampling. |
| Invariance and leakage | Joint member-row permutations with original IDs retained, node-ID permutations, translations and rotations on tie-free fixtures. Changes to labels, purity and targets leave all raw features identical. |
| Cache and scaling | Analytic mean/std fixture, missing-value exclusion, zero-support channel, constant channel, finite neutral outputs and localoff masking. Reject changed source/mapping/schema/order/payload and verify serial/concurrent extraction parity and restart recovery. |
| Model | Forward/backward for `M=1,2,5,20,37,100` and a real large object. Verify output shapes/order, permutation behavior, parameter counts and finite gradients. Perturb each active local channel independently and require a measurable fusion/output change on a suitable fixture. Require identical pre-fusion features and all three graph-index tensors. Localoff outputs must be invariant to local raw values and missing flags with the base inputs fixed. |
| E1-04 parity fixture | Copy E1-04 weights into the new model, copy the first geometry layer's nine input columns and zero the extra four columns. Compare outputs and losses within a stated floating-point tolerance and verify a fixed sample's partition. Use fresh scratch initialization for training. |
| Historical reruns | Run the existing suites through their original launchers. Replay completed E1-01, E1-04, E1-05 and available E1-06 selected checkpoints using their own evaluator on an L40S, writing into fresh E1-07 compatibility directories. Require the original ordered selection IDs, mIoU within `1e-8` and identical per-object partition hashes. Verify the original source/config checksum manifest again. |

## E. Execute the paired study

The following is a proposed command interface for the implementation. Each stage records its command, Slurm ID, exit code and artifacts. Use the existing `hpnet_l40s` environment and `research` QoS, CPU resources for extraction and one L40S per training job. Size resource requests from the extraction smoke and GPU pilot measurements. Full extraction, pilot and full-training submissions follow the specification's approval rule, honoring approvals already granted in the session.

```bash
bash run_e1_07_features.sh test
bash run_e1_07_features.sh smoke
bash run_e1_07_features.sh full
bash run_e1_07.sh E1-07 test
bash run_e1_07.sh E1-07 compatibility
bash run_e1_07.sh E1-07 overfit-one --seed 42
bash run_e1_07.sh E1-07 overfit-ten --seed 42
bash run_e1_07.sh E1-07 smoke --seed 42
bash run_e1_07.sh E1-07-localoff smoke --seed 42
bash run_e1_07.sh E1-07 pilot --seed 42
bash run_e1_07.sh E1-07-localoff pilot --seed 42
bash run_e1_07.sh E1-07 full --seed 42
bash run_e1_07.sh E1-07-localoff full --seed 42
```

Use the frozen one- and ten-object training sets for overfit diagnostics. Require finite losses/gradients, improved diagnostic loss and embedding separation and successful standalone reload. Both pilots use the same 50-epoch budget. Both full runs use up to 150 epochs, the frozen E0-02 count-weighted losses, k=8, augmentation off, one object per forward, eight-object accumulation windows, Adam at 0.001 with zero weight decay, LR drops at 60 and 110 with gamma 0.3, the archived order policy and early stopping. Verify per-epoch training order hashes across variants. Feed the local summaries only through the fusion input.

Validate every five epochs and at the final epoch on the frozen 100-object subset using bandwidths `[0.3,0.5,0.7,0.85,1.0,1.3]`. Choose each variant's own maximum matched mIoU with ties resolved by earliest epoch and lowest bandwidth. Archive the sweep, checkpoint, hashes and software/hardware provenance. Replay the selected checkpoint independently, require mIoU within `1e-8` and matching ordered partition hashes, then score all 3,999 validation objects. Include the fixed E0-02 bandwidth 0.5 diagnostic, linking the selected-bandwidth evaluation when the settings coincide.

Store separate stage/job directories under each permanent run prefix and keep logs under the same prefix. Train both variants against the same audited feature inventory and scalers. Establish dependency chains on successful audits and regression/smoke checks and preserve exit codes throughout the launcher.

## F. Paired comparisons, reporting and completion

The primary reports are active versus localoff and active versus E1-04. Also report localoff versus E1-04 to quantify the change associated with the wider input layer. Resolve identities from saved protocols and validate their declared differences. Active/localoff differ in identity and mask. Relative to E1-04, allow the documented schema, local cache/scaler and architecture additions while requiring identical base nine-channel provenance, dataset, loss, optimizer and scoring settings. Use each run's own selection and reject pilot/full mixing, swapped splits, incompatible inputs and incomplete or duplicate IDs.

Pair object rows by original ID and GT instances by object plus instance ID. Check GT support, known-type point totals and partition ceilings. Export checksum-verified predictions with architecture-specific loading and stable object/color conventions. Test report generation on fixtures before full artifacts exist.

The report should include:

- Selected epoch/bandwidth, selection and full-validation mIoU, signed percentage-point differences and paired distributions. Label seed 42 and retain E1-02/E1-03 study status.
- Known-type point accuracy, per-type instance IoU, matched-IoU ≥ 0.5 recall for instances touching 1, 2, 3–5 and more than 5 superpoints, cluster counts and split/merge diagnostics. Report groups by node count, purity, local-feature support and the frozen E0-02 largest-node-share threshold.
- Training and full-validation pull, push, type and parameter losses, plus eligible analytic superpoint and represented-point support by primitive type. Include zero support explicitly.
- Active/localoff parameter counts, synchronized forward time, end-to-end scope, peak GPU memory, offline extraction time, worker RSS, added cache size and read overhead. Include local validity/missing fractions, collapsed-scale frequency, feature distributions and correlations.
- Training/validation curves, per-type and support-bin plots, representative fixed-ID predictions and largest paired gains and losses. Discuss local support and sampling effects alongside any accuracy changes.

After validation selection is frozen and held-out evaluation is authorized, score both selected E1-07 variants on the same 4,111 test objects and produce the same paired reports using archived E1-04 test outputs. Use validation for ranking models and deciding any later E2 parent.

**Implementation gate passes** when the additive code, audited local features/scalers, targeted and historical compatibility tests, and both variant smoke replays pass. **Validation milestone completes** when both approved full runs, independent replays, full-validation evaluations and all three paired reports are saved in the milestone report. Record each unexecuted stage as `NOT RUN` with its exact command and reason, and record authorized held-out evaluation with its actual completion status. [Earlier E1-04 reporting plan](E1-04_Implementation_Plan.md) · [E1-06 milestone](E1-06_Milestone_Report.md)
