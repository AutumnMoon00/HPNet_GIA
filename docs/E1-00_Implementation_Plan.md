# E1-00 · Superpoint geometry extraction and audit

Implement milestone B under the experiment prefix `e1_00_geometry_audit`, after milestone A freezes the E0 reference. E1-00 is a CPU preprocessing experiment. It delivers one nine-channel raw geometry row per existing E0 node, a scaler fitted on the frozen training nodes, and an audit showing that later E1 runs can safely consume both. The fixed graph-cut partition, original point order, E0 centroid and normal inputs, and E0 supervision and scoring are the reference for all checks. Model integration and training begin in later milestones. [E1 specification](../HPNet_E1_Geometric_Features_Implementation_Spec.md)

## Starting point

At plan authoring the checkout was clean on `exp-01` at `8023c39a578a180dffcc5ff831ea67b1728bce98`. Recheck branch, commit and working-tree status before implementation. The two archived full runs have the same seed, manifest bundle and saved protocol apart from experiment identity and the weighting intervention. Both checkpoints exist, match their saved selection SHA256, and have archived selection replays. The fresh milestone A replay is still pending.

| Completed E0 run | Seed | Weighting | Selected epoch | Bandwidth | Selection mIoU, 100 objects | Full validation mIoU, 3,999 objects |
|---|---:|---|---:|---:|---:|---:|
| E0-01 `full-4372` | 42 | Uniform | 60 | 0.5 | 64.975522% | 61.972946% |
| E0-02 `full-4845` | 42 | Point count | 100 | 0.5 | 64.820485% | 62.074556% |

E0-02 leads the known compatible runs by 0.101609 percentage points on full validation and is the provisional parent under the spec's selection rule. Verify the completed-run inventory before locking it. Compare full-precision values on identical splits using compatible scoring. If tied, prefer E0-01. If the inventory is incomplete or the user requests the canonical baseline, follow the spec's E0-01 continuity rule and document the reason. Keep E0-01 as the historical comparator. [E0-01 validation](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/full_validation/evaluation.json) · [E0-02 validation](../results/e0/e0_02_xyz_n_k8_countweighted/seed_42/full-4845/full_validation/evaluation.json) · [E0-02 milestone report](E0-02_Milestone_Report.md)

## Planned file changes

| Path | Work |
|---|---|
| `dataloader/SuperpointABCDataset.py`, `ABC_data_preparation/validate_superpoint_dataset.py` | Reuse validated source arrays and E0 path resolution. Share the geometry-only representative-normal calculation, preserving all E0 outputs and flags. Expose ordered source superpoint IDs additively if needed for validation. |
| `utils/sp_geometric_features.py` | Pure NumPy extractor, `geom_v1` channel contract and geometry diagnostics. |
| `utils/sp_feature_cache.py` | HDF5 sidecar writer and checked reader, identity and content digests, streaming scaler and pure transform. |
| `scripts/prepare_sp_e1_features.py`, `configs/e1/e1_00_geometry_audit.yaml` | Resolve the reference lock and manifests. Implement preflight, extraction and resume, scaler fit, coverage checks, and post-extraction diagnostics. |
| `tests/test_sp_geometric_features.py`, `tests/test_sp_feature_cache.py` | Analytic geometry, E0 data parity, cache integrity, resume and leakage tests. |
| `run_e1_geometry_audit.sh`, `.gitignore` | Add test, CPU smoke and full modes. Keep the sidecar root ignored, along with existing ignored results and logs. |
| `EXPERIMENTS.md`, `docs/E1-00_Milestone_Report.md` | Record actual jobs, resource measurements, acceptance checks and artifact locations. |

## A. Freeze the E0 reference and dataset

1. Inventory completed E0 configurations, seeds, archived checkpoints, source snapshots and full-validation artifacts. Compare the full-validation per-object ID sets and metric implementation. Verify checkpoint and protocol hashes and use the exact archived code and manifests if the current evaluator has drifted. Record the repository commit separately from any dirty-tree code captured by the archived run.
2. Verify the archived `manifests/SHA256SUMS` and all six listed files. Both known archives have bundle SHA256 `828fde687237866ccae4729c0cd34e7fc888846df5a113bff1f178ce06427f24`. Preserve manifest order and leading zeros. Expect 23,996 train, 3,999 validation and 4,111 test IDs, with no duplicates or cross-split overlaps. Check `one` and `ten` against train and `validation_subset` against validation. The frozen training lists omit `04722`, `10317`, `21759` and `22497` from the attempted E0-00 audit. Use the completed run's manifest bundle and verify the actual data roots. [E0-00 audit](../results/e0/e0_00_data_audit/AUDIT.md)
3. Present the candidate and supporting evidence after the read-only inventory. Obtain approval for the reference lock and replay under the spec's milestone A workflow. Replay the candidate at its archived checkpoint and bandwidth on the saved validation selection subset, using its evaluator and backend. For E0-02, use the commands below inside an existing or authorized NVIDIA L40S allocation. Use a fresh output directory. If E0-01 is selected, use `python -m scripts.evaluate_sp_e0` with its corresponding checkpoint and the same argument interface. Require the evaluator's `1e-8` mIoU tolerance and exact per-object partition digests. Diagnose any mismatch before marking A passed. [Milestone A workflow](../HPNet_E1_Geometric_Features_Implementation_Spec.md#agent-task-a--repository-reconnaissance-and-e0-reference-lock-read-only-first) · [E0-02 evaluator](../experiments/e0_02/evaluate.py) · [E0-01 evaluator](../scripts/evaluate_sp_e0.py)

   ```bash
   parent=results/e0/e0_02_xyz_n_k8_countweighted/seed_42/full-4845
   replay_out="results/e1/reference-replay-$(date -u +%Y%m%dT%H%M%SZ)"
   python -m experiments.e0_02.evaluate --checkpoint "$parent/best_checkpoint.pt" \
     --split selection --device cuda --output "$replay_out"
   ```

4. Publish `results/e1/reference_lock.json` and `results/e1/REFERENCE_DECISION.md` after parity passes. Record candidate comparisons and the decision, run/seed, checkpoint and protocol digests, ordered manifest paths and hashes, prepared/original roots and source provenance, metric and evaluator versions, replay evidence, and full-validation score. Capture kNN, normal/coordinate conventions, augmentation, loss weighting and masks, parameter reduction, initialization, optimizer, schedule, bandwidth grid, selected epoch/bandwidth, and selection IDs. Use one lock for all primary E1 variants. When E0-02 is the parent, `point_count` remains the inherited supervision policy and the new point-count feature remains an input channel.

**Pass when** the saved lock is backed by the verified manifests and a successful fresh selection replay. If an archive or replay backend is unavailable, record the exact blocked check and command. Use the lock as the input to the real-data E1-00 runs.

## B1. Read aligned geometry and implement `geom_v1`

1. Resolve each manifest ID using the same prepared-file lookup as `SuperpointABCDataset`, which prefers `<prepared_root>/<split>/<id>.h5`. Reuse `read_validated_file()` for original-row identity, graph-cut membership and prepared centroid/count validation. It returns aligned `points`, `unit_normals`, `point2sp`, `counts`, `centroid`, the stored `normal`, and `mean_normal_length`. Use these validated source points in the original ABC frame. `SuperpointABCDataset.__getitem__()` and `scripts.sp_e0_data.Records` project away member geometry. Read the validated object once and pass only its geometry fields to the extractor. Supervision metadata can be used in a separate reporting pass. [Validated HDF5 reader](../ABC_data_preparation/validate_superpoint_dataset.py) · [E0 dataset](../dataloader/SuperpointABCDataset.py) · [E0 records](../scripts/sp_e0_data.py)
2. Use integer `point2sp[N]` in `[0, M-1]`, finite points and matching member-normal rows. Require positive `bincount(point2sp, minlength=M)` equal to E0 `sp_size` and an exact mapping back to ordered source graph-cut IDs. Keep E0 `sp_centroid` and `sp_normal` as the six model input channels. Reuse E0's fallback at `mean_normal_length <= 1e-8`. The dominant eigenaxis of the mean normal outer product must have an eigengap greater than `1e-8`, and E0 signs the largest absolute coordinate positive. Preserve the existing fallback and validity flags exactly. An unresolved representative normal or zero valid member support is an unexpected record and fails preflight. The archived audit had three train and one validation fallback with zero invalid aggregated normals. Confirm those counts on the matching frozen split before interpreting deviations.
3. Group member rows once via a stable sort of `point2sp` and boundaries from the counts. Iterate populated groups in E0 node order. Compute geometry in float64 using all members. Center each group on its float64 mean for population covariance, then compute eigenvalues with `numpy.linalg.eigvalsh`. Use `object_extent_squared = sum((max(P, axis=0) - min(P, axis=0))**2)` for `tau = 1e-12 * max(object_extent_squared, 1e-12)`. Reject eigenvalues below `-tau`. Clip the remaining negative roundoff to zero. When the clipped trace is `<= tau`, mark the row degenerate and zero the four ratios while preserving the clipped eigenvalues. Record the numerical policy in the schema. Export finite `float32[M,9]` in this exact order. [Mathematical specification](../HPNet_E1_Geometric_Features_Implementation_Spec.md#4-mathematical-feature-specification)

| Index | Channel | Definition and units |
|---:|---|---|
| 0–2 | `lambda1`, `lambda2`, `lambda3` | Descending eigenvalues of `(Q.T @ Q) / n`, where `Q` is centered group XYZ. Squared E0 coordinate units. |
| 3 | `linearity` | `(lambda1 - lambda2) / lambda1`, dimensionless. |
| 4 | `planarity` | `(lambda2 - lambda3) / lambda1`, dimensionless. |
| 5 | `scattering` | `lambda3 / lambda1`, dimensionless. |
| 6 | `surface_variation` | `lambda3 / (lambda1 + lambda2 + lambda3)`, dimensionless. |
| 7 | `normal_var_rad` | Mean `arccos(clip(v @ u, -1, 1))` over valid unit member normals `v`, using the E0 representative `u` renormalized for arithmetic. Radians in `[0, π]`. |
| 8 | `log_point_count` | `log1p(n)` from exact membership count, dimensionless. |

4. For the normal statistic a member is valid when its entries and norm are finite and its norm exceeds `1e-12`. Retain the signed dot product and use the E0 fallback direction when valid. Persist per-node `sp_pca_degenerate`, `sp_normal_fallback`, `sp_normal_valid_count`, valid-member fraction and the resultant length `||mean(v)||`. Keep these diagnostics outside the nine channels. Preserve the existing E0 validation of raw normals and require a documented protocol decision if real missing-normal support is discovered. Full covariance export is optional in the spec and deferred here. The nine channel definitions use raw eigenvalues with no object-size rescaling.

**Pass when** analytic tests establish the expected feature values and actual E0 samples preserve centroids, representative normals, counts, membership and node order. Every input node has a row even if it is masked for supervision.

## B2. Write and validate the HDF5 sidecars

1. Use a configurable default root `data_cache/e1/geom_v1/<dataset-and-extractor-key>/`, with one `<object_id>.h5` per object. Derive the namespace from frozen dataset identity and the extraction compatibility fingerprint. Put `sp_geom_raw` and diagnostics in the sidecar. Store object ID, split, source/prepared references, `N`, `M`, feature schema digest and ordered names/units, coordinate and normal policy, tolerance, extractor code/config fingerprint, mapping digest and payload digest. Keep original member arrays and supervision in their existing files. Save the schema separately as `feature_schema.json`.
2. Define stable array digests over canonical dtype, shape and ordered bytes. Hash aligned source XYZ/normals, `point2sp`, ordered source SP IDs, E0 centroids, representative normals and counts. Use geometry-derived identity so changing labels or parameters cannot change the sidecar or scaler. Validate expected identity against the E0 record and the audited source inventory before admitting a sidecar. A run-level preflight may check source identity once and retain the validated binding for subsequent reads. Reject missing or stale identities, schema/shape/dtype mismatches, row reorderings and nonfinite payloads with split and object ID. A matching filename or node count is insufficient.
3. Write each sidecar to a unique temporary path in the destination directory, close it, validate it, and publish by atomic rename. Coordinate writers per object or use a single publisher so concurrent workers cannot clobber a valid artifact. On resume, validate completed entries before skipping them and retry incomplete objects. Preserve failure history and keep completed runs immutable. An incompatible cache requires a new namespace or an explicit repair of the failed artifact with its reason recorded. Order the manifest by the frozen ID lists, regardless of worker completion order.
4. Emit `cache_manifest.csv` with verified successes and `failed_records.csv` with split, ID, stage, source/prepared/sidecar references and exception reason. Use headers even on a clean run. Validate the final expected ID set, unique rows, equality of `M` with E0 support size, and exact totals by split. If objects fail, retain diagnostic artifacts and return nonzero. Publish a pass status and handoff paths only after the remaining scaler and audit gates pass.

**Pass when** a cached read and independent extraction agree on fixed real IDs, corrupted and stale records fail explicitly, and interrupting and resuming a smoke extraction produces the same verified inventory and logical array digests as a clean run.

## B3. Fit the scaler on frozen training nodes

1. Fit from verified `sp_geom_raw` rows in training-manifest and node order. Use float64 streaming Welford or a stable batch merge and divide second moments by the number of training nodes for population standard deviation. Give every node weight one, including nodes with missing or masked targets. Fit the stored raw channels so cache and scaler replay use the same inputs. Require the fit ID list to equal frozen train and the sample count to equal the sum of its verified node counts. Validation and test can verify coverage and call `transform` using the saved scaler.
2. Save `train_scaler.json` and `train_scaler.sha256`, with ordered fit IDs or a referenced immutable train list and digest, sample count, mean, standard deviation, constant mask, threshold, names/order, dtype, extractor/schema identity and training input provenance. Use deterministic serialization and content hashes independent of timestamps. Keep nontraining feature rows and mutable run metadata out of the scaler content identity.
3. Transform the nine channels with `(raw - mean) / std` on active dimensions. Force channels with training `std <= 1e-12` to exact zero on every split and log subsequent departures from the recorded training mean. Preserve finite outliers on other channels with no clipping. Keep the E0 six channels outside this transform. Support a nine-slot feature mask applied after scaling with exact zeros in disabled slots. Publish the P, N, S, ALL and CONTROL masks from the spec for downstream consumers. Reuse the same scaler artifact across later primary E1 variants. [Scaler specification](../HPNet_E1_Geometric_Features_Implementation_Spec.md#6-feature-normalization-and-leakage-prevention)

**Pass when** a direct small-array calculation matches the streaming fit, a refit on the same saved training rows reproduces the scaler digest, and modifying validation/test fixtures leaves that digest and fit count unchanged.

## B4. Verify before running at scale

| Check | Required evidence |
|---|---|
| Analytic PCA | Singleton and duplicate points produce zero ratios. For points at `±1` on the x-axis expect eigenvalues `(1,0,0)` and linearity 1. For the four corners of `[-1,1]^2` in the xy-plane expect `(1,1,0)` and planarity 1. For the eight cube corners expect `(1,1,1)`, scattering 1 and surface variation `1/3`. Check symmetry, PSD, trace, ratio bounds and `linearity + planarity + scattering ≈ 1` for nondegenerate shapes. Include small nondegenerate spread to exercise the scale-aware threshold. |
| Normal variation | Aligned normals give zero within tolerance. Symmetric normals at `±π/3` from a common E0 representative give `π/3`. Opposing normals with the deterministic fallback give `π/2` and a fallback flag. Cover invalid normal support and ambiguous cancellation. |
| Geometry invariances | Test translation, joint rigid rotation of points and normals with a valid non-canceling representative, and coordinate scaling with eigenvalues multiplied by the squared factor. Permute original rows jointly with membership, and separately remap node IDs to verify the corresponding output row permutation. |
| Leakage and E0 parity | Change GT instances, primitive types, parameters, purity and masks in a coherent geometry-identical fixture. Verify identical geometry diagnostics, sidecar content identity and fitted scaler. Exercise masked nodes and unequal object sizes to distinguish equal-node fitting from per-object or point weighting. Run E0 audit/dataset/model/loss/metric and E0-02 tests. Compare source/prepared file digests or validate they were opened read-only, with before/after hashes on smoke objects. |
| Cache and transform | Test round-trip parity, interrupted writes and resume, wrong source/mapping/prepared ordering/schema/node counts, missing or tampered files, manifest overlap, analytical population moments, constant channels, exact masked zeros and unchanged scaler on validation/test transforms. Use a declared comparison tolerance for numerical checks and compare logical digests for repeated serialized runs. |

**Pass when** CPU tests and the small real-data smoke pass. Model-level leakage and forward/backward checks in the specification belong to the subsequent model gate. This milestone verifies the raw features and transformed model inputs they will consume. [Specification acceptance gates](../HPNet_E1_Geometric_Features_Implementation_Spec.md#12-tests-and-acceptance-gates)

## B5. Run the CPU smoke, then the full audit

1. Implement and verify the launcher interface below. Follow the [E0-00 CPU launcher](../run_e0_00_data_audit.sh) for Conda and Slurm conventions. Confirm `hpnet_l40s` or the existing compatible environment, data visibility, CPU resources, and writable cache/result roots on the execution host. Use conservative workers and cap NumPy/BLAS threads per worker. Create `logs/e1_00_geometry_audit/` before submission. Record the resolved config, Git/source provenance, library versions, job ID, command, status and exit code. Keep smoke artifacts in a separate run and namespace with an explicitly smoke-only scaler.

   ```bash
   bash -n run_e1_geometry_audit.sh
   python -m unittest discover -s tests -p 'test_sp_*.py' -v
   python -m unittest discover -s tests -p 'test_e0_00_audit.py' -v
   python -m unittest discover -s tests -p 'test_e0_02.py' -v
   bash run_e1_geometry_audit.sh test
   bash run_e1_geometry_audit.sh smoke --workers 1
   ```

2. Use the frozen `ten` IDs and a persisted small sample from `validation_subset`. Add fixed low- and high-node-count objects and known fallback cases from the matching E0 audit as needed. Run uncached extraction, validated cached reads, fresh re-extraction, resume and a split-appropriate scaler fit and transform. Save IDs, node/point totals, per-object extraction and read timings, wall time, peak RSS, sidecar bytes and file count. On the same objects and worker/storage configuration, report E0 validated cold reads and warmed process-local reads, then the corresponding E0-plus-sidecar reads. State which timings include validation, I/O and transform.
3. Estimate full wall time, memory, capacity and inode requirements from measured smoke results and the frozen object/node counts. The historical E0 audit reports 3,479,288 nodes across the completed split IDs, about 119.5 MiB for the raw nine float32 channels alone. Include HDF5 metadata, diagnostic arrays, manifest and staging overhead in the actual estimate. Report the smoke outcome and proposed allocation, then obtain approval for full extraction as required by the specification. [E0-00 split totals](../results/e0/e0_00_data_audit/summary.csv) · [E1 coding-agent task B](../HPNet_E1_Geometric_Features_Implementation_Spec.md#agent-task-b--e1-00-feature-engineering-and-audit)
4. After approval, run the full CPU audit over all 32,106 frozen IDs. Validate the full inventory, refit the scaler on the complete train manifest and verify deterministic replay. Verify held-out objects for alignment, completeness and finite data with the frozen transform. Use train/validation only for the descriptive feature analysis and use validation for any later protocol decision. Preserve partial progress and track failed, resumed and completed jobs.

   ```bash
   bash run_e1_geometry_audit.sh full --workers "$workers"
   bash run_e1_geometry_audit.sh full --resume "$run_id" --workers "$workers"
   ```

   Set `workers` from the measured CPU allocation. For a retry, set `run_id` to the interrupted run and check its saved protocol and cache identity before reusing progress. The commands in this section are implementation targets. Save the final runnable invocations with the audit.

## B6. Audit artifacts and handoff

Use `results/e1/e1_00_geometry_audit/<run-id>/` for immutable run outputs and `logs/e1_00_geometry_audit/<job-id>.{out,err}` for Slurm logs. The run-scoped scaler path replaces the example unversioned scaler path in the spec. Record the exact canonical paths and digests for downstream configs.

| Artifact | Required content |
|---|---|
| `AUDIT.md`, `summary.json`, `coverage.csv`, `failed_records.csv` | Per-split expected, verified, reused, failed and missing object counts, node/point totals, nonfinite counts, singleton/degenerate PCA and fallback frequencies, invalid-normal counts and unexecuted checks. Include extraction cost and cache overhead. |
| `cache_manifest.csv`, `feature_schema.json`, `train_scaler.json`, `train_scaler.sha256` | Verified file and row identities, exact channel contract, training-only scaler, fit counts and reproducibility hashes. |
| `resolved_config.yaml`, `provenance.json`, `manifests/`, `timings.csv` | Reference-lock hash, copied split manifests, source snapshot/commit and dirty-tree status, extractor and dataset identities, commands and environment, job and CPU resource details, fixed timing sample and timing boundaries. |
| `figures/` and plot source tables | Train/validation per-channel histograms, quantiles and constant-channel counts. Train-only feature correlations with redundancy visible, normal variation versus surface variation, and log count versus extent such as `sqrt(covariance trace)`. State sampling rules, denominators and missing/undefined statistics. |
| `examples/` or equivalent audit exports | Representative plane, cylinder, sphere, cone and spline regions with original member geometry, object/node IDs and feature vectors. Include small, impure and large nodes. Preserve replayable example IDs and use E0 primitive names. |

Join labels for reporting only after cache validation and scaler fit, using matching object/node IDs and E0 majority-instance labels and purity. State whether the audit uses raw or eligible-target purity and record the coverage of unknown labels. Provide train/validation feature distributions by primitive category, support and purity with counts. Use reproducible strata, for example singleton/small/medium/large by documented train-derived cut points and pure/impure under a stated E0 purity field. Report PCA ratios as shape statistics and point count as support sensitive to sampling density. Feature separation by GT category is descriptive and has no acceptance threshold.

**Pass when** the reference lock is verified, all frozen objects have finite aligned features, cache and scaler replay pass, the train-only and E0 regression checks pass, and the full audit artifacts and costs are readable. Confirm source/prepared data, partition, labels and E0 artifacts were preserved. Record status, exact commands and unexecuted checks as `NOT RUN` with their reasons in the milestone report. Hand off the reference lock, cache manifest, schema, scaler and digests to the later model milestone after gate B passes. [Agent completion report template](../HPNet_E1_Geometric_Features_Implementation_Spec.md#14-agent-completion-report-template)
