# E2-00 · Frozen prediction cache and primitive geometry audit

## Objective and scope

Implement `e2_00_prediction_geometry_audit`, including milestone A's reference freeze and milestone B's prediction and geometry audit. Deliver a reproducible frozen E1 parent, node-order-preserving prediction sidecars, verified analytic primitive decoding and squared-residual kernels, and training-only residual-scale calibration. Replay semantic-only clustering without changing the model, partition, inputs, feature normalization or evaluator. This milestone establishes whether later E2 experiments can consume trustworthy predictions and original member geometry; it has no required segmentation gain. [E2 specification](../HPNet_E2_Geometric_Consistency_Implementation_Spec.md)

E2-00 implements §§2, 5 and 6 and the applicable §15 tests. Read the entire specification when implementing so the cache and decoder support the later controlled comparisons. Affinity aggregation, induced graphs, spectral descriptors, feature fusion, hyperparameter sweeps, oracle substitution, spline fitting and E3 smoothness belong to subsequent IDs. No neural-network training or parameter-head repair is included. Test inference and test geometry audits remain locked until the later E2 validation protocol is finalized.

## Starting evidence and provisional reference

At plan authoring on 9 December 2026, the checkout was already on `exp-02` at `5cebb2278ed12ac15f77245061b0c91372242a6b` (`Implement E1 geometric feature studies and multiscale late fusion`). The supplied E2 specification was untracked. Preserve it and recheck Git status before implementation. The saved full-validation artifacts are more current than some milestone-report status paragraphs; use those artifacts when resolving the reference. [E1-07 milestone](E1-07_Milestone_Report.md) · [Earlier audit plan structure](E1-00_Implementation_Plan.md)

All six E1 evaluations below contain the same ordered 3,999 unique validation object IDs. Their scores are from `full_validation/evaluation.json`, rather than the 100-object training-selection scores.

| Completed seed-42 run | Selected epoch | Bandwidth | Full-validation mIoU (%) |
|---|---:|---:|---:|
| [E1-01 `full-4972`](../results/e1/e1_01_pca_late/seed_42/full-4972/full_validation/evaluation.json) | 70 | 0.5 | 63.719188 |
| [E1-04 `full-6634`](../results/e1/e1_04_allgeom_late/seed_42/full-6634/full_validation/evaluation.json) | 80 | 0.5 | 64.082573 |
| [E1-05 `full-4973`](../results/e1/e1_05_fusion_control/seed_42/full-4973/full_validation/evaluation.json) | 50 | 0.5 | 61.969445 |
| [E1-06 `full-6944`](../results/e1/e1_06_allgeom_early/seed_42/full-6944/full_validation/evaluation.json) | 60 | 0.5 | 63.815549 |
| [E1-07 active `full-6994`](../results/e1/e1_07_allgeom_multiscale_late/seed_42/full-6994/full_validation/evaluation.json) | 110 | 0.5 | 63.831151 |
| [E1-07-localoff `full-6995`](../results/e1/e1_07_allgeom_multiscale_late_localoff/seed_42/full-6995/full_validation/evaluation.json) | 70 | 0.5 | **64.418139** |

E1-07-localoff is the provisional E2 parent, leading E1-04 by 0.335566 percentage points. This is a validation-based, single-seed decision, independent of historical test results. Re-inventory completed runs and any E1 handoff before locking; E1-02/E1-03 have no completed selections identified in the reports. For numerical ties within `1e-8` mIoU, prefer fewer model parameters, then lower measured inference cost under comparable timing, then stable experiment ID. An E0 fallback requires a documented validation or feasibility rationale rather than an automatic substitution.

The localoff checkpoint's SHA256 was recomputed as `4f4681e22ee5ffdfdc145685e216174adc3ebcc13da5836fd8245c4d48f37d99`, matching its [selection](../results/e1/e1_07_allgeom_multiscale_late_localoff/seed_42/full-6995/selection.json). Its archived [reproduction](../results/e1/e1_07_allgeom_multiscale_late_localoff/seed_42/full-6995/reproduction/evaluation.json) records 67.544497% selection mIoU; all 100 ordered object/partition hashes match `epoch_70/objects_0.5.csv`. These are archived checks, not a fresh E2 replay.

| Frozen dependency | Contract to preserve |
|---|---|
| Parent architecture and inputs | `MultiscaleGeometryDGCNN`, `late_residual_13_32_256_v1`, `k=8`, 1,461,120 parameters. Thirteen geometry slots with mask `[1,1,1,1,1,1,1,1,1,0,0,0,0]`. Keep the actual localoff model and adapter; do not replace them with E1-04. |
| Base geometry | E1-00 `full-4938`; scaler SHA256 `6824834c28bba359f7a75c03583a34dad0fb51da19e1c3fc5f59dad2fb52ff30`. [Audit](../results/e1/e1_00_geometry_audit/full-4938/AUDIT.md) |
| Local geometry | E1-07 audit `full-6970`; local scaler SHA256 `8e632b7e19b99a1d530930784eb6b38f3b7d0693b05c66fb479d16c00a510a0e`. Preserve both inventories, the composite scaler and masks, even though the four local slots are disabled. [Verification](../results/e1/e1_07_feature_audit/full-6970/verification/verification.json) |
| Ordered manifests | Parent bundle SHA256 `828fde687237866ccae4729c0cd34e7fc888846df5a113bff1f178ce06427f24`; 23,996 train, 3,999 validation, 4,111 test and 100 validation-selection IDs. Keep leading zeros and the four documented training exclusions. |
| Coordinates and scoring | Original ABC frame; raw 128D Euclidean F; `utils.sp_clustering.cluster` with bandwidth 0.5, sklearn MeanShift `bin_seeding=False`, `n_jobs=1`. Preserve parent sklearn version 1.4.2 or diagnose version drift before parity. |

## A. Freeze the reference and establish replay parity

1. Capture branch/SHA, Git status and a checksummed source snapshot covering imported E0/E1 model, data, cache, protocol, clustering and metric code, configs and existing local work. Record run-specific source provenance separately from the current commit. Keep prepared/original HDF5, E1 sidecars/scalers, checkpoints, manifest bundles and existing result directories read-only. Add new E2 modules and fresh run directories; no branch reset, input rewrite or existing-run overwrite.
2. Verify each candidate's full-run selection, checkpoint digest, saved protocol and checkpoint contract, manifest checksums, ordered validation CSV coverage, feature inventories and scaler identities. Confirm metric and coordinate compatibility before ranking. Compare against the completed E0 reference only if needed. Record the inventory and validation-based decision in `results/e2/REFERENCE_DECISION.md`; publish one `results/e2/reference_lock.json` after the replay passes.
3. Use the existing architecture-specific loader, `experiments.e1_07.protocol.load_selected`, and `experiments.e1_07.data.Records` for the provisional parent. Load weights strictly and use the saved protocol, masks and both production audits. `experiments.e1.data.forward` already accepts the three model inputs. The outputs are `embedding[1,M,128]`, raw `type_logits[1,M,10]` and `param_pred[1,M,22]`; the parameter tensor already includes the parent's direction normalization. Preserve those returned values exactly.
4. Replay the saved 100-object validation selection on the archived NVIDIA L40S backend with bandwidth 0.5. Use deterministic settings from the original evaluator, a fresh output directory and its existing scoring functions. Require mIoU within absolute `1e-8`, identical ordered IDs and all archived partition hashes. Also compare partitions modulo label permutation, raw point-type predictions and any archived output arrays available. CPU versus GPU can alter learned kNN ties: a CPU-only check is useful but cannot certify archived GPU parity. Diagnose a mismatch before cache production; do not reselect bandwidth or normalize F to make it pass.
5. Record a deterministic hash of all model parameters and buffers before and after the replay/cache smoke. Require `eval()` and `torch.inference_mode()` for forward calls, no optimizer or backward calls, and no state change. Save checkpoint file identity separately from in-memory state identity. Repeated forwards must agree within declared dtype/device tolerances; matching types, partitions and replay metrics remain required.

```bash
parent=results/e1/e1_07_allgeom_multiscale_late_localoff/seed_42/full-6995
replay_out="results/e2/reference-replay-$(date -u +%Y%m%dT%H%M%SZ)"
python -m experiments.e1_07.evaluate --checkpoint "$parent/best_checkpoint.pt" \
  --expect-experiment e1_07_allgeom_multiscale_late_localoff \
  --split selection --device cuda --output "$replay_out"
```

Run the existing command inside an available or authorized L40S allocation. The lock must include parent/run/seed, architecture/API/output semantics, checkpoint and saved selection hashes, source snapshot and dirty-tree provenance, both cache schemas/inventories/scalers, active mask, coordinates/normals, type map, parameter conventions, manifest paths/digests, evaluator/library versions, bandwidth, validation score, hardware, tolerances and replay evidence. Historical test metadata may be linked for provenance but cannot influence selection. [Reference requirements](../HPNet_E2_Geometric_Consistency_Implementation_Spec.md#2-freeze-the-reference-milestone-a)

**Pass when** a defensible parent, verified assets, fresh replay and unchanged model state support the published reference lock. Missing backend or archive evidence is `NOT RUN` or a blocking issue with its exact command; archived replay alone does not pass this gate.

## B. Implement additive data and prediction-cache interfaces

| Proposed new path | Responsibility |
|---|---|
| `configs/e2/reference_lock.yaml`, `e2_00_prediction_geometry_audit.yaml`, `selection_protocol.yaml` | Reference pointer; audit schema, splits, numerical policies and fixtures; training calibration and future validation search contract. |
| `scripts/sp_e2_data.py` | Wrap the selected parent's loader and join original members using verified identities. Expose separate production geometry/prediction and evaluation records. |
| `utils/sp_e2_prediction_cache.py` | Versioned HDF5 schema, identity/payload checks, atomic writes, checked reads and resume. |
| `utils/sp_primitive_geometry.py` | Pure type mapping, predicted candidate decoding/reason codes and vectorized squared-residual kernels. |
| `scripts/cache_sp_e2_predictions.py`, `audit_sp_e2_geometry.py` | Frozen forward/cache inventory, F-only cached replay, coverage/residual audit and training-only calibration/report generation. |
| `tests/test_sp_primitive_geometry.py`, `test_sp_e2_cache.py`, `test_sp_e2_integration.py` | Synthetic kernel, cache, membership, no-leakage, frozen-state and parent-parity checks. |
| `run_e2.sh` | E2-00 CPU tests, reference replay, bounded smoke, cache and audit stages with dry-run/resource reporting. Reject unimplemented later stages. |
| `docs/E2-00_Milestone_Report.md`, `EXPERIMENTS.md` | Actual commands, jobs, checks, coverage, unresolved issues and artifact handoff, written during implementation. |

Resolve config filenames under `configs/e2/`. Keep shared E0/E1 helpers unchanged where possible. Any necessary shared fix needs an explicit compatibility justification and targeted regression evidence. Do not create later experiment implementations while establishing this milestone.

1. Reuse prepared/original path lookup and `read_validated_file(..., allow_invalid_params=True)` for aligned source arrays. The existing E1 adapters project away original members, so join the validated member record by object, source and mapping digests rather than reconstructing points from centroids. Preserve the parent adapter's standardized thirteen-channel inputs. Reuse geometry extraction/cache validation; do not recompute a different E1 feature set or fit a scaler.
2. Expose production `points[N,3]`, unit member normals where needed, `point2sp[N]`, ordered source superpoint IDs, `sp_centroid[M,3]`, `sp_normal[M,3]`, integer `sp_size[M]` and verified parent inputs. Require `N,M>=1`, finite XYZ, contiguous nonempty node membership, `bincount(point2sp)==sp_size`, centroids matching actual members under the existing reader tolerance, and exactly N original rows. Build optional CSR grouping with stable `argsort(point2sp)` and count-based pointers; retain original row indices and restore original node order on output. Full covariance is deferred to E2-07, not inferred from E1 eigenvalues.
3. Separate `gt_instance`, `gt_type`, `gt_param`, purity and supervision masks into evaluation-only records after source validation. The inherited reader checks labeled input integrity; these archival checks must never become candidate eligibility or production selection logic. Permit absent/nonfinite GT parameters through the existing `allow_invalid_params=True` policy. A geometry-only production record must work without labels, purity or target-validity fields. Keep source-file identity checks distinct from geometry/prediction payload identities so coherent label changes do not change production results.
4. Run the frozen parent once per object for cache generation and reuse verified entries across audits. Explicit reference/parity checks may perform additional forwards. Remove only the batch dimension (`out[key][0]`); never use unrestricted `squeeze()`. Preserve native float32 output values losslessly, including raw logits, returned 22-vector parameters and F. Store `pred_type_raw=argmax(type_logits)` and a separately mapped geometry-type copy. Keep decoded/normalized candidates separate from raw parameters; unsupported or invalid geometry still retains its F row and original points. Nonfinite F/logits fail the model/cache preflight; nonfinite relevant parameter slices produce explicit invalid-candidate reasons.
5. Use `data_cache/e2/pred_v1/<parent_digest>/<split>/<object_id>.h5`, with the namespace digest binding checkpoint, input/schema/scaler/mask and inference implementation identities. Store object/split, N/M, ordered node/mapping and geometry digests, original/prepared references, output shapes/dtypes, checkpoint/protocol/manifest and feature/scaler hashes, producer code/environment and format version. Reference source members rather than duplicating full XYZ. Store a logical payload digest and file checksum. Version decoder/audit metadata separately so decoder changes can reuse raw predictions without rerunning the network, while downstream decoded artifacts reject incompatible versions.
6. Write to a temporary file in the destination directory, validate, then atomically publish. Resume reuses only fully verified identical entries and reports every reused, generated, missing and failed ID. Incomplete files, stale references, tampering, duplicate IDs, wrong order/counts and incompatible manifests fail explicitly. Never silently skip or repair an existing result in place. Publish a successful-ID inventory only after validation; partial work retains a failure ledger and cannot advertise complete coverage. Cache readers used by selection must reject test records.

**Pass when** cached and online arrays agree at native precision on smoke records, membership and source identities round-trip, every node survives regardless of supervision/geometry support, state hashes are unchanged, and interrupted/resumed writes are verified.

## C. Verify primitive conventions and implement squared residuals

The local code confirms the specification's cone concern: `GeometryDGCNN.predict_heads()` normalizes `[15:18]`, while `ComputePrimitiveDistance.distance_from_cone()` interprets those values as apex and `[18:21]` as axis. The point-count parameter loss compares the target slice directly; it does not resolve or swap this layout. This is evidence requiring investigation, not proof that apex and axis should be exchanged. [Parent heads](../models/sp_geom_fusion.py) · [Legacy distances](../utils/primitive_dis.py) · [Frozen parameter loss](../experiments/e0_02/losses.py)

| Geometry | Mapped ID | Candidate slice and interpretation to verify |
|---|---:|---|
| Sphere | 5 | `[0:4]`: center c and radius r. |
| Plane | 1 | `[4:8]`: normal n and offset d, `n·p=d`. |
| Cylinder | 4 | `[8:15]`: axis a, point c on axis and radius r. |
| Cone | 3 | `[15:22]`: proposed apex b, axis a and half-angle θ in radians; verify from target provenance and real surfaces. |
| Open/closed spline | 2 / 9 | Unsupported by the analytic head; retain semantic predictions. Map raw 8→2 and 0/6/7→9 on a copy only. |

1. Trace raw target production, `T_param`, dataset target construction, head normalization, loss and local legacy residual behavior. Inspect actual training examples for each analytic type, comparing member-surface residuals under the documented target convention. Keep these GT-conditioned checks in the diagnostic namespace. Publish a versioned type/layout/units decision, citing source locations and example IDs. Verify original coordinate extents and that no transform was applied to XYZ without its parameters.
2. If cone conventions remain unverified, record `unverified_cone_layout`, exclude cones uniformly from production candidate sets for later analytic variants, and quantify node/point coverage loss. Cache/replay and verified plane/sphere/cylinder work can proceed; do not claim cone verification passed. E2-00 completion requires either verified cone decoding or an explicit documented cone-exclusion policy accepted for the next milestone. A conflicting verified layout blocks cone activation, not all cache generation. Never reorder silently, alter the frozen head or retrain it; a justified decoding correction gets its own version and comparison.
3. Candidate validation depends solely on predicted type and relevant parameters. Require finite relevant slices, direction norm > `1e-8`, radius > 0 and verified cone `0<θ<π/2`. Unknown/unsupported types and invalid values have stable reason codes. Unused slices do not invalidate a candidate. Normalize a plane's n and d together; normalize cylinder/cone axes alone. Keep offsets, centers/apices and radii in original units. Do not take absolute radii, guess zero axes, clamp wrong angles, impose confidence/self-fit thresholds or copy GT validity masks.
4. Provide `decode_candidates(pred_type_raw, param_pred, policy)` and `primitive_squared_residual(points, candidates)` with homogeneous-type candidate blocks and result `[P,J]`. No point/node reductions inside the kernel. Use float64 reference arithmetic, explicit dtype/device and bounded point/candidate chunks; no full `N×N` or global `N×M×3` allocation. Reject unexpected nonfinite residuals, and clamp only documented negative roundoff. Avoid upstream `guard_sqrt` floors that change exact on-surface zero distances.

For unit n/a, squared physical residual q is `(n·p-d)^2` for planes, `(‖p-c‖-r)^2` for spheres, and `(‖v-(a·v)a‖-r)^2` for cylinders (`v=p-c`). For a verified single-nappe cone, use `v=p-b`, `z=a·v`, `ρ=‖v-za‖`, `t=max(0,z cosθ+ρ sinθ)` and `q=(z-t cosθ)^2+(ρ-t sinθ)^2`. Check behind-apex points and distinguish a single cone from a double cone. These are untrimmed-surface distances, so disjoint coplanar patches can be compatible without sharing an instance.

The primary Gaussian contract is `exp(-q/(2σ²))` with σ in coordinate units. Test `d=σ → exp(-1/2)` and `d=2, σ=1 → exp(-2)`. The upstream fourth-power result `exp(-8)` is a diagnostic contrast only; the E2-08 implementation is deferred. Do not import the legacy affinity routine or its type-group size threshold into candidate validation.

**Pass when** verified types have analytical and real-target layout evidence, kernel units and normalization are correct, invalid reasons are reproducible without GT, and cone activation/exclusion is unambiguous in the decoder policy.

## D. Audit coverage, residuals and training-only scale

1. Freeze a calibration set before inspecting validation scores: take 100 training IDs ranked by SHA256 of `e2_00_calibration_v1:42:<object_id>`, retain original manifest order for execution and save IDs/hash. This is a bounded training sample, not the full train cache. Use all original members of every sampled node. Persist a separate 10–20-object train/validation smoke/debug list, including available low/high M, curved, spline-heavy and low-predicted-coverage examples. Cover singleton, invalid and missing-support edge cases synthetically if absent in real data; record absent categories rather than invent examples. Never draw fixtures from test.
2. Report raw/mapped predicted-type counts, supported/invalid candidates by reason, analytic node and represented-point fractions, all-spline/all-invalid and low-coverage object counts, per-object M/N and coordinate extents. Define low coverage as <25% candidate-valid represented points before the audit. Candidate-valid coverage is not the later graph's active coverage; E2-00 does not build that graph. Include zero support explicitly. Invalid nodes and unsupported spline members remain in the full-point parent replay and denominators.
3. Export distributions by predicted type of relevant finite values, plane offsets, raw direction norms, radii, cone angles and member-to-own-predicted-surface residuals. Define self-RMS as `sqrt(mean(q))` over all original members; report physical-distance and squared-distance units separately. Measure cross-candidate residual quantiles on the calibration objects with exact blockwise kernels and a documented deterministic reporting sample if storing all residuals is too costly. Sampling for quantile plots must not replace all-member self-RMS or become E2-06. Record exponent-underflow/saturation diagnostics for proposed scales without segmentation tuning.
4. Define `s0=max(median(finite positive self-RMS of valid analytic calibration nodes), 1e-4)` after confirming unit-scale coordinates. Weight nodes equally for this median. If no usable positive values exist, use fixed `1e-4` in verified unit-scale coordinates and record the reason; if the frame has another scale, declare a unit-consistent floor/fallback before calculating calibration results. Save training IDs, sample/valid counts, decoder digest, formula, units, floor and final `s0` in `sigma_calibration.json`. Validation/test labels or residual distributions cannot set it. A decoder change invalidates this calibration and requires an explicit training-only recalibration.
5. Save the future common validation contract in `selection_protocol.yaml`: parent's frozen 100 validation-selection IDs; σ multipliers `{0.25,0.5,1,2,4}×s0`, K `{4,8,10}`, β `{0.25,0.5,1,2}` plus β=0 control, and bandwidths `{0.3,0.5,0.7,0.85,1.0,1.3}` plus the saved parent value, deduplicated. Declare equal search budgets, staged/full search policy and §11 tie rules before a later pilot. E2-00 records this protocol but executes no sweep or retuned-parent selection.
6. In a separate reporting pass, join validation labels/parameters by exact original object/node identity to describe type correctness, target-surface residuals and parameter quality. Prefer physical surface residuals alongside parameter MSE because normal signs and axis-point choices can represent the same surface. Report purity and primitive/support strata only after predictions; none may filter production candidates or alter calibration. Export representative verified primitive and spline-heavy member clouds, with stable IDs, raw predictions, decoded parameters, validity reasons and residuals. Affinity heatmaps and eigenvalue plots are deferred to the affinity milestone.

**Pass when** coverage/invalid reasons reconcile with every cached node and original point, residual units/layout evidence are saved, calibration is reproducibly training-only, and labeled diagnostics cannot affect cache/decoder behavior.

## E. Tests, smoke and full-validation cache

| Gate | Required evidence |
|---|---|
| Primitive correctness | Float64 on/off-surface plane/sphere/cylinder/cone cases, cone apex/behind-apex and angle units, rigid transforms with transformed parameters, plane sign/scale invariance and cylinder axis-point ambiguity. Test exact zero and known distances; use `1e-9` absolute tolerance for simple reference formulas. |
| Decoder and shape | All raw/mapped IDs and slices, unsupported/unknown types, zero/nonfinite direction, invalid radii/angles, unverified cones, invalid unused slots, empty candidate blocks, `M=1,2,5,20,100`, duplicate points and explicit batch removal. |
| Mapping and no leakage | Node permutation with remapped membership, joint original-row permutation and restoration, unequal member counts, missing/duplicate rows and centroid/count mismatch. With fixed XYZ, membership, parent inputs and predictions, perturb coherent GT labels/types/parameters/purity/masks and require identical decoded candidates, validity and residuals. Also test production APIs with GT entirely absent. Later W/A/G/H leakage tests belong to their implementation milestones. |
| Cache integrity | Native-precision round trip, cached/uncached F/logits/parameters/types, stale checkpoint/protocol/scaler/mask/schema/source/mapping/manifests, tampered payload, duplicate IDs, partial writes and verified resume. Changing calibration validation/test fixtures cannot change `s0`; test records are rejected by the selection/cache-audit path. |
| Frozen model and F-only replay | Correct eval/inference mode, unchanged parameter/buffer hashes, repeated-forward tolerance, native-precision output cache, identical raw expanded point-type predictions and exact ordered parent partition hashes/metrics at bandwidth 0.5. Cached F is passed directly to the existing cluster function, preparing the later β=0 contract. |
| Regression and runtime | Existing E0/E1 data/model/cache/loss/metric tests pass through original patterns; saved parent replay passes on matching hardware. Chunked residuals match naive reference loops, numerical work stays bounded, source/prepared hashes on smoke objects are unchanged, and report generation works on fixtures. |

The following launcher interface is proposed work, not an existing executable. Keep CPU tests separate from GPU inference and provide a dry run that prints resolved commands/resources without submission. Reuse verified `hpnet_l40s`, GPU partition/`research` QoS and L40S conventions from `run_e1_07.sh` after checking their availability. Cap BLAS threads, create log directories before submission and preserve exit codes. Size CPU/memory/wall-time from smoke measurements rather than copying the 48-hour training allocation. [Existing launcher](../run_e1_07.sh)

```bash
bash -n run_e2.sh
python -m unittest discover -s tests -p 'test_sp_primitive_geometry.py' -v
python -m unittest discover -s tests -p 'test_sp_e2_*.py' -v
bash run_e2.sh test
bash run_e2.sh replay --reference results/e2/reference_lock.json --dry-run
bash run_e2.sh replay --reference results/e2/reference_lock.json
bash run_e2.sh smoke --experiment E2-00 --reference results/e2/reference_lock.json
bash run_e2.sh cache --split train --ids "$CALIBRATION_IDS" --reference results/e2/reference_lock.json
bash run_e2.sh audit --split train --ids "$CALIBRATION_IDS" --reference results/e2/reference_lock.json
bash run_e2.sh cache --split val --reference results/e2/reference_lock.json --dry-run
bash run_e2.sh cache --split val --reference results/e2/reference_lock.json
bash run_e2.sh cache --split val --reference results/e2/reference_lock.json --resume "$CACHE_RUN"
bash run_e2.sh audit --split val --reference results/e2/reference_lock.json --cache-run "$CACHE_RUN"
```

`CALIBRATION_IDS` is the frozen training-only ID file; `CACHE_RUN` is the run whose saved identities must match before reuse. Save exact resolved invocations in the report. A newly generated E2 lock cannot be used until section A's existing-evaluator replay passes. The E2 replay stage subsequently verifies the locked reference and cached F-only path.

Run synthetic/regression tests first, then a small same-device cache smoke with online/cached comparison, member residuals, state hashes, failure accounting and a controlled interrupted-write/resume fixture. Measure synchronized forward time separately from input validation, sidecar write/read, decoding, residuals, clustering/expansion/scoring and reports. Report warm-up, I/O boundaries, median/mean/p95, CPU RSS, GPU peak, bytes/files and extrapolated full-validation allocation. Cached audit time is not end-to-end deployment inference time.

After the smoke and reference gates pass, build all 3,999 validation caches and audit their coverage; reuse the 100 selection objects by identity. Run cached F-only scoring at the parent's saved bandwidth and compare the complete ordered object set, per-object partitions, raw type predictions and metric outputs to the archived full-validation result. Reconcile all expected IDs with the success/failure ledger; missing objects fail the complete-cache gate. Keep the 100 training calibration caches separate by split. No full-train or test prediction-cache production is needed for E2-00.

The user's current request authorizes this plan document. During implementation, honor any additional authorization already given; the E2 specification §0 instruction 2 and §14.3 require approval before large/long Slurm submissions. Prepare the tested commands, smoke evidence and allocation estimate before seeking any still-required submission approval. Do not execute training, full sweeps or held-out scoring as part of this milestone.

## F. Artifacts, acceptance and handoff

Use `results/e2/e2_00_prediction_geometry_audit/<parent_id>/seed_42/<stage>-<run-id>/` and `logs/e2/e2_00_prediction_geometry_audit/`. Retries receive fresh run directories; an explicit resume reuses only compatible checked cache entries and preserves prior logs. The canonical reference lock points to immutable evidence, and later runs copy its digest rather than silently updating it.

| Artifact | Required content |
|---|---|
| `results/e2/reference_lock.json`, `REFERENCE_DECISION.md` | Verified parent decision, asset/input/evaluator identities, decoder policy and fresh replay evidence. Finalize the decoder attachment/version after the convention audit. |
| `prediction_manifest.csv`, `prediction_schema.json` | Expected and successful ordered IDs, N/M, cache paths, source/mapping/output and file/payload digests, format and dtype; no GT targets in the production sidecars. |
| `AUDIT.md`, `summary.json`, `coverage.csv`, `candidate_validity.csv`, `failed_records.csv` | Per-split object/node/point denominators; raw/mapped types; supported/invalid reason totals and coverage; convention decisions, residual units, actual completion and failures. |
| `decoder_policy.json`, `sigma_calibration.json`, `calibration_ids.txt`, `debug_ids.txt` | Parameter slices/type map, normalization/validity/cone policy, numerical tolerances, fixed ID selection/hash, training-only `s0` evidence and reproducibility hashes. |
| `replay/`, `cache_parity.json`, `frozen_state.json` | Fresh parent replay, cached/online comparisons, ordered partition/type/metric parity, checkpoint and before/after model-state checks. |
| `resolved_config.yaml`, `provenance.json`, `manifests/`, `timings.csv`, `figures/`, `examples/` | Code/environment/config/reference identities, commands/job status, exact split coverage and timing boundaries, predicted residual distributions and representative member geometry. Put label-conditioned tables/plots under a separate evaluation namespace. |

Write `docs/E2-00_Milestone_Report.md` and an append-only tracker entry with actual commands, test counts, job IDs/exit codes, artifact paths, deviations and limitations. Distinguish archived evidence from fresh E2 checks. Every unexecuted stage is `NOT RUN` with its exact command and reason, including unavailable GPU parity, optional real primitive examples and deferred test audit. Do not publish the final E2/E3 handoff or claim the later E2 experiments passed.

**Implementation gate passes** when the additive data/cache/geometry APIs and applicable CPU regressions pass, source assets are preserved, and a small frozen-model/cache replay succeeds. **E2-00 milestone completes** when the reference is locked with fresh replay, all 3,999 validation records and the fixed training-calibration records are verified, full-validation cached F-only parity and unchanged state pass, the cone decision is explicit, and the audit/calibration artifacts and milestone report are saved. No positive mIoU gain or minimum analytic coverage is required; poor parameters and unsupported geometry are findings to report.

Hand E2-01/E2-02 the reference/decoder locks, checked prediction reader, geometry-only member adapter, residual API, cache manifest/schema, calibration `s0`, frozen selection protocol and debug fixtures. Later variants must use these same predictions, original points, type mapping and candidate policy; a changed convention or eligibility policy requires a versioned decision and matched comparisons.
