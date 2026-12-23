# E3-00 · Frozen reference replay and boundary graph audit

**PASS — 22 December 2026.** The 17-object validation smoke and independent CPU replay reproduced the E2-00 semantic reference on all 1,872 superpoints and 170,000 original points, including all 188 archived instance records. Both E3 edge modes were generated from a single contact graph per object. All 17 immutable graph sidecars and the final handoff were independently verified. [Implementation plan](E3-00_Implementation_Plan.md) · [Smoke receipt](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/smoke-local-3de60524/smoke.json) · [PASS handoff](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/replay-local-c95097cb/E3_00_HANDOFF.json)

## Reference and implementation

The reference lock uses the E2-00 E1-07-localoff semantic embedding `H_ref = F`, seed 42, checkpoint epoch 70 and MeanShift bandwidth 0.5. All completed E2 validation selections, replay receipts, artifact digests and instance inventories were checked against this parent. Its 64.418139% full-validation mIoU exceeds every deployable E2 alternative; E2-05's higher oracle result uses ground truth and is ineligible. The checkpoint SHA-256 is `4f4681e22ee5ffdfdc145685e216174adc3ebcc13da5836fd8245c4d48f37d99`. [Reference lock](../results/e3/reference_lock.json) · [Reference decision](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/audit-local-f1d71e5b/reference_decision.md)

The additive implementation on `exp-03` at base commit `abdec044df550eebe1a53dd13a6bec7227b43d60` uses the independently verified E2 prediction reader and original member adapter. The new graph builder uses exact point kNN with k=8, deterministic original-row tie handling, the positive-median local scale and the 2× minimum-endpoint distance gate. It aggregates each distinct cross-membership pair once, using unoriented original normals for the fixed 20° Gaussian weight. The two modes share topology, all-mode heat spectral transform at t=2 and semantic scaling. The gamma=0 path passes the native float32 F directly to the existing clustering function. The positive-gamma integration sanity checks use float64 concatenation. No previously tracked experiment implementation, configuration, launcher or test file was modified.

| Component | New interface |
|---|---|
| Reference and data | [Reference verification](../scripts/e3_00_reference.py), [verified member adapter](../scripts/sp_e3_data.py) |
| Contact graph | [build_contacts and aggregate_boundary_graph](../utils/sp_boundary_graph.py) |
| Cache | [Immutable graph read/publish](../utils/sp_boundary_graph_cache.py) |
| Common spectrum | [smoothness_descriptor](../utils/sp_boundary_smoothness.py) |
| Fusion and scoring | [postprocess_e3 and score_prediction](../scripts/evaluate_sp_e3.py) |
| Execution | [Audit runner](../scripts/audit_sp_e3.py), [launcher](../run_e3.sh), [audit config](../configs/e3/e3_00_boundary_graph_audit.yaml), [selection protocol](../configs/e3/selection_protocol.yaml) |

## Verification

All 18 E3 CPU tests and all 103 inherited E0/E1/E2 regression tests passed (121 total). The synthetic tests cover exact neighbour ties and duplicate coordinates, local gate/spacing, disconnected and singleton cases, angular conventions and invalid normals, full heat modes and isolated nodes, gamma=0 equivalence, GT isolation, cache integrity and restart. [E3 test log](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/test-local-ae78604a/e3.log) · [Regression log](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/test-local-ae78604a/regressions.log)

| Check | Result |
|---|---:|
| Reference ordered partition parity | 17 / 17 |
| Original points retained | 170,000 / 170,000 |
| Instance records reproduced | 188 / 188 |
| Reference smoke instance mIoU | 67.425908% |
| Reference smoke raw type accuracy | 82.084118% |
| Independent graph cache hits | 17 / 17 |
| Cold/warm descriptor maximum Gram and distance differences | 0 / 0 |
| Positive-gamma cached/uncached label and raw-type parity | 17 / 17 per mode |
| Frozen network inference calls | 0 |

The smoke mIoU is the reference score on the fixed 17-object fixture, distinct from full validation. Only object `40003` had an archived full-point NPZ export; its native embedding and expanded type/instance arrays were verified against that export. The other 16 used the verified prediction sidecar, exact archived ordered partition hash, instance records and type counts. Positive gamma=0.5/b0 was exercised solely for integration and raw-type parity; no segmentation selection scores were calculated. All smoke and replay receipts and every graph sidecar were validated again in a separate process against live original geometry and prediction inventory. [Reference replay](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/replay-local-c95097cb/reference_replay.json) · [Replay receipt](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/replay-local-c95097cb/replay.json)

## Graph and boundary diagnostics

| Smoke coverage | Count |
|---|---:|
| Distinct adjacent SP edges | 5,979 |
| Distinct original cross-SP contacts | 117,217 |
| Contacts with valid normals | 117,217 |
| Single-contact edges | 311 |
| All-invalid normal edges | 0 |
| Topologically active nodes / points | 1,872 / 170,000 |
| Isolated nodes | 0 |
| Structural or degenerate spectral fallbacks | 0 for each mode |

The all-spline fixture `40003` has zero E2 analytic coverage and E3 computed contacts for all 61 nodes. The largest fixture `42057` has 519 nodes, 1,585 edges and 14,468 distinct cross contacts. Real-fixture invalid-normal and isolation cases were absent and were exercised in synthetic tests. The graph cache uses 426,864 bytes for all 17 sidecars. [Per-object graph coverage](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/replay-local-c95097cb/coverage.csv) · [Graph audit](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/replay-local-c95097cb/graph_audit.json)

The separate GT diagnostic was computed after predictions. All 117,217 contacts had known instance labels and valid normals.

| Labeled-contact instance agreement | Edges | Contacts | Median boundary affinity | Affinity p25 / p75 |
|---|---:|---:|---:|---:|
| ≥ 0.9 | 3,551 | 72,084 | 0.939447 | 0.868100 / 0.988715 |
| ≤ 0.1 | 2,301 | 42,891 | 0.004688 | 0.000050 / 0.164634 |
| Mixed | 127 | 2,242 | 0.745883 | 0.468752 / 0.894307 |
| Undefined | 0 | 0 | — | — |

The fixed angular affinity distinguishes many same-instance and different-instance contacts on these fixtures, while some different-instance interfaces also have high weights. The paired E3-01/E3-02 validation comparison is needed to evaluate segmentation performance. [Boundary diagnostic](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/replay-local-c95097cb/edge_statistics.json) · [Contact distributions](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/replay-local-c95097cb/figures/contact_distributions.png) · [Contact geometry examples](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/replay-local-c95097cb/figures/raw_contact_examples.png) · [Largest-object affinity matrices](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/replay-local-c95097cb/figures/42057_affinities.png)

## Runtime and execution

The CPU smoke used one worker, one BLAS thread, the inherited `hpnet_l40s` environment and an Intel Xeon Gold 6542Y host. Cold contact construction and aggregation took 1.098 s total (median 0.064 s/object); the two eigensolvers took 0.106 s total and the complete two spectral blocks 0.202 s. The largest 519-node fixture's eigensolves took approximately 0.042 s each. A single dense float64 519×519 node matrix occupies about 2.06 MiB. Its complete cold reference and two-mode integration took 7.63 s, dominated by MeanShift. Peak RSS was 897,932 KiB in smoke, 899,224 KiB in independent replay (about 0.86 GiB). Cache reads totaled 0.018 s in the smoke. The single-worker smoke-based estimates for the reference and one fixed positive-gamma setting per mode are 66 s cold / 59 s warm on 100 objects and 44.0 min cold / 39.4 min warm on 3,999 objects, excluding setup, plotting and debug exports. These are projections from a deliberately stratified 17-object set containing the largest validation graph; they are not observed full-dataset runtimes.

The proposed 15-trial selection budget can reuse the graph and both spectra; a rough single-worker projection from the measured clustering costs is five minutes for 100 objects. A later selection run can start with one CPU worker, 4 GiB RAM and a 15-minute limit. For full validation consider eight single-thread CPU workers, 12 GiB RAM and a one-hour limit after the later runner has verified deterministic multiprocessing and measured worker memory. No Slurm jobs were submitted for E3-00. [Smoke timings](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/smoke-local-3de60524/timings.csv) · [Replay timings](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/replay-local-c95097cb/timings.csv)

From the repository root, reproduce the local workflow with the existing CPU-capable Python environment. The commands generate new run directories and verify the immutable canonical lock and sidecars on subsequent runs.

```bash
bash run_e3.sh test
bash run_e3.sh audit --split val
E3_WORKERS=1 bash run_e3.sh smoke --split val --reference "$draft_lock"
E3_WORKERS=1 bash run_e3.sh replay --split val --smoke "$smoke_json"
```

Set `draft_lock` and `smoke_json` to the paths printed by the audit and smoke commands. The audit and replay stages retain source hashes, branch/dirty provenance, resolved settings, manifests and test evidence. The graph schema and cache paths are independent of previous experiments.

## Handoff

The canonical PASS handoff is `results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/replay-local-c95097cb/E3_00_HANDOFF.json`, SHA-256 `35ddfa26cb86c1199c3e2f1e5ee85721166029e7ba3b22c267baff219ed3e121`. E3-01 and E3-02 should consume its reference, manifest, config hashes and graph/descriptor APIs. The 100-ID selection manifest and 15-trial budget are frozen at gamma {0.5, 1.0}, BW {0.5, 0.575, 0.65} and the three bandwidth-only controls. **E3-01/02 selection, full validation and held-out evaluation remain NOT RUN.** The canonical reference lock and all local artifacts are available for the next implementation milestone.
