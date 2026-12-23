# E3-01 · Topology-only smoothness

**PASS — 22 December 2026.** Implementation, smoke, the shared selection sweep, E3-01 full validation and independent replay completed successfully. The selected E3-01 topology configuration is gamma 0.5/BW 0.65. It scored 50.002325% selection-subset and 50.036260% full-validation instance mIoU, compared with 67.544497% and 64.418139% for the locked and bandwidth-retuned semantic reference. The topology-only variant regresses segmentation on the prescribed grid. [Implementation plan](E3-01_Implementation_Plan.md) · [E3-00 handoff](../results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/replay-local-c95097cb/E3_00_HANDOFF.json) · [Shared selection receipt](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/shared-sweep-7756-5b2511b3/selection.json) · [PASS handoff](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/compare-local-b057a1b3/E3_01_HANDOFF.json)

## Scope and implementation

The E3-01 runner consumes the unchanged E3-00 graph, cache, semantic reference and heat descriptor. Each observed superpoint pair has topology weight one. The companion E3-02 mode consumes the mean original-contact normal affinity on the exact same edges. Both share the full heat transform, original F scale and MeanShift postprocessor. The reference bypass retains the native float32 F at bandwidth 0.5. The common runner reads each object's verified original member geometry and cached predictions once, obtains the sparse graph once, computes each requested mode's spectrum once, and reuses these inputs through the fixed trials. Each object has a checksummed immutable completion receipt containing graph/feature identity, compact partitions, active masks, scores and instance rows. Resume checks the prior binding and every reusable receipt. Scores are computed on all original points using the existing evaluator.

The additive [topology config](../configs/e3/e3_01_topology_smoothness.yaml), [boundary companion config](../configs/e3/e3_02_boundary_normal_smoothness.yaml), [validation adapter](../scripts/sp_e3_validation.py), [shared sweep runner](../scripts/sweep_sp_e3.py) and [launcher](../run_e3_01.sh) leave all previous experiment implementation files intact. Fresh validation verified all 16 E3-00 locked source digests. The checkpoint remains seed 42, E1-07-localoff epoch 70. All cached runs use the same validated `H_ref = F`, original point-to-superpoint membership and raw predicted types; no network inference or training was required.

## Tests and smoke

All seven new runner tests and all 121 inherited E0–E3-00 tests passed (128 total). The targeted tests exercise the exact grid and global-best tie rule, archived inputs, shared graph/spectrum reuse, topology invariance, reduced-data selection, deterministic multi-worker evaluation, resume/corrupt receipt handling and validation-only launcher checks. [Test receipt](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/test-local-9e71ae6b/tests.json)

The fixed 17-object smoke reproduced all 1,872 nodes, 170,000 original points, 188 instance rows and the archived 67.425908% gamma=0 mIoU and 82.084118% raw-type accuracy. Both positive-gamma integration paths matched the E3-00 fixed operating-point labels and spectral evidence without scoring those smoke predictions. All 17 graph sidecars were cache hits. Independent one- and two-worker object passes matched exactly, taking 12.36 s and 9.87 s with peak worker RSS of 841,364 and 559,940 KiB, respectively (excluding stage setup/aggregation). A fresh process verified every smoke receipt against live original geometry, prediction inventory and prior locked graph identity. [Smoke receipt](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/smoke-local-0192f176/smoke.json)

## Shared selection subset

Approved CPU job 7756 completed with exit 0 in 1 minute 24 seconds, using one CPU, 4 GiB requested RAM and a 15-minute limit. It scored every one of the 15 frozen configurations on all 100 ordered validation selection IDs (10,908 nodes, 1,000,000 original points and 1,710 instance rows per trial). The reference at b0 reproduced exact archived ordered partitions, instance rows and type counts. All trials retained 84.817700% known-type point accuracy. The frozen selection rule is highest observed mIoU, with tolerance 0.0005 and ties resolved by lower gamma, bandwidth closer to b0 and stable trial ID. Each of the three selected rows was the unique best within tolerance.

| Mode | Gamma | BW 0.5 mIoU (%) | BW 0.575 mIoU (%) | BW 0.65 mIoU (%) |
|---|---:|---:|---:|---:|
| Semantic control | 0 | **67.544497** | 67.213789 | 65.240112 |
| E3-01 topology | 0.5 | 40.297722 | 44.570385 | **50.002325** |
| E3-01 topology | 1 | 33.285005 | 33.849945 | 35.355629 |
| E3-02 boundary normal | 0.5 | 38.251849 | 40.276397 | **42.285928** |
| E3-02 boundary normal | 1 | 33.239958 | 33.319825 | 34.271711 |

| Selection-subset paired comparison | Delta (percentage points) | Win / tie / loss |
|---|---:|---:|
| E3-01 selected vs locked/retuned reference | -17.542172 | 8 / 12 / 80 |
| E3-02 selected vs locked/retuned reference | -25.258569 | 8 / 12 / 80 |
| E3-02 vs E3-01, both selected (same settings) | -7.716397 | 6 / 40 / 54 |
| E3-02 vs E3-01 at gamma=0.5, BW=0.5 | -2.045873 | 2 / 74 / 24 |

The independently selected BW control equals the locked reference (0.5), so only one semantic row needs full validation. E3-01 predicts a mean 72.05 clusters per subset object, versus 19.41 for the reference and 17.1 GT instances; E3-02 predicts 84.0 at its selected setting. This supports substantial oversegmentation as a failure mode of the frozen fusion/settings. No new grid was introduced. The E3-02 selection is preserved in the common receipt for the subsequent E3-02 full-validation milestone. [All trials](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/shared-sweep-7756-5b2511b3/trials.csv) · [Subset comparisons](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/shared-sweep-7756-5b2511b3/subset_comparisons.json) · [Selection handoff](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/shared-sweep-7756-5b2511b3/E3_SELECTION_HANDOFF.json)

### Shared graph and contact diagnostic

The sweep reused the 12 overlapping E3-00 cached graph objects and built the remaining 88. The common graph has 34,160 SP edges, 745,627 distinct valid cross contacts, all 10,908 nodes and all 1,000,000 points active; no isolated nodes, all-invalid edges or spectral fallbacks were observed. It includes 1,644 single-contact edges. The 100 sparse sidecars occupy 2,459,792 bytes. The separate post-prediction contact agreement diagnostic found the following fixed boundary affinities (all contacts have known GT labels and valid normals).

| Labeled contact agreement | Edges | Contacts | Median mean boundary affinity |
|---|---:|---:|---:|
| ≥ 0.9 | 18,910 | 401,810 | 0.966525 |
| ≤ 0.1 | 13,138 | 301,226 | 0.000081 |
| Mixed | 2,112 | 42,591 | 0.681240 |
| Undefined | 0 | 0 | — |

These are geometric diagnostic distributions on the shared selection objects. The E3-01 weighting uses only adjacency, and the E3-02 selection results show that adding boundary normal weights did not improve segmentation on this grid. [Coverage](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/shared-sweep-7756-5b2511b3/coverage.csv) · [Boundary diagnostic summary](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/shared-sweep-7756-5b2511b3/boundary_summary.json)

## Full validation

Approved Slurm job 7757 exited 0 in 3 minutes 17 seconds with eight CPUs, 12 GiB requested RAM and a one-hour time limit. It scored the selected topology configuration and the deduplicated locked/retuned reference on all 3,999 ordered validation objects. All 424,476 superpoints, 39,990,000 original points and 67,738 GT instance rows were covered. The gamma=0 reference matched all archived ordered partition hashes, instance rows, raw type counts and original mIoU. [Evaluation receipt](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/evaluate-7757-86cb1080/evaluation.json)

| Full-validation result | E3-01 topology (gamma 0.5/BW 0.65) | Locked/retuned reference (gamma 0/BW 0.5) |
|---|---:|---:|
| Mean object instance mIoU (%) | 50.036260 | 64.418139 |
| Known-type point accuracy (%) | 82.225001 | 82.225001 |
| Mean predicted clusters/object | 68.35 | 18.79 |
| Mean GT instances/object | 16.94 | 16.94 |
| GT split count | 49,485 | 37,414 |
| Predicted merge count | 72,484 | 37,213 |
| Unmatched GT instances | 565 | 8,097 |
| Surplus clusters | 206,142 | 15,505 |

The E3-01 independent full-validation delta is -14.381879 percentage points. The larger predicted cluster count and surplus clusters establish a strong oversegmentation failure mode at the selected fixed setting. Full validation contains the 100 selection IDs and is confirmation on the full split, not an independent held-out test. The negative result is an outcome of the frozen search and fusion protocol; the grid was not extended to try to recover the reference score.

| E2 analytic point coverage (reporting-only stratum) | Objects | E3-01 mIoU (%) | Reference mIoU (%) |
|---|---:|---:|---:|
| Zero | 187 | 64.634966 | 74.905179 |
| >0 to <25% | 409 | 60.792954 | 68.512722 |
| 25% to <75% | 1,173 | 53.024603 | 66.865317 |
| ≥75% | 2,230 | 45.267304 | 61.500516 |
| All-spline (overlapping zero-coverage group) | 183 | 65.419313 | 75.933871 |

Full validation reused 105 prior cached graphs (100 subset IDs and five other E3-00 smoke IDs) and built the other 3,894. Every graph is connected, with 1,375,550 unique SP edges from 32,069,140 original cross-SP contacts, all valid normals and all nodes/points active. There are 74,482 one-contact edges, zero isolated nodes, zero all-invalid normal edges and zero descriptor fallbacks. The common sidecars occupy 98,870,912 bytes. E3-02 can consume this full graph manifest and the already selected shared settings. The evidence includes the per-object graph statistics and coverage, plus per-type and support-bin IoU/recall counts in each trial summary. [Full graph manifest](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/evaluate-7757-86cb1080/graph_manifest.csv) · [Topology metrics](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/evaluate-7757-86cb1080/ae8bd1335a780b9a/summary.json) · [Reference metrics](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/evaluate-7757-86cb1080/9efe85a2c3d3d8f4/summary.json)

## Independent replay and paired comparison

Job 7758 exited 0 in 2 minutes 30 seconds with eight CPUs, 12 GiB and a one-hour time limit. Every full-validation graph sidecar was reused and verified. Both the selected topology and reference trial reproduced every ordered partition, active mask, instance row and raw type count; the aggregate mIoU differences were zero. A separate local comparison run paired all 3,999 objects and 67,738 instance rows. E3-01 improved 486 objects, tied on 489 and regressed on 3,024 against both reference rows (the two reference settings coincide). Representative gains, regressions and the all-spline fixture were exported using the existing node order, original points and shared graph. [Replay receipt](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/replay-7758-571a4b3a/replay.json) · [Paired comparison](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/compare-local-b057a1b3/paired/vs_locked/summary.json) · [Example figures and arrays](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/compare-local-b057a1b3/examples)

An independent verification of the final handoff recursively checked the selection, full evaluation, replay, comparison and reference artifact hashes, all 3,999 graph cache file identities, and matching SHA-256 digests of selected/reference partition, instance and active-mask files. The 16 E3-00 locked source hashes still match.

## Runtime and execution

All three approved Slurm jobs ran on CPU in `hpnet_l40s`, with one BLAS thread per worker and no GPU allocation or network forward. Observed timings are reported separately for shared preprocessing and trial computation. The stage wall time includes object execution/verification; Slurm elapsed also includes startup and result aggregation. The graph/spectral columns below sum per-object timings across workers, and therefore are not parallel wall-clock time.

| Stage | Job ID | CPUs / RAM | Slurm elapsed | Object-stage wall time | Graph builds / cache hits | Sum graph build (s) | Sum topology spectral (s) |
|---|---:|---|---|---:|---:|---:|---:|
| Shared sweep (15 trials) | 7756 | 1 / 4 GiB | 1m 24s | 72.52 s | 88 / 12 | 5.71 | 0.23 |
| E3-01 full validation | 7757 | 8 / 12 GiB | 3m 17s | 184.84 s | 3,894 / 105 | 393.87 | 16.04 |
| Independent replay | 7758 | 8 / 12 GiB | 2m 30s | 139.09 s | 0 / 3,999 | 0 | 16.02 |

MeanShift dominates the per-trial computation, while cold graph construction accounts for substantial shared full-validation cost. The warm replay spent 8.18 summed seconds checking/reading the graph cache. The full evaluation's selected topology and reference clustering times totalled 284.27 and 388.70 worker-seconds respectively; the full replay did not rebuild point contacts. Slurm peak batch RSS was 622,028 KiB, 2,232,344 KiB and 2,159,780 KiB for jobs 7756–7758. [Selection timings](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/shared-sweep-7756-5b2511b3/resources.json) · [Full evaluation timings](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/evaluate-7757-86cb1080/resources.json) · [Replay timings](../results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/replay-7758-571a4b3a/resources.json)

Actual commands (long Slurm jobs were submitted after explicit user approval):

```bash
bash run_e3_01.sh test
E3_01_WORKERS=1 bash run_e3_01.sh smoke --split val
base=results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42
smoke_json="$base/smoke-local-0192f176/smoke.json"
selection_json="$base/shared-sweep-7756-5b2511b3/selection.json"
evaluation_json="$base/evaluate-7757-86cb1080/evaluation.json"
replay_json="$base/replay-7758-571a4b3a/replay.json"
E3_01_WORKERS=1 E3_01_MEM=4G E3_01_TIME=00:15:00 bash run_e3_01.sh sweep --split val --smoke "$smoke_json"
E3_01_WORKERS=8 E3_01_MEM=12G E3_01_TIME=01:00:00 bash run_e3_01.sh evaluate --split val --selection "$selection_json"
E3_01_WORKERS=8 E3_01_MEM=12G E3_01_TIME=01:00:00 bash run_e3_01.sh replay --split val --selection "$selection_json" --evaluation "$evaluation_json"
E3_01_WORKERS=1 bash run_e3_01.sh compare --split val --selection "$selection_json" --evaluation "$evaluation_json" --replay "$replay_json"
sacct -j 7756,7757,7758 --format=JobID,State,ExitCode,Elapsed,AllocCPUS,ReqMem,MaxRSS
```

For fresh runs use the new receipt paths printed by each command. The new launcher uses separate run directories and the frozen shared graph namespace, and all prior launchers remain available.

## E3-02 handoff and pending stages

The canonical PASS E3-01 handoff is `results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/compare-local-b057a1b3/E3_01_HANDOFF.json`, SHA-256 `7587445844c96f7319af0ca4608f85a85e9df8d11ed60b884a63b3522815ac29`. The shared `E3_SELECTION_HANDOFF.json` SHA-256 is `bf0b3c453cd8720fad4f370aa9d329dc0571e6dbd50551e5898855cc9a776beb`; its `selection.json` SHA-256 is `df3b981ee022c56a729ed604b5065bac6e9dfa10bdbf32b1bc2a7c0fb6758855`. E3-02 consumes the saved boundary selection `98173599e834b493` (gamma 0.5/BW 0.65) and the complete full-validation graph cache manifest, SHA-256 `398978d50b2a5b9287b1c9d72ecc675690880055347873fdf045fd4a9b2a6882`. Both variants independently chose the identical gamma/BW, so E3-01's existing full-validation result already provides the matched-setting topology comparison. There is no need to run an additional full topology pass or repeat the subset sweep. The shared runner and companion config are ready for a later selected E3-02 evaluation and independent replay. **E3-02 full validation, final E3 method decision and held-out evaluation remain NOT RUN.** The locked reference is currently superior on both available comparisons; the final decision is reserved until the separately approved E3-02 full-validation results are known.
