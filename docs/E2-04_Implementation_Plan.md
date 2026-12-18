# E2-04 · Geometry-only clustering implementation plan

## Objective and scope

Implement **E2-04** with run prefix e2_04_consistency_only. Cluster E2-02's scaled geometry features G on informative objects and use the frozen semantic features F at the parent's bandwidth on objects with unusable geometry. Evaluate how much segmentation signal the geometric descriptor carries on its own. Report the method as **geometry-only with object-level semantic fallback**. Use validation only and keep earlier experiments runnable through their original launchers. [E2 specification §§10.3 and 12](../HPNet_E2_Geometric_Consistency_Implementation_Spec.md) · [E2-02 milestone report](E2-02_Milestone_Report.md)

## A. Freeze the inputs and experiment interfaces

| Input | Contract |
|---|---|
| Parent predictions and pairing | Use the checksummed E2-00 pred_v1 validation inventory, E1-07-localoff full-6995, seed 42, epoch 70. Resolve original ABC coordinates, superpoint membership, F, cached raw types, and primitive predictions with the existing validation reader. Preserve the audited analytic decoder and all original points. [E2-00 handoff](../results/e2/E2_00_HANDOFF-audit-7046-20604b6a.json) |
| Geometry source | Check E2-02's selection, replay, and handoff digests, ordered IDs, and bound source/configuration identities. Inherit its exact all-member Gaussian mean affinity, sigma = 0.3336180698571568 and K = 8. Reuse its graph, spectral, tolerance, fallback-detection and feature-scaling policies. [E2-02 handoff](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/compare-7435-47a98e4a/E2_02_HANDOFF.json) |
| Splits and semantic baseline | Reuse the ordered 16 E2-02 smoke objects, 100 frozen selection objects, and all 3,999 validation objects. Keep the 100-object selection subset separate from the smoke role. The locked parent uses bandwidth 0.5 and scored 64.418139% mIoU; E2-02 hybrid at its selected bandwidth 0.7 scored 64.053829%. Keep held-out scoring locked. [E2-02 selection](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/sweep-7433-fe682350/selection.json) |

Add configs/e2/e2_04_consistency_only.yaml, scripts/evaluate_sp_e2_geometry_only.py, scripts/sweep_sp_e2_geometry_only.py, run_e2_04.sh and tests/e2_04/. Record the starting branch, commit and workspace state. Preserve existing source, configuration, launchers, manifests, HDF5 caches, and saved results. Append execution evidence to EXPERIMENTS.md and write docs/E2-04_Milestone_Report.md.

## B. Implement the diagnostic and controls

1. Build the E2-02 directed affinity once per object with the frozen sigma, then run its induced graph, eigensolver and spectral descriptor at the frozen K. Reuse the relative pair-distance scale G = U × s(F on active rows) / s(U on active rows) with the same constant-F rule. G uses the scalar derived from F; the clustering input on geometry-usable objects consists of G's columns. Use the same inactive zero rows, no beta multiplier, and no extra normalization.
2. On informative geometry, cluster all M rows of G at the trial bandwidth. On whole-object geometry fallback, cluster native F at the parent's saved bandwidth 0.5 for **every** trial. Keep separate records for the trial bandwidth, the bandwidth actually used, graph availability and fallback reason. All M superpoints and all original points continue into scoring. Retain the cached raw types.
3. Distinguish all-node support, partial support and whole-object fallback. Report object counts, represented original points and mean object mIoU for each, and report paired deltas by these strata. Record inactive nodes and points, and how many clusters contain inactive and active nodes together. Inactive rows share a zero geometry coordinate, which can merge unsupported regions. Keep geometry eligibility and fitting independent of GT.
4. Implement a semantic-only control that directly clusters native F at 0.5. Require ordered parent partition, type and instance parity. On every fallback object require the same semantic partition as this control. Check candidate-valid and active masks against E2-02 for the same object and report whether they match. Reproduce the E2-02 hybrid on the smoke objects at its selected settings and compare G to the hybrid processor's G.

## C. Test, select bandwidth and replay

| Stage | Required evidence |
|---|---|
| Numerical and pathway tests | Verify G equals E2-02's descriptor; cluster G directly without F columns or beta; retain inactive zero rows; check uniform, empty, singleton and degenerate cases and the fixed parent bandwidth on every fallback; ensure semantic control bypasses geometry. Exercise altered GT with fixed production inputs, frozen receipt checks, split rejection and deterministic ranking. |
| Real-data smoke | Use the same 16 ordered E2-02 smoke IDs. Run semantic parity, E2-02 hybrid parity at its saved operating point checked against the matching full-validation archive, and geometry-only at bandwidths 0.5 and 0.7. Export fixed examples with point labels and support masks. Measure cached I/O, geometry, clustering, scoring, RSS and elapsed time. |
| Bandwidth selection | Keep sigma and K fixed and score only bandwidths [0.3, 0.5, 0.7, 0.85, 1.0, 1.3] on the ordered 100 IDs. Use mean object matched-instance mIoU, including fallback objects. Among trials within absolute 1e-8 of the best in fractional mIoU choose bandwidth closest to 0.5, then lexical config ID. Save all trials. |
| Full validation | Score the selected bandwidth on all 3,999 objects. Include G-only at bandwidth 0.7 as a matched numerical bandwidth diagnostic against E2-02, plus bandwidth 0.5 against the semantic parent. Deduplicate identical settings. E2-02's hybrid uses its configured bandwidth on fallback while E2-04 uses the parent bandwidth; flag that distinction in the 0.7 comparison and report non-fallback strata separately. |
| Independent replay and reporting | Reload the chosen setting in a fresh run and check ordered partition hashes, raw type scores, instance rows, masks and fallback reasons. Save paired all-object and per-instance outputs versus both comparators alongside the support-stratified reports. Publish a handoff binding the selection, replay and outputs. No positive score improvement is required for this diagnostic. |

Use unique job/run directories under results/e2/e2_04_consistency_only/e1_07_allgeom_multiscale_late_localoff/seed_42 and logs/e2/e2_04_consistency_only. Keep one BLAS thread per worker. Verify the launcher dry run and obtain approval before long Slurm submissions. Cached evaluation requires no GPU. [Slurm requirement](../HPNet_E2_Geometric_Consistency_Implementation_Spec.md#143-command-interface-and-slurm)

~~~bash
bash -n run_e2_04.sh
bash run_e2_04.sh test
bash run_e2_04.sh smoke --split val
bash run_e2_04.sh sweep --split val --dry-run
bash run_e2_04.sh sweep --split val
bash run_e2_04.sh replay --split val --selection "$selection_json"
~~~
