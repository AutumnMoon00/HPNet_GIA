# E2-05 · Oracle analytic primitive diagnostic implementation plan

## Objective

Implement E2-05 under the run prefix e2_05_oracle_analytic. Replace only the geometry candidate type and parameter source with the existing ground-truth superpoint targets. Measure the potential effect of primitive prediction errors and candidate availability on E2-02's hybrid clustering. This is a label-dependent, validation-only diagnostic. It cannot participate in deployable method selection or establish a formal segmentation upper bound. [E2 specification §§11–12](../HPNet_E2_Geometric_Consistency_Implementation_Spec.md)

## A. Freeze the inputs and target construction

| Dependency | Contract |
|---|---|
| Parent | E1-07-localoff full-6995, seed 42, epoch 70. Resolve the checksummed E2-00 prediction cache, original point membership, candidate decoder and training-only calibration. Preserve all original points and cached semantic embeddings F. [E2-00 handoff](../results/e2/E2_00_HANDOFF-audit-7046-20604b6a.json) |
| Geometry and comparison | E2-02 exact mean member affinity at its selected sigma 0.3336180698571568, K 8, beta 0.25 and bandwidth 0.7. Verify its selection, independent replay and shared-settings handoff. Its full-validation mIoU is 64.053829%. The locked parent scored 64.418139% at bandwidth 0.5. [E2-02 handoff](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/compare-7435-47a98e4a/E2_02_HANDOFF.json) |
| Scope | The same ordered 16 smoke IDs and 3,999 validation IDs as E2-02. Freeze and verify manifest hashes. Use no parameter selection or alternative oracle bandwidths. |

Reuse the validated E0/E1 target builder in dataloader/SuperpointABCDataset.py (make_object). The winning instance is the majority among nonnegative instances with strictly more than 100 points in the original object, with the smaller ID breaking a tie. Its member points determine the target type. The parameter validity flag requires consistent type and a finite, nonzero, consistent analytic parameter slice among those members. Consume sp_type_gt, sp_param_gt, sp_param_valid and sp_label_valid directly from Validation.read. Use the existing analytic decoder and its numerical checks on these targets. Plane, sphere and cylinder are eligible. Cone layout remains unverified and splines unsupported. Record reasons for ineligible targets, invalid target flags and invalid decoded geometry. Keep candidate geometry independent of the actual GT instance IDs, which serve the existing evaluator.

Add configs/e2/e2_05_oracle_analytic.yaml, scripts/evaluate_sp_e2_oracle.py, scripts/sweep_sp_e2_oracle.py and run_e2_05.sh. Expose a distinct mandatory --oracle flag and allow only --split val. Keep the oracle in its own output namespace and keep the existing production decoder and prediction cache read-only. Verify previous source checksums before and after the implementation.

## B. Build the two paired comparisons

1. **Predicted and oracle full availability.** Use the frozen predicted types and parameter vectors for the predicted path. Use the existing decoded valid GT candidates for the oracle path. Both use the same member points for each source node, directed mean Gaussian affinity, induced graph, spectral cutoff, relative scaling and F + beta G fusion. All M superpoints and all original points enter clustering and the evaluator. Whole-object fallback uses native F at E2-02's selected bandwidth 0.7. Score instance segmentation with the existing matched mIoU and score type accuracy using the original cached raw predicted types for every path.
2. **Matched candidate availability.** Define C as the intersection of valid predicted and valid oracle candidate indices before graph construction. Restrict both directed matrices to the same ordered C × C submatrix. Rebuild each graph, recompute its pruning, degree normalization, spectrum, scaling and fusion, and score all validation objects. Save both pre-pruning candidate masks and actual active masks. Track active-mask differences in objects, node counts and original-point counts. If they differ, additionally evaluate both paths with a common active set obtained by intersecting the surviving nodes and repeatedly rebuilding graphs until agreement. Keep all objects for the matched diagnostic, including empty intersections and semantic fallback.
3. Save disjoint candidate eligibility counts in nodes and points (both valid, only predicted, only oracle, neither), reasons, support and fallback counts. Include same-type residual diagnostics on jointly valid, type-aligned nodes using every member point, with point-to-surface RMS in original ABC units. These diagnostics are label-conditioned and do not control the predicted graph or scoring.

Compare full oracle versus full predicted and matched oracle versus matched predicted on the same IDs. Also compare both full paths against the archived semantic parent and quantify changes due to restricting either method. Report per-object mIoU delta, win/tie/loss counts, matched instance rows, raw type parity, graph and point coverage, and time/RSS. Label any common-active-set result as a separate availability diagnostic. Keep oracle out of deployable rankings.

## C. Validate and execute

| Stage | Acceptance gate |
|---|---|
| Local numerical checks | Validate the target flags, cone and spline exclusions, no-eligible-node behavior and exact candidate intersection. Changing GT targets must leave the predicted path and cached raw types unchanged. Renumbering GT instances without changing target geometry must leave the oracle affinities unchanged. Confirm that the matched graph uses the correct candidate-by-candidate submatrix. |
| Smoke | Run the same 16 frozen E2-02 IDs at the locked E2-02 settings. Require the predicted partitions, masks, object scores and instance scores to match its archived full-validation rows. Require parent semantic parity at its saved bandwidth 0.5. Verify the matched candidate masks are identical, score every original point, and export paired prediction examples, eligibility reasons, and affinity matrices. |
| Full validation | Run exactly the four fixed paths and common-active-set diagnostics if applicable on all 3,999 ordered IDs. Verify complete coverage, archived predicted and semantic parity, identical raw type scores and matched candidate availability. Save a checksummed result receipt. |
| Independent replay | Re-run the fixed diagnostic on the same ordered validation IDs. Verify the object partition hashes, instance rows, target and active-mask identities, coverage, and paired scores. Publish the E2-05 handoff and report the differences in prediction quality and coverage. |

Use the same CPU-only Slurm allocation and BLAS policy as prior E2 experiments, size from the measured smoke, and obtain approval before long cluster submissions under the E2 specification. Use fresh run directories under results/e2/e2_05_oracle_analytic/e1_07_allgeom_multiscale_late_localoff/seed_42/ and logs/e2/e2_05_oracle_analytic/. The held-out split remains locked.

~~~bash
bash -n run_e2_05.sh
bash run_e2_05.sh test
bash run_e2_05.sh smoke --split val --oracle
bash run_e2_05.sh evaluate --split val --oracle --dry-run
bash run_e2_05.sh evaluate --split val --oracle
bash run_e2_05.sh replay --split val --oracle --evaluation "$evaluation_json"
~~~

## D. Report and hand off

Write docs/E2-05_Milestone_Report.md and append to EXPERIMENTS.md. Report the full and matched availability comparisons together with the original-point coverage for each. Include diagnostic residual and type agreement summaries and paired examples. Ensure the final handoff specifies validation-only oracle status, the frozen E2-02 settings, and the evaluation and replay artifact hashes. The milestone passes on reproducibility and correct diagnostic isolation regardless of whether oracle mIoU increases.
