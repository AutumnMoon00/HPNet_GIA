# E2-07 · Plane-moment RMS optimization implementation plan

## Objective

Implement E2-07 under run prefix e2_07_plane_moment_rms. Compute the plane columns of E2-03's mean squared residual matrix exactly from original member centroids and full population covariances. Keep exact all-member residuals for other supported analytic types. Assess numerical equivalence and actual computational cost at the locked E2-03 settings. [E2 specification §12](../HPNet_E2_Geometric_Consistency_Implementation_Spec.md) · [E2-03 plan](E2-03_Implementation_Plan.md)

## A. Freeze the reference

| Input | Contract |
|---|---|
| Parent | E1-07-localoff full-6995, seed 42, epoch 70. Resolve E2-00's validated native embeddings, type and parameter predictions, original ABC coordinates and point-to-superpoint membership. [E2-00 handoff](../results/e2/E2_00_HANDOFF-audit-7046-20604b6a.json) |
| Exact comparator | E2-03 member RMS residual with sigma 0.3336180698571568, K 8, beta 0.25, MeanShift bandwidth 0.7. Its full-validation mIoU is 64.048721%. Resolve actual settings from its checksummed selection and replay. [E2-03 handoff](../results/e2/e2_03_member_rms_residual/e1_07_allgeom_multiscale_late_localoff/seed_42/compare-7438-8671158f/E2_03_HANDOFF.json) |
| Decoder | Preserve the audited analytic decoder and eligibility. Use decoded unit plane normal and the corresponding normalized plane offset. Candidate-valid IDs and raw type predictions are identical across the two paths. |
| Scope | Reuse the ordered 16 smoke fixtures and all 3,999 validation objects. Verify the frozen ID digests and receipts. No hyperparameter search. The semantic parent at bandwidth 0.5 is the control. |

Check the E2-00 handoff digest 42f584ec314c2d022f89505ba4e78be3b289e565a8ddb75cabe8f7d0ceee686c and E2-03 handoff digest 6fb06bad4326e76899cfa7b4cd28666b1528ac12fa19712bbb638f394b5ac3f3. Validate their bound artifact, source and dependency checksums, selection, replay, numeric policy and ordered manifests. Use the existing Validation reader and score every original point. Prior held-out results are historical evidence. E2-07 equivalence and performance decisions use validation only.

## B. Implement population moments and plane columns

For original source member positions p, compute the float64 centroid c = mean(p) and full 3 by 3 population covariance C = mean((p-c)(p-c)^T), using the original group size as divisor. For a decoded plane with unit normal n and offset d, the E2-03 mean squared residual is

~~~text
mean((n^T p - d)^2) = (n^T c - d)^2 + n^T C n
~~~

1. Validate membership, positive original counts, finite XYZ, and ordered candidate IDs. Compute moments from the verified original points, with stable grouping in node order and a centered two-pass float64 calculation. Preserve off-diagonal covariance terms, including degenerate and singleton groups. The latter have covariance zero. Use no GT, E1 PCA ratios, normalization of spatial coordinates or sample covariance divisor.
2. Use a blocked quadratic contraction (einsum or equivalent) to fill the plane candidate columns in original order. Evaluate the variance term with a scale-aware roundoff tolerance proportional to machine epsilon, covariance magnitude and squared normal norm. Clip only tiny negative roundoff to zero. Reject a materially negative variance or nonfinite residual.
3. For non-plane columns, reuse the existing exact E2-03 member RMS kernel on the identical source rows and primitive parameters. For the scored V × V block, remap the retained source IDs to a compact membership view and use every original member of those sources. Restore the exact candidate column order. For debug exports compute all source rows with valid target columns. An object without valid plane columns skips moment construction.
4. Apply the existing Gaussian once to mean squared residual. Preserve E2-03 graph symmetrization, diagonal, degree pruning, spectral cutoff, normalization and F + beta G fusion. Use the same candidate mask and score all original rows, including unsupported nodes. The plane identity applies to the RMS aggregation in E2-03. E2-02 averages Gaussian weights and requires a different calculation.
5. The kernel saves moment construction, plane pair contraction and explicit non-plane residual times and workloads. Its memory is bounded by the original points, per-node moments and current graph-sized columns. Use the same 2048-point and 32-candidate blocks for the explicit reference. No dense point-by-point arrays.

## C. Numerical equivalence and performance contract

Compare explicit E2-03 and optimized mean-q and W on the same induced candidate order. Require per-element agreement at absolute tolerance 1e-12 plus relative tolerance 1e-10 for both, and report maximum absolute error, MAE and RMSE overall and by plane/non-plane columns. Require identical pre-pruning eligibility. Compare active IDs, retained rank and fallback reasons, and compare pairwise U and scaled G distances on common active nodes to avoid spectral sign ambiguity. Use 1e-6 absolute and relative tolerance for these distances. Require full partition equivalence modulo labels, identical original-point type scoring and matching instance IoU. Investigate any differences before marking E2-07 an equivalent optimization.

If roundoff changes exact uniform-affinity, pruning or eigenvalue cutoff decisions, diagnose the sensitivity with the explicit reference. Document any narrowly scoped numerical fallback with its trigger and frequency, verify it without looking at segmentation scores, and include its cost in timing. Keep actual equivalence evidence and numerical tolerances in the report.

Measure exact and optimized standalone passes with the same IDs, CPU resources, thread policy and fresh workers. Include moment construction, explicit residuals, affinity, graph, eigensolver, fusion, clustering, scoring and I/O in their respective costs. Separate combined diagnostic timing from standalone runtime. Report point-to-primitive pairs removed, plane node-to-candidate contractions, CPU peak RSS and per-object median/mean/p95 times. The exact numerical gate is independent of observed speedup.

## D. Source layout and run interface

Add configs/e2/e2_07_plane_moment_rms.yaml, utils/sp_plane_moment_rms.py, scripts/evaluate_sp_e2_plane_moments.py, scripts/sweep_sp_e2_plane_moments.py, run_e2_07.sh and tests/e2_07/. Reuse MatrixPostprocessor, the existing explicit member RMS kernel and shared scoring/report helpers. Keep earlier experiment source, configs, launchers, caches and results intact. Record the initial branch, HEAD, worktree state and previous source checksums.

| Stage | Acceptance criteria |
|---|---|
| Numerical checks | Compare against explicit points on uneven group sizes, singleton, coincident and translated points, oblique planes with correlated covariance, mixed plane/cylinder/sphere candidates, reordered indices, empty and all-non-plane graphs. Verify invalid input rejection and beta-zero bypass. |
| Smoke | Same 16 frozen E2-03 fixtures. Verify the exact E2-03 and semantic archive, numerical matrices, spectral distances and partitions. Save joint examples and workload/timing evidence. |
| Full validation | Score both methods and semantic control on all 3,999 validation IDs. Require full exact E2-03 archive parity and matrix equivalence. Report any spectral, mask or partition deviations rather than dropping objects. Save paired per-object and per-instance metrics. |
| Independent replay | Verify full ordered partitions, instance rows, masks and diagnostic summaries against the evaluation. Bind checksummed artifacts to the locked settings and publish a handoff. |

Use separate fresh stage directories under results/e2/e2_07_plane_moment_rms/e1_07_allgeom_multiscale_late_localoff/seed_42/ and logs/e2/e2_07_plane_moment_rms/. Start with eight CPU workers, 12 GiB RAM and one BLAS thread per worker, then size the time allocation from the smoke. Obtain approval before long Slurm submissions under the E2 specification. This validation runner accepts val only. The previous held-out phase remains recorded separately.

~~~bash
bash -n run_e2_07.sh
bash run_e2_07.sh test
bash run_e2_07.sh smoke --split val
bash run_e2_07.sh evaluate --split val --dry-run
bash run_e2_07.sh evaluate --split val
bash run_e2_07.sh replay --split val --evaluation "$evaluation_json"
~~~

## E. Report and hand off

Write docs/E2-07_Milestone_Report.md and append execution results to EXPERIMENTS.md. Save exact and optimized per-object and per-instance records, candidate/active masks, numerical comparisons and paired examples with identical node order. Report mean-q and W errors, spectral pair distance errors, partition agreement, mIoU, coverage, fallbacks and measured workload and timing. Include checksums, configuration and source versions, manifest identities, evaluation and replay receipts in E2_07_HANDOFF.json. The optimization passes when numerical equivalence and reproducible scoring are verified. Runtime improvement is a measured outcome.
