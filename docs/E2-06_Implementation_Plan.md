# E2-06 · Deterministic member sampling implementation plan

## Objective and scope

Implement **E2-06** under run prefix e2_06_member_sampled with three explicit subvariants S8, S16 and S32. Approximate E2-02's directed mean member affinity using at most S original member points per superpoint. Compare all three caps with the exact all-member E2-02 kernel at its selected operating point. Measure the accuracy, geometry coverage, affinity and spectral approximation errors, and actual computational cost on the same validation objects. [E2 specification §12, E2-06](../HPNet_E2_Geometric_Consistency_Implementation_Spec.md#e2-06--deterministic-member-sampling) · [E2-02 implementation plan](E2-02_Implementation_Plan.md)

This plan predeclares fixed-setting validation comparisons. Optional bandwidth or geometry retuning belongs to a separately approved equal-budget experiment. Selecting one cap for a deployable method requires a declared acceptable mIoU degradation and measured validation cost trade-off. Report all three caps and their trade-off for this milestone. The E2-02 exact implementation remains the reference for later comparisons.

## A. Freeze the inherited input and comparison contracts

| Dependency | Contract |
|---|---|
| Parent predictions | E1-07-localoff (e1_07_allgeom_multiscale_late_localoff), full-6995, seed 42, epoch 70. Resolve cached native float32 F, raw type predictions and parameter vectors from the checksummed E2-00 validation inventory. Use the same original ABC positions and point-to-superpoint membership. [E2-00 handoff](../results/e2/E2_00_HANDOFF-audit-7046-20604b6a.json) |
| Exact geometry reference | E2-02 mean member affinity. Preserve sigma = 0.3336180698571568 (4 × the frozen training scale s0 = 0.0834045174642892), K = 8, beta = 0.25, MeanShift bandwidth = 0.7, and all numerical policies. Resolve these values from the verified selection and replay receipts; these numbers are check values. The exact reference scored 64.053829% mIoU. [E2-02 handoff](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/compare-7435-47a98e4a/E2_02_HANDOFF.json) |
| Semantic control | At beta = 0 use F directly at the parent's saved bandwidth 0.5. The locked parent scored 64.418139% on full validation. For an ordinary hybrid trial's whole-object geometry fallback use F at the trial bandwidth 0.7, following E2-02. |
| Candidate eligibility | Use the frozen analytic decoder. Preserve all original candidate IDs and reasons. The full-validation candidate-valid footprint is 243,683 of 424,476 nodes, representing 27,305,948 of 39,990,000 original points. Candidate eligibility derives from the cached predictions. |
| Smoke fixtures | Reuse the ordered 16 IDs in the E2-02 smoke run's smoke_ids.txt, SHA-256 bf6d7a84bd4683457bb8bbb2eedc91733662ebad8ca02d53f053a9acc96dc725. The fixtures include object 42057 with 519 superpoints. [Smoke IDs](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-local-fa841677/smoke_ids.txt) |
| Validation manifests | The locked parent has 100 ordered selection IDs and 3,999 ordered full-validation IDs, with newline-terminated list digests 706ca2d1983c6ded18c1b83cf3823af6e71ef9e7bb9355f8cc3988836cbcfefb and ac608112bae1a7e8816f46b8c4c65c04d090e1f8e4043a6fba6e48194760f7e6 respectively. Evaluate each cap on all 3,999 objects. The selection IDs are retained for provenance and any future approved retuning. [Full validation IDs](../results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/sweep-7433-fe682350/validation_ids.txt) |

Verify the E2-00 and E2-02 handoff digests before using them. Expected SHA-256 values are 42f584ec314c2d022f89505ba4e78be3b289e565a8ddb75cabe8f7d0ceee686c and a29950b1331eb29279913e9e9152b18b788a9434700f8a09f54e5434e700ba01. Require PASS status and validate the bound selection, replay, raw prediction inventory, ordered IDs, numeric policy, and shared source and dependency checksums. Reuse the existing Validation reader and E2-02's exact saved outputs when their bindings verify. Verify the fresh exact reference and semantic control against the archived ordered object hashes, raw type numerators/denominators and instance rows. Use the current E2-02 result as the reference irrespective of later oracle diagnostics.

## B. Implement stable nested member sampling

Let M be the frozen number of nodes, N the original point count, S_i the set of original row IDs belonging to node i, and V the ordered valid predicted candidates. For each cap s in {8,16,32}, construct T_i(s) with |T_i(s)| = min(|S_i|,s). Keep all rows for any node whose size is at most the cap, including singletons. Select without replacement from larger groups.

Use the following reproducible policy, version member_hash_v1, with sampling seed 42 frozen in configuration. Object IDs are strings, including leading zeros. The stable superpoint ID is its contiguous index in the frozen parent node order (the original point2sp value). The row ID is the original zero-based point row index prior to grouping. Carry these IDs through any temporary reordering.

~~~python
# ASCII encoding; object_id is the original manifest string.
message = f"e2_06_member_hash_v1|{seed}|{object_id}|{stable_node_id}|{original_row_id}"
key = hashlib.sha256(message.encode("ascii")).digest()
# Rank by (key, original_row_id) ascending.
~~~

Rank within each source group once using the same seed and key for all caps. Take the first min(n_i,s) ranked members. Therefore T_i(8) is a subset of T_i(16), which is a subset of T_i(32). Use original row order when passing the retained indices to the affinity kernel, supporting exact equivalence with E2-02 when the cap retains every member. A node with at most eight points needs no hashing. Process one object's membership at a time; hash each larger group's rows once when constructing all three caps together. A standalone evaluation for one cap must produce the identical indices, independent of worker count, chunk size and Python hash randomization.

The sampler accepts only stable IDs, membership, cap and seed. Derive and check sampled counts independently for all M nodes. Do not select points per target primitive, use GT labels or purity to filter members, or deduplicate identical XYZ coordinates. Distinct original rows can share coordinates. Save the original sampled row IDs in fixed examples and per-object per-cap index digests in each full run. Use the existing arrays_sha helper on canonical int64 row-index and sample-count arrays. Record the version, seed, cap, ordered ID convention, original mapping digest, and the index hash. Store sampled counts and per-node original counts for inspection. Use new run directories for artifacts.

## C. Approximate the E2-02 affinity with the existing kernel

For every valid source i and target primitive j, compute

$$
\widehat W_{ij}^{(s)} =
\frac{1}{|T_i(s)|}
\sum_{p \in T_i(s)}
\exp\left(-\frac{q(p,\theta_j)}{2\sigma^2}\right),
\quad q(p,\theta_j) = d(p,\theta_j)^2.
$$

This estimates E2-02's full-member mean under uniform sampling without replacement. The deterministic hash ranking supplies a pseudorandom member order; the resulting affinity matrix is an approximation when groups are truncated. Spectral normalization and clustering are nonlinear, so this statement about the mean does not imply unbiased segmentation.

Reuse utils.sp_member_affinity.member_affinities with a temporary sampled view rather than introducing a second Gaussian definition. Its counts argument must match the rows supplied to it.

~~~python
indices = original_order_sample_indices
sample_counts = np.bincount(point2sp[indices], minlength=M)
weights = member_affinities(points[indices], point2sp[indices], sample_counts,
                            kinds, decoded, candidates, [sigma], **chunk_policy)
~~~

The sample counts belong only to affinity construction. Keep the original N-point membership, original sp_size, original node features and candidate primitive parameters for graph construction, fusion, clustering, point-label expansion, scoring and coverage reports. The graph still has the same ordered V × V directed matrix regardless of cap. Reuse the identical candidate-sized matrix representation, float64 arithmetic, point_chunk=2048, candidate_chunk=32, graph pruning, spectral cutoff, normalization, RMS scale, and MeanShift policy from E2-02. The sampling cap changes the number of residual evaluations; it can also change the graph weights, post-pruning active masks, retained spectral rank and fallback decisions. Preserve all M rows in F + beta G. Whole-object geometry fallback uses the native F at bandwidth 0.7. Beta = 0 bypasses the sampler and geometry.

No full N × M or N × N arrays should be introduced. Store object-local graph matrices and diagnostic pair distances only at node scale; use the existing bounded residual kernel. Maintain original-row identity throughout the sampled view. Report exact and sampled residual pair counts on the valid induced graph (sum of source member or sample counts times |V|). Distinguish those counts from the number of graph weights |V|².

## D. Source layout and runner

| Proposed new file | Responsibility |
|---|---|
| configs/e2/e2_06_member_sampled.yaml | Run prefix, method ID, caps, seed and sampler version, frozen E2-02 receipts, smoke/manifest hashes, numeric policy. |
| utils/sp_member_sampling.py | Stable sampling and audit metadata in a small pure NumPy/Python interface. |
| scripts/evaluate_sp_e2_sampled.py | Sampled affinity adapter, shared graph/scorer, numerical comparison and runtime measurement. |
| scripts/sweep_sp_e2_sampled.py | Fixed settings validation runner, per-cap report, independent replay and handoff. No tuning during this milestone. |
| run_e2_06.sh and tests/e2_06/ | Dedicated validation launcher and targeted regression checks. |
| docs/E2-06_Milestone_Report.md and EXPERIMENTS.md | Execution and measured results. |

Reuse scripts.sp_e2_validation.Validation.read for input verification; reuse MatrixPostprocessor, member_processor, score_prediction and point_export from scripts/evaluate_sp_e2_members.py, and the existing ranking-independent paired report helpers. The prior launchers, sources, configs, model and data caches, and saved results are treated as read-only. Add new modules rather than changing source files whose checksums are bound by E2-00 through E2-05 receipts. Record the starting branch, HEAD and worktree state, and recheck prior source hashes and applicable regressions before handoff.

Namespace each configuration by method, cap, seed, sampler version and exact inherited trial settings. A cap of 8 with identical trial settings receives a distinct ID from cap 16 or the exact method. Bind artifacts to the cache/manifest, sampled row indices, source and configuration versions. The runner must accept only validation as the scoring split. Resolve geometry settings from E2-02; reject arbitrary changes to them for the primary fixed comparison.

## E. Evaluate approximation and cost

Run the exact reference plus all three caps on identical ordered IDs. Use E2-02's candidate mask in every path. Preserve the same raw predicted point types and scoring denominators.

| Diagnostic | Definition and reporting |
|---|---|
| Sample workload | For each cap count retained member rows, truncated nodes, retained-row fraction, sample count distribution and residual point–candidate pairs. Compute active point coverage with original point counts. |
| Affinity error | Compare exact W and sampled W on the same ordered V × V matrix, before graph pruning. Record per-object mean absolute error, RMS error, maximum error and p95 absolute error. Include pair counts and distinguish equal-object means from pair-weighted means across objects. Report empty graph count explicitly. |
| Active mask and rank | Require identical candidate-valid masks. Record actual post-pruning masks, active node/point symmetric differences, retained positive rank and fallback reasons. Report the number of objects where these differ. |
| Spectral geometry error | Compare Euclidean pair distances between the shared spectral-node coordinates U and, separately, between the scaled descriptors G on the intersection of exact and sampled active IDs. Use the original node order. Report absolute MAE, RMSE and p95 and count of comparable unordered pairs for objects with at least two common active nodes and usable descriptors in both paths. Distinguish skipped degenerate/fallback cases. Distances avoid eigenvector sign or tied-eigenspace basis ambiguity. |
| Full-point segmentation | Use existing rectangular Hungarian matched instance mIoU and raw type accuracy on all N rows. Report full-validation mIoU for each cap, paired deltas vs E2-02 and vs the semantic parent, win/tie/loss, original-point adjusted Rand index against exact E2-02 partitions, and per-instance/support breakdowns. Include all fallback objects. |
| Runtime and memory | Time sampling, cache/source read, residual computation, Gaussian and aggregation, graph and eigensolver, fusion, MeanShift, expansion/scoring and end-to-end wall time. Report CPU RSS and p95, mean and median timing and residual pair counts. Separate real CPU time savings from the reduction in residual pairs. |

Measure cost using comparable standalone passes for the exact reference and each cap with the same object order, CPU allocation, environment, chunk settings and thread counts. A combined paired-diagnostic pass may reuse reads, ranking or exact weights for error calculations; label its timing accordingly. For the standalone measurements start each method in a fresh worker pool, include ranking and sample selection in sampled cost, and exclude work belonging to other variants. Use a fixed warm-up policy and record node/CPU allocation and cache state. If filesystem caching affects comparisons, report this limitation and use geometry-stage timing for the direct kernel cost comparison. The cached benchmark measures postprocessing, with the frozen forward time separate.

Export paired examples for the fixed 16 fixtures and at least five biggest gains, five biggest losses and five representative unchanged objects relative to exact E2-02 for the compared caps. Include original XYZ, membership, original GT for inspection, sampled row IDs/counts, predicted labels expanded to the full object, exact and sampled affinities and spectral/active masks. Heatmaps use identical node order and a common color scale. Dense diagnostics are bounded to the chosen objects.

## F. Checks, smoke, and execution

| Gate | Required evidence |
|---|---|
| Sampler | Test sizes 1, 2, 8, 9, 16, 17, 32, 33 and larger groups; exact sizes, no duplicate row IDs, all members retained below the cap, same original IDs under row/group reordering while stable identities are carried, nested subsets, stable replay across worker count/hash seed/chunk sizes and fixed digest expectations. Reject malformed membership or invalid cap/seed. |
| Numerical kernel | Compare sampled W with a direct loop on hand-selected rows and sample-count denominators, including unequal group sizes, mixed analytic types, duplicate coordinates and unsupported sources. All-member sampling reproduces the exact kernel and graph/spectral distances and partition within the frozen tolerances. Include empty/one-node V and zero/degenerate geometry. |
| Isolation and integration | With fixed geometry and prediction inputs, perturb GT and confirm sampled indices, W and cluster labels agree. Check original counts and full-point expansion are preserved. Require beta-zero semantic parity and verify candidate masks against E2-02. Check split and receipt rejection, configuration identity and reduced-run replay of all caps. |
| Smoke | Run all caps and exact reference at locked E2-02 settings on the same 16 objects. Check exact archived E2-02 and parent parity and sample hash determinism. Record approximation metrics and stage cost including the high-node-count fixture before scheduling long runs. |
| Full validation | Run exact E2-02 and caps 8,16,32 at the fixed settings on all 3,999 validation objects. Require exact E2-02/parent parity, identical IDs, complete point coverage, raw type parity and matching candidate masks. Publish all accuracy, error and cost comparisons. |
| Independent replay | Re-run the fixed sampled variants on all 3,999 IDs in a fresh job, compare ordered sample hashes, partitions, candidate/active masks and instance records and mIoU within 1e-8 fractional units. Check numerical approximation diagnostics within their declared tolerances and publish the handoff. |

Use the same CPU allocation as the earlier frozen-cache E2 runs as a starting point (eight workers, 12 GiB RAM and an allocation based on the smoke timings). Cap BLAS threads at one per worker and use no GPU allocation. Use fresh run directories under results/e2/e2_06_member_sampled/e1_07_allgeom_multiscale_late_localoff/seed_42/ and logs/e2/e2_06_member_sampled/. Obtain approval before long Slurm submissions under the E2 specification, then run replay after evaluation succeeds. Held-out scoring remains locked.

~~~bash
bash -n run_e2_06.sh
bash run_e2_06.sh test
bash run_e2_06.sh smoke --split val
bash run_e2_06.sh evaluate --split val --dry-run
bash run_e2_06.sh evaluate --split val
bash run_e2_06.sh replay --split val --evaluation "$evaluation_json"
~~~

## G. Report and hand off

Write docs/E2-06_Milestone_Report.md and append a chronological entry to EXPERIMENTS.md. Provide a table for exact E2-02 and S8/S16/S32 with mIoU, delta vs exact (pp), candidate/active point coverage, fallback count, affinity error, residual pair workload, CPU time and memory. Report spectral approximation and partition agreement separately with denominators. Publish all per-object and per-instance outputs, sample hashes, timing diagnostics and paired comparisons. Include the validated exact E2-02 receipt, original manifests, cap settings and sampling policy, ordered index digests, code/dependency hashes, evaluation and replay receipts, and artifact digests in E2_06_HANDOFF.json.

The milestone passes when all fixed-cap comparisons and replay are reproducible, the full-member reference and original scoring contract verify, and the computational cost and accuracy trade-offs are documented. Report every cap even if none improves the exact method. A later choice of an efficiency variant or retuning protocol requires a separate declared validation decision.
