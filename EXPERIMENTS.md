# HPNet experiment tracker

## E0-00 · ABCParts superpoint data audit

Submit the full audit from the repository root with `bash run_e0_00_data_audit.sh`. For a reproducible pilot covering 34 random objects in each split, use `bash run_e0_00_data_audit.sh sample`. Both commands submit a CPU job, create the log directory before submission, and run the E0-00 unit tests first. Slurm stdout and stderr live in `logs/e0_00_data_audit/<job>.{out,err}`.

The first full run writes [the audit report](results/e0/e0_00_data_audit/AUDIT.md). Each later run gets its own output directory. A finished audit can identify training blockers. Check its `AUDIT.md` and `manifest_issues.csv` before interpreting split statistics. The run history records job start and exit in UTC.

### Data and metric conventions

- Fixed object IDs come from the original `ABC_final/{train,val,test}_data.txt`. Every run snapshots all three manifests and its selected IDs. The prepared training list omits `04722`, `10317`, `21759`, and `22497`. The audit keeps these IDs in the expected split and reports coverage separately.
- The reader checks the prepared GEON centroids, normal flags, counts, majority labels, types, purity, and `abcparts/{point2sp,source_superpoint_id,T_param}` against source GEON and original ABC rows. It checks the XYZ hash and reconstructs the graph-cut IDs in original point order. Coordinates use the original ABC frame, with no additional normalization.
- Partition purity votes over nonnegative original instances. All member points count in the denominator. A tie goes to the smallest ID. The accuracy ceiling sums winning votes over all original points. The audit reports both majority-owned SPs per instance (including zero) and all intersecting SPs per instance. Impure-point fraction counts every point in an impure SP.
- For supervision the reader applies HPNet’s strict **more than 100 original points per instance** rule. It returns contiguous object-local IDs, the winning eligible instance’s majority known type, and a separate eligible-point ceiling. The split distributions distinguish raw partition purity (`raw_purity`) from eligible winning votes divided by all member points (`sp_purity`).
- Analytic parameter targets use the existing sphere, plane, cylinder and cone slices. A target requires consistent type and finite, nonzero, mutually consistent active rows for the winning instance (relative tolerance 1e-5, absolute tolerance 1e-6). Other slices are zero. Unsupported or inconsistent parameters mask only parameter supervision.
- Normals use the existing unit-vector mean. At mean length at most 1e-8 the reader uses the dominant unsigned normal axis, making its largest-magnitude component positive. An eigenvalue gap at most 1e-8 leaves the node flagged invalid. The audit reports cancellation, low resultant length, and original normal norms. Missing objects and schema/alignment failures require review. As a provisional definition of severe degeneration, the report also flags any split with at least 1% unsupervised objects, fallback normals, or invalid normals (the last two denominators are nodes).

### Run history

Pilot verification on 2026-11-20 used Slurm job `4265` on branch `exp-00` at base commit `6aacee4`. All seven tests and all 102 selected HDF5 records passed. The mean per-object partition accuracy ceilings were 96.66% on train, 95.94% on validation, and 95.95% on test. All 102 objects had eligible supervision and all 11,380 aggregated normals were valid. The full audit was pending at this handoff. [Pilot report](results/e0/e0_00_data_audit_samples/4265/AUDIT.md)

| UTC | Experiment | Slurm job | Scope | Event | Results | Logs |
|---|---|---:|---|---|---|---|
| 2026-11-20T15:47:20Z | E0-00 | 4264 | sample | Running | [4264](results/e0/e0_00_data_audit_samples/4264) | [out](logs/e0_00_data_audit/4264.out) · [err](logs/e0_00_data_audit/4264.err) |
| 2026-11-20T15:47:29Z | E0-00 | 4264 | sample | Audit finished | [4264](results/e0/e0_00_data_audit_samples/4264) | [out](logs/e0_00_data_audit/4264.out) · [err](logs/e0_00_data_audit/4264.err) |
| 2026-11-20T15:49:05Z | E0-00 | 4265 | sample | Running | [4265](results/e0/e0_00_data_audit_samples/4265) | [out](logs/e0_00_data_audit/4265.out) · [err](logs/e0_00_data_audit/4265.err) |
| 2026-11-20T15:49:15Z | E0-00 | 4265 | sample | Audit finished | [4265](results/e0/e0_00_data_audit_samples/4265) | [out](logs/e0_00_data_audit/4265.out) · [err](logs/e0_00_data_audit/4265.err) |
| 2026-11-20T16:30:35Z | E0-00 | 4266 | full | Running | [4266](results/e0/e0_00_data_audit) | [out](logs/e0_00_data_audit/4266.out) · [err](logs/e0_00_data_audit/4266.err) |
| 2026-11-20T16:46:16Z | E0-00 | 4266 | full | Audit finished | [4266](results/e0/e0_00_data_audit) | [out](logs/e0_00_data_audit/4266.out) · [err](logs/e0_00_data_audit/4266.err) |

## E0-01 · XYZ and normal superpoint baseline

The [milestone report](docs/E0-01_Milestone_Report.md) records the checks, observed metrics, run commands and artifact locations for milestones C and D.

At the epoch-5 handoff, pilot job 4370 scored 62.58% matched mIoU on the 100-object validation subset at bandwidth 0.5. At fixed bandwidth 0.85, mIoU improved from 18.72% at initialization to 54.42%. Full job 4372 waits for successful pilot completion and validation confirmation. [First pilot sweep](results/e0/e0_01_xyz_n_k8_uniform/seed_42/pilot-4370/epoch_5/summary.json)

The frozen training split uses the 23,996 verified objects from job 4266. Prepared files and manifest entries were missing for `04722`, `10317`, `21759`, and `22497`. Validation has 3,999 objects and test has 4,111. The split lists, two overfit lists, and seeded 100-object validation subset have [SHA-256 checksums](configs/e0/manifests/SHA256SUMS). The one-object diagnostic uses `00001`, with 45 superpoints and seven eligible instances.

The first graph ranks neighbors by squared XYZ distance times three minus twice the normal dot product (the normal factor is applied multiplicatively). Candidate and retained counts both equal `min(8, M-1)`. Singletons use one self edge. Subsequent graphs use learned features. Group normalization supports one-node training. Only centroid and normal enter the network. Raw type IDs 0–9 retain the names in the prepared schema. Plane, cylinder and cone direction vectors are normalized. Analytic MSE averages the active coordinates per node and then the supervised nodes per object. E0-00 target masks replace legacy per-type outlier skipping. Every eligible node participates regardless of size and purity.

Overfit runs measure initialization and final metrics at bandwidth 0.85 on their training IDs. Smoke uses three frozen validation examples. Pilot and full runs select on the same 100 validation IDs and confirm the frozen pair on all 3,999. Full training starts from seed 42 independently of the pilot. Each validation check sweeps six raw-embedding bandwidths. Ties favor the earliest epoch, then the lowest bandwidth. Held-out evaluation uses the selected full-run checkpoint. [Frozen configuration](configs/e0/e0_01_xyz_n_k8_uniform.yaml)

Training averages gradients across supervised objects in each eight-object window, including the final partial window. Process-local caching keeps validated E0-00 arrays for repeated access. Each run times cached and uncached reads on fixed IDs and checks equality. Evaluation measures synchronized forward time and object-read-through-scoring time, excluding diagnostic losses, plots and disk export. Splits count GT instances touching multiple predicted clusters. Merges count predicted clusters touching multiple GT instances. Recall uses matched IoU ≥ 0.5, grouped by intersecting superpoints. [Partition size and purity distributions](results/e0/e0_00_data_audit/figures/partition_distributions.png)

| UTC | Experiment | Slurm job | Scope | Event | Results | Logs |
|---|---|---:|---|---|---|---|
| 2026-11-23T16:00:57Z | E0-01 | 4364 | test | Queued | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/test-4364) | [out](logs/e0_01_xyz_n_k8_uniform/4364.out) · [err](logs/e0_01_xyz_n_k8_uniform/4364.err) |
| 2026-11-23T16:00:57Z | E0-01 | 4364 | test | Running | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/test-4364) | [out](logs/e0_01_xyz_n_k8_uniform/4364.out) · [err](logs/e0_01_xyz_n_k8_uniform/4364.err) |
| 2026-11-23T16:01:07Z | E0-01 | 4364 | test | Failed (1) | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/test-4364) | [out](logs/e0_01_xyz_n_k8_uniform/4364.out) · [err](logs/e0_01_xyz_n_k8_uniform/4364.err) |
| 2026-11-23T16:01:45Z | E0-01 | 4365 | test | Queued | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/test-4365) | [out](logs/e0_01_xyz_n_k8_uniform/4365.out) · [err](logs/e0_01_xyz_n_k8_uniform/4365.err) |
| 2026-11-23T16:01:45Z | E0-01 | 4366 | overfit-one | Queued | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/overfit-one-4366) | [out](logs/e0_01_xyz_n_k8_uniform/4366.out) · [err](logs/e0_01_xyz_n_k8_uniform/4366.err) |
| 2026-11-23T16:01:46Z | E0-01 | 4366 | overfit-one | Running | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/overfit-one-4366) | [out](logs/e0_01_xyz_n_k8_uniform/4366.out) · [err](logs/e0_01_xyz_n_k8_uniform/4366.err) |
| 2026-11-23T16:01:46Z | E0-01 | 4365 | test | Running | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/test-4365) | [out](logs/e0_01_xyz_n_k8_uniform/4365.out) · [err](logs/e0_01_xyz_n_k8_uniform/4365.err) |
| 2026-11-23T16:01:55Z | E0-01 | 4365 | test | Completed | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/test-4365) | [out](logs/e0_01_xyz_n_k8_uniform/4365.out) · [err](logs/e0_01_xyz_n_k8_uniform/4365.err) |
| 2026-11-23T16:02:00Z | E0-01 | 4366 | overfit-one | Completed | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/overfit-one-4366) | [out](logs/e0_01_xyz_n_k8_uniform/4366.out) · [err](logs/e0_01_xyz_n_k8_uniform/4366.err) |
| 2026-11-23T16:02:15Z | E0-01 | 4367 | overfit-ten | Queued | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/overfit-ten-4367) | [out](logs/e0_01_xyz_n_k8_uniform/4367.out) · [err](logs/e0_01_xyz_n_k8_uniform/4367.err) |
| 2026-11-23T16:02:15Z | E0-01 | 4368 | smoke | Queued | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/smoke-4368) | [out](logs/e0_01_xyz_n_k8_uniform/4368.out) · [err](logs/e0_01_xyz_n_k8_uniform/4368.err) |
| 2026-11-23T16:02:16Z | E0-01 | 4368 | smoke | Running | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/smoke-4368) | [out](logs/e0_01_xyz_n_k8_uniform/4368.out) · [err](logs/e0_01_xyz_n_k8_uniform/4368.err) |
| 2026-11-23T16:02:16Z | E0-01 | 4367 | overfit-ten | Running | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/overfit-ten-4367) | [out](logs/e0_01_xyz_n_k8_uniform/4367.out) · [err](logs/e0_01_xyz_n_k8_uniform/4367.err) |
| 2026-11-23T16:02:30Z | E0-01 | 4368 | smoke | Completed | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/smoke-4368) | [out](logs/e0_01_xyz_n_k8_uniform/4368.out) · [err](logs/e0_01_xyz_n_k8_uniform/4368.err) |
| 2026-11-23T16:02:49Z | E0-01 | 4367 | overfit-ten | Completed | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/overfit-ten-4367) | [out](logs/e0_01_xyz_n_k8_uniform/4367.out) · [err](logs/e0_01_xyz_n_k8_uniform/4367.err) |
| 2026-11-23T16:03:31Z | E0-01 | 4369 | evaluate | Queued | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/evaluate-4369) | [out](logs/e0_01_xyz_n_k8_uniform/4369.out) · [err](logs/e0_01_xyz_n_k8_uniform/4369.err) |
| 2026-11-23T16:03:31Z | E0-01 | 4370 | pilot | Queued | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/pilot-4370) | [out](logs/e0_01_xyz_n_k8_uniform/4370.out) · [err](logs/e0_01_xyz_n_k8_uniform/4370.err) |
| 2026-11-23T16:03:31Z | E0-01 | 4370 | pilot | Running | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/pilot-4370) | [out](logs/e0_01_xyz_n_k8_uniform/4370.out) · [err](logs/e0_01_xyz_n_k8_uniform/4370.err) |
| 2026-11-23T16:03:31Z | E0-01 | 4369 | evaluate | Running | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/evaluate-4369) | [out](logs/e0_01_xyz_n_k8_uniform/4369.out) · [err](logs/e0_01_xyz_n_k8_uniform/4369.err) |
| 2026-11-23T16:03:39Z | E0-01 | 4369 | evaluate | Completed | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/evaluate-4369) | [out](logs/e0_01_xyz_n_k8_uniform/4369.out) · [err](logs/e0_01_xyz_n_k8_uniform/4369.err) |
| 2026-11-23T16:04:01Z | E0-01 | 4371 | full | Queued | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4371) | [out](logs/e0_01_xyz_n_k8_uniform/4371.out) · [err](logs/e0_01_xyz_n_k8_uniform/4371.err) |
| 2026-11-23T16:04:01Z | E0-01 | 4371 | full | Running | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4371) | [out](logs/e0_01_xyz_n_k8_uniform/4371.out) · [err](logs/e0_01_xyz_n_k8_uniform/4371.err) |
| 2026-11-23T16:04:27Z | E0-01 | 4371 | full | Cancelled during preflight to enforce pilot dependency | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4371) | [out](logs/e0_01_xyz_n_k8_uniform/4371.out) · [err](logs/e0_01_xyz_n_k8_uniform/4371.err) |
| 2026-11-23T16:04:46Z | E0-01 | 4372 | full | Queued | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372) | [out](logs/e0_01_xyz_n_k8_uniform/4372.out) · [err](logs/e0_01_xyz_n_k8_uniform/4372.err) |
| 2026-11-23T16:08:23Z | E0-01 | 4373 | smoke | Queued | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/smoke-4373) | [out](logs/e0_01_xyz_n_k8_uniform/4373.out) · [err](logs/e0_01_xyz_n_k8_uniform/4373.err) |
| 2026-11-23T16:08:24Z | E0-01 | 4373 | smoke | Running | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/smoke-4373) | [out](logs/e0_01_xyz_n_k8_uniform/4373.out) · [err](logs/e0_01_xyz_n_k8_uniform/4373.err) |
| 2026-11-23T16:08:38Z | E0-01 | 4373 | smoke | Completed | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/smoke-4373) | [out](logs/e0_01_xyz_n_k8_uniform/4373.out) · [err](logs/e0_01_xyz_n_k8_uniform/4373.err) |
| 2026-11-23T16:09:40Z | E0-01 | 4374 | test | Queued | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/test-4374) | [out](logs/e0_01_xyz_n_k8_uniform/4374.out) · [err](logs/e0_01_xyz_n_k8_uniform/4374.err) |
| 2026-11-23T16:09:40Z | E0-01 | 4375 | evaluate | Queued | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/evaluate-4375) | [out](logs/e0_01_xyz_n_k8_uniform/4375.out) · [err](logs/e0_01_xyz_n_k8_uniform/4375.err) |
| 2026-11-23T16:09:41Z | E0-01 | 4374 | test | Running | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/test-4374) | [out](logs/e0_01_xyz_n_k8_uniform/4374.out) · [err](logs/e0_01_xyz_n_k8_uniform/4374.err) |
| 2026-11-23T16:09:41Z | E0-01 | 4375 | evaluate | Running | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/evaluate-4375) | [out](logs/e0_01_xyz_n_k8_uniform/4375.out) · [err](logs/e0_01_xyz_n_k8_uniform/4375.err) |
| 2026-11-23T16:09:48Z | E0-01 | 4375 | evaluate | Completed | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/evaluate-4375) | [out](logs/e0_01_xyz_n_k8_uniform/4375.out) · [err](logs/e0_01_xyz_n_k8_uniform/4375.err) |
| 2026-11-23T16:09:50Z | E0-01 | 4374 | test | Completed | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/test-4374) | [out](logs/e0_01_xyz_n_k8_uniform/4374.out) · [err](logs/e0_01_xyz_n_k8_uniform/4374.err) |
| 2026-11-23T18:23:04Z | E0-01 | 4370 | pilot | Completed | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/pilot-4370) | [out](logs/e0_01_xyz_n_k8_uniform/4370.out) · [err](logs/e0_01_xyz_n_k8_uniform/4370.err) |
| 2026-11-23T18:23:05Z | E0-01 | 4372 | full | Running | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372) | [out](logs/e0_01_xyz_n_k8_uniform/4372.out) · [err](logs/e0_01_xyz_n_k8_uniform/4372.err) |
| 2026-11-24T01:02:01Z | E0-01 | 4372 | full | Completed | [run](results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372) | [out](logs/e0_01_xyz_n_k8_uniform/4372.out) · [err](logs/e0_01_xyz_n_k8_uniform/4372.err) |
| 2026-12-01T15:42:33Z | E0-02 | 4839 | test | Queued | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/test-4839) | [out](logs/e0_02_xyz_n_k8_countweighted/4839.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4839.err) |
| 2026-12-01T15:42:33Z | E0-02 | 4839 | test | Running | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/test-4839) | [out](logs/e0_02_xyz_n_k8_countweighted/4839.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4839.err) |
| 2026-12-01T15:42:45Z | E0-02 | 4839 | test | Completed | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/test-4839) | [out](logs/e0_02_xyz_n_k8_countweighted/4839.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4839.err) |
| 2026-12-01T15:42:59Z | E0-02 | 4840 | evaluate | Queued | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/evaluate-4840) | [out](logs/e0_02_xyz_n_k8_countweighted/4840.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4840.err) |
| 2026-12-01T15:43:00Z | E0-02 | 4840 | evaluate | Running | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/evaluate-4840) | [out](logs/e0_02_xyz_n_k8_countweighted/4840.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4840.err) |
| 2026-12-01T15:43:17Z | E0-02 | 4841 | overfit-one | Queued | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/overfit-one-4841) | [out](logs/e0_02_xyz_n_k8_countweighted/4841.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4841.err) |
| 2026-12-01T15:43:17Z | E0-02 | 4842 | overfit-ten | Queued | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/overfit-ten-4842) | [out](logs/e0_02_xyz_n_k8_countweighted/4842.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4842.err) |
| 2026-12-01T15:43:17Z | E0-02 | 4843 | smoke | Queued | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/smoke-4843) | [out](logs/e0_02_xyz_n_k8_countweighted/4843.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4843.err) |
| 2026-12-01T15:43:19Z | E0-02 | 4840 | evaluate | Completed | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/evaluate-4840) | [out](logs/e0_02_xyz_n_k8_countweighted/4840.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4840.err) |
| 2026-12-01T15:43:20Z | E0-02 | 4841 | overfit-one | Running | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/overfit-one-4841) | [out](logs/e0_02_xyz_n_k8_countweighted/4841.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4841.err) |
| 2026-12-01T15:43:31Z | E0-02 | 4841 | overfit-one | Completed | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/overfit-one-4841) | [out](logs/e0_02_xyz_n_k8_countweighted/4841.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4841.err) |
| 2026-12-01T15:43:32Z | E0-02 | 4842 | overfit-ten | Running | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/overfit-ten-4842) | [out](logs/e0_02_xyz_n_k8_countweighted/4842.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4842.err) |
| 2026-12-01T15:44:04Z | E0-02 | 4842 | overfit-ten | Completed | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/overfit-ten-4842) | [out](logs/e0_02_xyz_n_k8_countweighted/4842.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4842.err) |
| 2026-12-01T15:44:05Z | E0-02 | 4843 | smoke | Running | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/smoke-4843) | [out](logs/e0_02_xyz_n_k8_countweighted/4843.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4843.err) |
| 2026-12-01T15:44:17Z | E0-02 | 4843 | smoke | Completed | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/smoke-4843) | [out](logs/e0_02_xyz_n_k8_countweighted/4843.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4843.err) |
| 2026-12-01T15:50:52Z | E0-02 | 4844 | pilot | Queued | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/pilot-4844) | [out](logs/e0_02_xyz_n_k8_countweighted/4844.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4844.err) |
| 2026-12-01T15:50:53Z | E0-02 | 4844 | pilot | Running | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/pilot-4844) | [out](logs/e0_02_xyz_n_k8_countweighted/4844.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4844.err) |
| 2026-12-01T15:51:01Z | E0-02 | 4845 | full | Queued | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/full-4845) | [out](logs/e0_02_xyz_n_k8_countweighted/4845.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4845.err) |
| 2026-12-01T18:11:52Z | E0-02 | 4844 | pilot | Completed | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/pilot-4844) | [out](logs/e0_02_xyz_n_k8_countweighted/4844.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4844.err) |
| 2026-12-02T09:44:55Z | E0-02 | 4845 | full | Running | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/full-4845) | [out](logs/e0_02_xyz_n_k8_countweighted/4845.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4845.err) |
| 2026-12-02T16:25:48Z | E0-02 | 4845 | full | Completed | [run](results/e0/e0_02_xyz_n_k8_countweighted/seed_42/full-4845) | [out](logs/e0_02_xyz_n_k8_countweighted/4845.out) · [err](logs/e0_02_xyz_n_k8_countweighted/4845.err) |

## E1-00 · Geometry extraction and audit

Job 4924 reproduced all 100 saved E0-02 validation partitions. Job 4930 passed 30 CPU tests, job 4931 verified 2,773 finite geometry rows, and job 4932 verified recovery from a damaged cache. [Milestone report](docs/E1-00_Milestone_Report.md) · [Reference lock](results/e1/reference_lock.json) · [Smoke audit](results/e1/e1_00_geometry_audit/smoke-4931/AUDIT.md)

| UTC | Experiment | Job | Mode | Status | Logs |
|---|---|---|---|---|---|
| 2026-12-03T15:27:33Z | E1-00 | 4928 | test | Running | [stdout](logs/e1_00_geometry_audit/4928.out) · [stderr](logs/e1_00_geometry_audit/4928.err) |
| 2026-12-03T15:27:46Z | E1-00 | 4928 | test | Completed | [stdout](logs/e1_00_geometry_audit/4928.out) · [stderr](logs/e1_00_geometry_audit/4928.err) |
| 2026-12-03T15:28:00Z | E1-00 | 4929 | smoke | Running | [stdout](logs/e1_00_geometry_audit/4929.out) · [stderr](logs/e1_00_geometry_audit/4929.err) |
| 2026-12-03T15:28:08Z | E1-00 | 4929 | smoke | Completed | [stdout](logs/e1_00_geometry_audit/4929.out) · [stderr](logs/e1_00_geometry_audit/4929.err) |
| 2026-12-03T15:30:55Z | E1-00 | 4931 | smoke | Running | [stdout](logs/e1_00_geometry_audit/4931.out) · [stderr](logs/e1_00_geometry_audit/4931.err) |
| 2026-12-03T15:30:55Z | E1-00 | 4930 | test | Running | [stdout](logs/e1_00_geometry_audit/4930.out) · [stderr](logs/e1_00_geometry_audit/4930.err) |
| 2026-12-03T15:31:06Z | E1-00 | 4931 | smoke | Completed | [stdout](logs/e1_00_geometry_audit/4931.out) · [stderr](logs/e1_00_geometry_audit/4931.err) |
| 2026-12-03T15:31:09Z | E1-00 | 4930 | test | Completed | [stdout](logs/e1_00_geometry_audit/4930.out) · [stderr](logs/e1_00_geometry_audit/4930.err) |
| 2026-12-03T15:37:49Z | E1-00 | 4935 | smoke | Running | [stdout](logs/e1_00_geometry_audit/4935.out) · [stderr](logs/e1_00_geometry_audit/4935.err) |
| 2026-12-03T15:37:49Z | E1-00 | 4934 | test | Running | [stdout](logs/e1_00_geometry_audit/4934.out) · [stderr](logs/e1_00_geometry_audit/4934.err) |
| 2026-12-03T15:37:59Z | E1-00 | 4935 | smoke | Completed | [stdout](logs/e1_00_geometry_audit/4935.out) · [stderr](logs/e1_00_geometry_audit/4935.err) |
| 2026-12-03T15:38:02Z | E1-00 | 4934 | test | Completed | [stdout](logs/e1_00_geometry_audit/4934.out) · [stderr](logs/e1_00_geometry_audit/4934.err) |
| 2026-12-03T15:41:59Z | E1-00 | 4938 | full | Running | [stdout](logs/e1_00_geometry_audit/4938.out) · [stderr](logs/e1_00_geometry_audit/4938.err) |
| 2026-12-03T16:00:35Z | E1-00 | 4938 | full | Completed | [stdout](logs/e1_00_geometry_audit/4938.out) · [stderr](logs/e1_00_geometry_audit/4938.err) |

## E1-01 · PCA late fusion

The CPU regressions and five small-run checkpoint replays passed. The one-object and ten-object PCA fits reached 100.00% and 56.63% diagnostic mIoU respectively. GPU jobs 4952–4956 are queued for the pre-pilot gates. The approved E1-05/E1-04 pilot jobs 4959 and 4960 depend on successful GPU smoke replays and CPU regression checks. [Milestone and commands](docs/E1-01_Milestone_Report.md) · [CPU test log](logs/e1_01_pca_late/4958.err) · [CPU integration log](logs/e1_cpu_integration/4957.out)

## E1-04 · All geometry, late fusion

The resolved seed-42 full protocol and every ordered manifest matched pilot 4960 and full references 4972 and 4973, allowing the declared experiment, group and mask differences. All nine channels matched recomputation from the 101 superpoints of validation object 43033. Changing the normal-variation and count channels individually changed the embedding while preserving all three encoder graphs and shared features. The model has 1,460,992 trainable parameters, including 141,152 in fusion. E1-04 smoke 4955 and pilot 4960 completed with finite training diagnostics and matching checkpoint replays. [Implementation plan](docs/E1-04_Implementation_Plan.md)

| Job | Stage and command | Status | Evidence |
|---|---|---|---|
| 6631 | E1-01 baseline checkpoint replay of 4972 | Completed, exit 0. Epoch 70, bandwidth 0.5, mIoU 0.6637313123280599, all 100 partition hashes matched. | [Replay](results/e1/e1_01_pca_late/seed_42/evaluate-6631/evaluation.json) |
| 6632 | `bash run_e1.sh E1-04 test` | Completed, exit 0. All 36 tests passed, including three E1-04 fixture comparisons and both archived E1-01 report comparisons. | [Regression log](logs/e1_04_allgeom_late/6632.err) |
| 6633 | E1-01 post-edit selection replay of 4972 and both paired full-validation reports | Completed, exit 0. All 100 IDs and partition hashes matched, mIoU 0.6637313123280599. Both paired CSVs for each reference matched the archived files byte for byte. | [Replay](results/e1/e1_01_pca_late/seed_42/evaluate-6633/evaluation.json) · [stdout](logs/e1_01_pca_late/6633.out) · [stderr](logs/e1_01_pca_late/6633.err) |
| 6634 | `bash run_e1.sh E1-04 full --seed 42` | Submitted 2026-12-07 02:57 CET after 6633 passed. Awaiting one GPU for training, selection replay and both full-validation evaluations. | [stdout](logs/e1_04_allgeom_late/6634.out) · [stderr](logs/e1_04_allgeom_late/6634.err) |
| 6635 | Verify validation coverage and run `python -m experiments.e1.compare` against E0-02, E1-05 and E1-01 on validation | Submitted with `afterok:6634`. | [stdout](logs/e1_04_allgeom_late/6635.out) · [stderr](logs/e1_04_allgeom_late/6635.err) |
| 6943 | Score the frozen E1-04 checkpoint at epoch 80 and bandwidth 0.5 on the 4,111 held-out objects, then pair against E0-02, E1-05 and E1-01 | Approved and submitted. Pending at submission. | [stdout](logs/e1_04_allgeom_late/6943.out) · [stderr](logs/e1_04_allgeom_late/6943.err) |

## E1-06 · All geometry, early fusion

The pilot passed checkpoint replay and reached 63.66% full-validation mIoU on 3,999 objects. Full job `6944` was approved and submitted with `bash run_e1_06.sh full --seed 42`. It includes validation replay and the E1-04 paired validation report. [Milestone report](docs/E1-06_Milestone_Report.md) · [stdout](logs/e1_06_allgeom_early/6944.out) · [stderr](logs/e1_06_allgeom_early/6944.err)

## E1-07 · Multiscale late fusion and localoff

The 55-test regression suite, four historical selection replays, one- and ten-object overfit diagnostics, and both diagnostic-scaler L40S smoke replays passed. The approved production feature extraction (6970) and independent verification (6971) covered 32,106 objects. Each new channel used 2,630,206 training nodes. Both variants have 1,461,120 parameters. Production training and held-out scoring await separate approval. E1-02 and E1-03 remain pending, and E1-06 full-6944 continues under its existing study. [Milestone and commands](docs/E1-07_Milestone_Report.md) · [Production verification](results/e1/e1_07_feature_audit/full-6970/verification/verification.json)

E1-07 full training was requested at 2026-12-08T16:43:47.090508+00:00. Production-scaler smoke jobs 6991 and 6992 gate full jobs 6994 (active) and 6995 (localoff). Paired validation report job 6996 depends on both full jobs. All were pending at submission. The full launchers include independent replay and full-validation scoring. Held-out scoring awaits separate authorization. [Full-training submission](docs/E1-07_Milestone_Report.md)

## Authorized held-out evaluation

The user authorized the remaining held-out evaluations on 2026-12-09T09:09:51.908935+00:00. Jobs 7030 (E1-06 full-6944), 7031 (E1-07 full-6994) and 7032 (localoff full-6995) score their frozen selections on all 4,111 test objects. Job 7033 depends on all three succeeding, verifies ordered test coverage and checkpoint checksums, and generates E1-06 versus E1-04, active versus E1-04, localoff versus E1-04 and active versus localoff reports. Fresh scores live under `evaluate-7030`, `evaluate-7031` and `evaluate-7032` in the respective seed-42 prefixes. At submission 7030 was running and the remaining jobs were pending.

### Held-out execution progress

Jobs 7030 and 7031 completed with exit 0. Ordered coverage and checkpoint checksums were independently verified for all 4,111 objects in each evaluation. E1-06 achieved 63.6099% test mIoU and E1-07 active achieved 63.9531%. Localoff job 7032 remains queued for an L40S, and report job 7033 awaits its successful completion. The scheduler estimated 14:22 CET on 9 December for localoff at this check. The estimate can change. The final job verifies all three outputs, adds held_out_test links in the full-run directories, then generates all four paired reports.

## E2-00 · Frozen predictions and geometry audit

The CPU smoke verified all 1,133 nodes and 120,000 original points on 12 fixed validation objects. Four E2 test groups and 55 existing regressions passed. Training target measurements support plane, sphere and cylinder decoding and identify a cone axis/apex discrepancy. Jobs 7040–7043 were submitted in sequence for fresh L40S reference replay, smoke and calibration, full validation caching, and cached parity. The final audit publishes the checksummed handoff on success. [Milestone report and commands](docs/E2-00_Milestone_Report.md)

Jobs 7040 and 7041 passed the L40S replay and calibration with all 100 archived selection partitions reproduced and a reference scale of 0.0834045175 ABC units. Job 7042 failed before caching because the launcher entered the Slurm spool directory. Slurm canceled dependent job 7043. The corrected launcher pins the repository working directory. [Failure and recovery details](docs/E2-00_Milestone_Report.md#execution-and-handoff)

**E2-00 passed on 9 December 2026.** Cache retry 7045 and audit 7046 exited successfully. The cached replay matched all 3,999 validation partitions and 67,738 instance records at 64.418139% mIoU and 82.225001% known-type point accuracy. Valid analytic predictions represented 57.41% of nodes and 68.28% of original points. [Verified handoff](results/e2/E2_00_HANDOFF-audit-7046-20604b6a.json)

## E2-01 · Centroid consistency

The additive implementation passed the 16-object CPU smoke, including all archived semantic partition hashes, raw type scores and matched instance rows. Seven E2-01 tests and the prior regression suites passed. The approved CPU validation sweep was submitted as job 7055, with independent replay job 7056 dependent on its success. [Milestone report](docs/E2-01_Milestone_Report.md)

**E2-01 validation and replay passed.** Jobs 7055 and 7056 exited 0. The centroid variant scored 64.0224% mIoU, 0.3958 percentage points below the locked and retuned semantic parent, and reproduced all 3,999 validation partitions on replay. The shared-settings comparison awaits E2-02 selection. [Verified handoff](results/e2/e2_01_centroid_consistency/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7056-30e457c9/E2_01_HANDOFF.json)

## E2-02 · Mean member affinity

The additive implementation passed six E2-02 tests and 66 earlier regression tests. On the 16 frozen E2-01 smoke objects, the semantic control reproduced all archived partitions and instance records. At the fixed smoke settings, member mean affinity scored 48.4737% instance mIoU and centroid affinity scored 49.4901%, with 80.9644% point-type accuracy for both. The full validation sweep, independent replay and shared-settings comparison await Slurm approval. [Milestone report](docs/E2-02_Milestone_Report.md)

E2-02 full validation sweep submitted as Slurm job **7433** after approval. Slurm reported RUNNING with eight CPUs, 12 GiB RAM and a one-hour time limit. [Sweep log](logs/e2/e2_02_member_mean_affinity/7433.out)

Slurm job **7433** completed E2-02 validation in 7 minutes 55 seconds with exit code 0. The selected configuration scored **64.0538% mIoU** on all 3,999 validation objects, 0.3643 percentage points below the semantic parent. Independent replay and the paired centroid comparison remain pending. [Sweep selection](results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/sweep-7433-fe682350/selection.json)

E2-02 independent full-validation replay submitted as Slurm job **7434** using the selection from job 7433. Slurm reported RUNNING with eight CPUs, 12 GiB RAM and a one-hour time limit. [Replay log](logs/e2/e2_02_member_mean_affinity/7434.out)

Slurm job **7434** completed the E2-02 replay in 1 minute 38 seconds with exit code 0. The replay matched the sweep's **64.0538% mIoU**, all 3,999 ordered partitions and active-node masks, and all 67,738 instance records. The paired centroid comparison remains pending. [Replay receipt](results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7434-e736e687/replay.json)

E2-02 paired centroid comparison submitted as Slurm job **7435** using the sweep selection and the verified replay receipt. Both experiments selected the same settings. [Comparison log](logs/e2/e2_02_member_mean_affinity/7435.out)

Slurm job **7435** completed the E2-02 paired comparison in 2 minutes 26 seconds with exit code 0. At their identical selected settings, E2-02 scored **64.0538% mIoU** and E2-01 scored **64.0224%**, a difference of **+0.0315 percentage points**. E2-02 improved 221 objects, tied on 3,628 and declined on 150. The active-node masks matched on all 3,999 objects. **E2-02 validation and handoff are complete.** [Verified handoff](results/e2/e2_02_member_mean_affinity/e1_07_allgeom_multiscale_late_localoff/seed_42/compare-7435-47a98e4a/E2_02_HANDOFF.json)

## E2-03 · Member RMS residual

The additive E2-03 implementation passed seven new tests and 72 earlier regressions. The 16-object smoke matched the frozen semantic parent and archived E2-02 mean-affinity predictions and scores. At fixed smoke settings, RMS scored 49.6000% instance mIoU and mean affinity scored 48.4737%. The approved full validation sweep was submitted as Slurm job **7436**. [Milestone report](docs/E2-03_Milestone_Report.md) · [Sweep log](logs/e2/e2_03_member_rms_residual/7436.out)

**E2-03 validation and handoff passed.** The sweep (7436), replay (7437) and comparison (7438) exited 0. RMS scored **64.0487% instance mIoU** on 3,999 validation objects at the same selected settings as E2-01 and E2-02. It was 0.0051 percentage points below E2-02 and 0.3694 points below the semantic parent. The replay matched all 3,999 partitions and active masks and all 67,738 instance records. Shared comparisons matched both earlier experiments' active masks on every object. [Verified handoff](results/e2/e2_03_member_rms_residual/e1_07_allgeom_multiscale_late_localoff/seed_42/compare-7438-8671158f/E2_03_HANDOFF.json)

## E2-04 · Geometry-only clustering

The additive E2-04 implementation passed the 16-object smoke, reproducing the semantic and E2-02 hybrid partitions at their saved settings. E2-04 clusters unmodified G on informative objects and uses parent semantic clustering at bandwidth 0.5 on whole-object fallback. The approved bandwidth selection and full validation run was submitted as Slurm job **7439**. [Milestone report](docs/E2-04_Milestone_Report.md) · [Sweep log](logs/e2/e2_04_consistency_only/7439.out)

**E2-04 validation and replay passed.** Sweep job **7439** and independent replay job **7440** exited 0. The selected bandwidth 0.3 scored **35.6731% instance mIoU** on all 3,999 validation objects, 28.3807 percentage points below E2-02 and 28.7450 below the semantic parent. Geometry was used on 3,706 objects. All 293 fallback objects reproduced the parent's partitions at bandwidth 0.5. The independent replay matched all ordered partitions, active masks, fallback decisions and 67,738 instance records. [Verified handoff](results/e2/e2_04_consistency_only/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7440-9048f8b7/E2_04_HANDOFF.json)

## E2-05 · Oracle analytic primitive diagnostic

The additive E2-05 implementation passed four new tests and 84 earlier regressions. Its 16-object CPU smoke reproduced the E2-02 predicted and parent semantic partitions and instance records. At the frozen settings, oracle mIoU was 68.1968% versus predicted 68.2381% on full availability, and matched-candidate oracle mIoU was 68.4006% versus predicted 68.1848%. Full validation and independent replay await Slurm approval. [Milestone report](docs/E2-05_Milestone_Report.md)

E2-05 full validation submitted as Slurm job **7487** after approval. Slurm confirmed RUNNING with eight CPUs, 12 GiB RAM and a 30-minute time limit. [Evaluation log](logs/e2/e2_05_oracle_analytic/7487.out)

**E2-05 validation and replay passed.** Jobs **7487** and **7488** completed with exit 0. Full-availability oracle geometry scored **64.6205% mIoU** versus E2-02's 64.0538%, a gain of 0.5667 percentage points. Matched-candidate oracle geometry scored 64.3898% versus predicted 63.7440% (+0.6458 pp). The matched active sets differed on one object, and the common-active-set diagnostic reproduced the matched aggregate scores. The oracle remains a validation-only diagnostic. [Verified handoff](results/e2/e2_05_oracle_analytic/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7488-439652ce/E2_05_HANDOFF.json)

## E2-06 · Deterministic member sampling

The additive E2-06 implementation passed five targeted tests and 88 earlier regressions. On the fixed 16-object smoke, S8 and S16 matched the exact E2-02 partitions and mIoU of 68.2381%; S32 scored 68.6288%. The three caps processed 439,048, 863,354 and 1,623,679 residual pairs respectively, compared with 6,037,007 for exact E2-02. Standalone timing includes the sampling overhead. Full validation and independent replay await Slurm approval. [Milestone report](docs/E2-06_Milestone_Report.md)

E2-06 full validation submitted as Slurm job **7489** after approval. Slurm confirmed RUNNING with eight CPUs, 12 GiB RAM and a 45-minute time limit. [Evaluation log](logs/e2/e2_06_member_sampled/7489.out)

**E2-06 validation and replay passed.** Jobs **7489** and **7490** exited 0. Exact E2-02, S8, S16 and S32 scored 64.053829%, 64.036997%, 64.054738% and 64.049256% mIoU respectively on all 3,999 validation objects. The replay reproduced the sampling, masks, partitions, instance rows and approximation summaries. [Verified handoff](results/e2/e2_06_member_sampled/e1_07_allgeom_multiscale_late_localoff/seed_42/replay-7490-4206f8e3/E2_06_HANDOFF.json)

## E2 · Authorized held-out evaluation of completed experiments

The user authorized held-out scoring of E2-00 through E2-06 before the remaining studies. The frozen roster covers the semantic parent, E2-01, E2-02, E2-03, E2-04 and E2-06-S8/S16/S32 on all 4,111 test objects. E2-05 remains validation-only. Cache job **7491** and dependent scoring job **7492** were submitted using the pre-test settings lock. [Held-out phase-one protocol](docs/E2_Held_Out_Phase1.md)

**E2 held-out phase one passed.** Jobs 7491 and 7492 exited 0 in 3m 34s and 7m 29s. All eight paths scored 4,111 test objects and 67,394 instance records, with exact archived parent parity and 82.355879% known-type point accuracy. Held-out mIoU was 63.679013% for the parent, 63.380011% for E2-01, 63.426682% for E2-02, 63.409675% for E2-03, 36.557218% for E2-04 and 63.414857%/63.416391%/63.420276% for E2-06-S8/S16/S32. [Report](docs/E2_Held_Out_Phase1.md) · [Verified handoff](results/e2/held_out/phase1-20261218/E2_HELDOUT_HANDOFF.json)

## E2-07 · Plane-moment RMS optimization

The additive E2-07 implementation passed four targeted tests and 93 earlier regressions. On the fixed 16-object smoke, the exact E2-03 and plane-moment paths both scored 68.6103% instance mIoU with identical partitions and active masks. Maximum absolute mean squared residual and affinity errors were both 3.33e-16. Non-plane residuals matched exactly. Plane moments avoided 1,960,004 of 6,037,007 explicit point–candidate evaluations. Full validation and independent replay await Slurm approval. [Milestone report](docs/E2-07_Milestone_Report.md)

E2-07 full validation submitted as Slurm job **7496** after approval. Slurm confirmed RUNNING with eight CPUs, 12 GiB RAM and a 30-minute time limit. [Evaluation log](logs/e2/e2_07_plane_moment_rms/7496.out)

## E2-08 · Legacy fourth-power kernel sensitivity

The additive E2-08 implementation and 16-object smoke passed, together with all six new and 97 earlier regression tests. E2-08 uses E2-02's original members and frozen predictions with tau = sigma² and the fourth-power residual affinity. The full validation budget is inherited from E2-02 (5 scale screens, 144 grid trials and 3 full-validation finalists). At E2-02's selected settings the smoke mIoU was 68.8532% versus 68.2381% for E2-02, with identical active masks and a mean partition ARI of 0.998731. At the smaller original smoke scale, exact-zero saturation was 2.203% versus 0% for E2-02. Full validation sweep, replay and paired comparison await approval. [Plan](docs/E2-08_Implementation_Plan.md) · [Milestone report](docs/E2-08_Milestone_Report.md)

E2-08 full validation, replay, paired comparison and held-out test completed successfully (jobs 7749–7752). Selected physical sigma 0.1668090349285784, tau 0.02782525413380369, K8, beta0.25, BW0.7. Full validation mIoU 63.628463%, held-out mIoU 62.810126% on 4,111 objects. Relative to E2-02, the respective independent deltas were -0.425366 and -0.616556 pp. All receipts and artifact digests verified. [Milestone report](docs/E2-08_Milestone_Report.md)

E2-07 completed full validation and independent replay (7496, 7497) and held-out evaluation (7753). E2-07 reproduced E2-03's partitions, instance scores and active masks on all 3,999 validation and 4,111 test objects. Validation mIoU 64.048721%; held-out mIoU 63.409675%. All required and recommended E2 validation and held-out experiments are complete; E2-05 is validation-only by design. [E2-07 milestone report](docs/E2-07_Milestone_Report.md)

## E3-00 · Frozen reference replay and boundary graph audit

**E3-00 passed.** The additive CPU implementation locks the E2-00 E1-07-localoff semantic reference at bandwidth 0.5 (64.418139% full-validation mIoU), selected solely from completed E2 validation evidence. All 18 new tests and 103 inherited regressions passed. The fixed 17-object smoke and independent replay matched all ordered reference partitions, 188 instance records and raw type counts across 1,872 nodes and 170,000 points. Smoke reference mIoU 67.425908%, raw type accuracy 82.084118%. Both E3 modes used the same 5,979 graph edges from 117,217 distinct contacts, with all nodes active, zero descriptor fallbacks and exact cold/warm Gram and distance parity. All 17 graph sidecars and handoff digests verified; zero network inference calls. The subsequent paired E3-01/02 selection, full-validation and held-out runs remain NOT RUN. [Plan](docs/E3-00_Implementation_Plan.md) · [Milestone report](docs/E3-00_Milestone_Report.md) · [PASS handoff](results/e3/e3_00_boundary_graph_audit/e2_00_semantic_e1_07_localoff_seed42/replay-local-c95097cb/E3_00_HANDOFF.json)

## E3-01 · Topology-only smoothness

**E3-01 passed on 22 December 2026.** Seven new runner tests and all 121 inherited regressions passed; the fixed 17-object smoke reproduced E3-00 reference and positive-gamma integration labels with exact one/two-worker parity. After approval, shared CPU sweep job **7756** scored all 15 settings on 100 validation selection objects. Both E3 methods selected gamma 0.5/BW 0.65 (topology 50.002325%, boundary normal 42.285928% mIoU); the semantic bandwidth control selected the original 0.5 (67.544497%). E3-01 full validation and independent replay (**7757**, **7758**) passed on all 3,999 objects, 39,990,000 points and 67,738 instance rows. E3-01 scored **50.036260% mIoU**, -14.381879 pp relative to the locked/retuned reference (64.418139%), with 486 wins, 489 ties and 3,024 losses, unchanged 82.225001% type accuracy and increased cluster counts. All 424,476 nodes were active, all 3,999 cached graph digests and receipts verified, zero network inference calls. E3-02 full validation and held-out are NOT RUN; its shared selection and full graph inventory are available for the next milestone. [Plan](docs/E3-01_Implementation_Plan.md) · [Milestone report](docs/E3-01_Milestone_Report.md) · [Shared selection handoff](results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/shared-sweep-7756-5b2511b3/E3_SELECTION_HANDOFF.json) · [E3-01 PASS handoff](results/e3/e3_01_topology_smoothness/e2_00_semantic_e1_07_localoff_seed42/compare-local-b057a1b3/E3_01_HANDOFF.json)

## E3-02 · Boundary-normal smoothness

**E3-02 passed.** CPU jobs **7762–7763** completed full validation and independent replay on all 3,999 objects with the shared selected gamma 0.5/BW 0.65. E3-02 scored **42.257767% mIoU**, -22.160372 pp against the semantic reference and -7.778493 pp against the matched E3-01 topology method. All graph identities, active masks and spectral contexts matched. The frozen validation decision retains the semantic reference. [Milestone report](docs/E3-02_Milestone_Report.md) · [E3-02 handoff](results/e3/e3_02_boundary_normal_smoothness/e2_00_semantic_e1_07_localoff_seed42/compare-local-5ebe45eb/E3_02_HANDOFF.json)

## E3 · Held-out evaluation and completion

**All E3 experiments completed.** The approved CPU held-out job **7764** completed in 3m55s with exit 0. All three frozen methods scored 4,111 objects, 41,110,000 points and 67,394 GT instance records with identical 82.355879% raw type accuracy. Held-out mIoU was **63.679013%** for the locked semantic reference, **49.634173%** for E3-01, and **42.591193%** for E3-02. Finalization verified all receipts, graph sidecars and common active masks; the validation decision remains unchanged. No pending E3 stages. [Final report](docs/E3_Implementation_Report.md) · [E3 PASS handoff](results/e3/E3_HANDOFF.json)
