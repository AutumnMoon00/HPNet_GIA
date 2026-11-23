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
