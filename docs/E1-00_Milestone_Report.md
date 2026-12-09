# E1-00 · Geometry extraction and audit

**Milestones A and B passed, including full coverage and independent artifact verification.** The checkout was `exp-01` at `8023c39` with the E1-00 implementation plan present as an untracked file before implementation.

## Reference

The two completed compatible seed-42 parents used the same six archived manifests. E0-02 full-4845 scored 62.07456% on all 3,999 validation objects, compared with 61.97295% for E0-01 full-4372. Job 4924 replayed the E0-02 checkpoint at epoch 100 and bandwidth 0.5 on an NVIDIA L40S. It reproduced 64.82048% selection mIoU and all 100 saved partition hashes. The lock SHA256 is `0aa2bb3885ce2dcd48aaf499fa67143972c87a4cde44ab11d1ecb3e13108a723`. [Reference decision](../results/e1/REFERENCE_DECISION.md) · [Lock and protocol](../results/e1/reference_lock.json) · [Replay](../results/e1/reference-replay-4924/evaluation.json)

## Implementation and checks

The validated E0 reader now exposes source identity and shares its path resolution and representative-normal fallback with E1. The NumPy extractor computes all nine channels by node. Each HDF5 sidecar carries source, mapping, schema and payload digests. The driver fits and replays a node-weighted population scaler in frozen training order, then joins supervision for descriptive plots. Optional covariance storage is deferred. [Extraction](../utils/sp_geometric_features.py) · [Cache and scaler](../utils/sp_feature_cache.py) · [Audit driver](../scripts/prepare_sp_e1_features.py) · [Report generation](../scripts/sp_e1_audit_report.py)

| Job | Check | Result |
|---|---|---|
| 4928, 4929 | Initial CPU regression suite and sizing smoke | Passed. |
| 4930 | Final CPU tests | 30 passed, comprising 17 superpoint, seven E0 audit and six E0-02 tests. [Test log](../logs/e1_00_geometry_audit/4930.err) |
| 4931 | Final one-worker smoke | 15 training and six validation objects, 210,000 points and 2,773 finite rows. No failed objects. Three training and one validation fallback matched E0. [Audit](../results/e1/e1_00_geometry_audit/smoke-4931/AUDIT.md) |
| 4932 | Isolated recovery from a deliberately damaged sidecar | First attempt recorded one failure. After moving the damaged fixture aside, resume reused 20 verified objects and rebuilt one. All 21 input and payload digests and the scaler digest matched job 4931. |
| 4934, 4935 | CPU regressions and repeat smoke | All 30 tests passed. The smoke scaler, ordered IDs, schema and source hashes matched job 4931 byte for byte. [Repeat smoke audit](../results/e1/e1_00_geometry_audit/smoke-4935/AUDIT.md) |

An independent numerical replay used the squared singular values of the centered member coordinates divided by the node's point count. Across 210,000 points and 2,773 nodes, the maximum absolute eigenvalue error was 5.90e-9, covariance trace error was 5.54e-9, and the maximum deviation of linearity + planarity + scattering from one was 4.48e-8. Signed angles computed with the cross product and dot product agreed within 5.96e-8 radians, including all four fallback nodes. All sidecars had finite float32 geometry of shape `(M, 9)` and one diagnostic value per node. A joint rotation and translation, point shuffle, node reversal and 2.5× coordinate scale preserved the expected quantities after accounting for the 6.25× eigenvalue scale. This rotation check carried the E0 representative direction with its members. Direct training-node means and population standard deviations agreed with the scaler, and histogram totals, correlations, examples and PNG integrity passed. [Verification results](../results/e1/smoke-check-4935/verification.json) · [Reproduction script](../results/e1/smoke-check-4935/verify.py)

Job 4931 fitted 2,008 training nodes. The smoke-only scaler SHA256 is `15b7cb4c4ac7c58f7e9ca6130b08120fd76a94ffec29926b5094db08772c1927`. Independent extraction reproduced the cached payloads. Original ABC, source GEON and prepared file hashes on the smoke objects matched before and after the audit. The original partitions and labels were read in place. The archived E0 runs were opened for reading and fresh replay outputs were written under E1. [Fit artifact](../results/e1/e1_00_geometry_audit/smoke-4931/train_scaler.json) · [Verified inventory](../results/e1/e1_00_geometry_audit/smoke-4931/cache_manifest.csv) · [Input hashes](../results/e1/e1_00_geometry_audit/smoke-4931/checked_source_hashes.json)

All nine channels varied on smoke training nodes. The strongest correlations were linearity with planarity (−0.999) and scattering with surface variation (0.972). Example exports include plane, cylinder, cone, spline, small, impure and large regions. The smoke sample contained no eligible sphere example. Full-run distributions and example coverage require the full manifests. [Correlations](../results/e1/e1_00_geometry_audit/smoke-4931/figures/train_correlations.csv) · [Distributions with denominators](../results/e1/e1_00_geometry_audit/smoke-4931/figures/distributions.csv)

## Runtime and full-run allocation

The final smoke took 7.9 seconds inside the audit driver. The 21 sidecars occupied 321,776 logical bytes. Peak driver RSS was 640 MiB and peak worker RSS was 355 MiB. On the same objects the mean first validated E0 read took 46.3 ms, and adding the checked sidecar and scaler transform brought it to 47.0 ms. Warm in-process lookup means were 0.88 and 1.67 µs respectively. OS cache state was uncontrolled. [Timings](../results/e1/e1_00_geometry_audit/smoke-4931/timings.csv) · [Summary](../results/e1/e1_00_geometry_audit/smoke-4931/summary.json)

For 32,106 objects, smoke extrapolation gives about 492 MB of logical sidecars and 32,106 files. Allow several GB of free space for filesystem blocks, manifests, figures and staging. Mean extraction time of 54.5 ms per object projects to about 29 worker-minutes. Reporting also rereads the 27,995 train and validation objects serially. A planning range of 30–90 minutes assumes similar storage throughput. Request four CPU workers, 12 GiB and a four-hour limit.

```bash
bash run_e1_geometry_audit.sh test
bash run_e1_geometry_audit.sh smoke --workers 1
E1_MEM=12G E1_TIME=04:00:00 bash run_e1_geometry_audit.sh full --workers 4
```

## Full audit

Slurm job `4938` completed in 18 minutes 36 seconds with exit code 0 and empty stderr. The audit verified all 32,106 objects with zero missing or failed records and cached 3,479,288 superpoints in 448,827,983 bytes. The four normal fallbacks matched E0. [Full audit](../results/e1/e1_00_geometry_audit/full-4938/AUDIT.md) · [Coverage](../results/e1/e1_00_geometry_audit/full-4938/coverage.csv)

Independent job `4939` passed. It checked the frozen split manifests, all sidecar shapes and numerical bounds, histogram totals, all eight example categories and 11 PNGs. All 21 smoke payloads matched the full cache. The production scaler fitted 2,630,206 training nodes, and recomputed means and standard deviations agreed within 1.83e-14. Its SHA256 is `6824834c28bba359f7a75c03583a34dad0fb51da19e1c3fc5f59dad2fb52ff30`. [Verification](../results/e1/full-check-4938/verification.json) · [Production scaler](../results/e1/e1_00_geometry_audit/full-4938/train_scaler.json)
