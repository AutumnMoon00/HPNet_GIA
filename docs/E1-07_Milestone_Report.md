# E1-07 · Multiscale late fusion

The active and localoff implementations passed model, cache, checkpoint and paired-report regression tests. Both variants replayed their smoke selections on an L40S. The diagnostic replays used a smoke-fit scaler. Production extraction and independent verification have since passed for all 32,106 objects. Seed-42 pilot, full-validation and held-out comparisons await the corresponding runs and approvals.

## Frozen inputs and implementation

The checkout started on `exp-01` at `8023c39a578a180dffcc5ff831ea67b1728bce98`. The pre-edit archive contains 150 checksummed files, including untracked work, the binary working-tree diff, Git status, 36 checkpoint identities and the starting Slurm queue. The tar contents matched the manifest. After implementation all 150 original file contents still matched, including the original prefix of the append-only tracker. [Post-implementation checksum check](../results/e1/source_snapshots/pre-e1-07-v1/post_implementation_check.json) E0-02 full-4845, its six manifests, the E1-00 full-4938 inventory and scaler, and E1-04 full-6634 were verified before editing. E1-04 selected epoch 80, bandwidth 0.5, 67.5856% selection mIoU and 64.0826% validation mIoU on 3,999 objects. [Snapshot](../results/e1/source_snapshots/pre-e1-07-v1/) · [Frozen E1-04 validation](../results/e1/e1_04_allgeom_late/seed_42/full-6634/full_validation/evaluation.json)

The extractor computes local surface variation within each node at 8 and 24 neighbors in float64. The sidecar stores four float32 population summaries and query validity, totals, fractions and missingness by scale. The reader joins those sidecars to the verified all-active E1-04 adapter. The four new inputs enter a residual MLP after the encoder. Both masks use 1,461,120 parameters, including 141,280 in fusion. Tests check identical seed-42 initialization, all three graph indices, channel sensitivity, localoff invariance, and bitwise parity of the first nine standardized channels. The E1-04 weight-copy test uses a real 562-node object, compares outputs and supervised losses at `atol=2e-5, rtol=3e-4`, and requires an identical partition. [Extractor](../utils/sp_local_surface_variation.py) · [Cache and scaler](../utils/sp_local_feature_cache.py) · [Model](../models/sp_geom_multiscale_fusion.py) · [Runtime](../experiments/e1_07/)

Each checkpoint binds the two inventories, both scalers, schema, mask, architecture, reference lock, resolved protocol and ordered manifests. The full and pilot entry points require production coverage. The paired reporter checks each run’s selection, training order, evaluated split, GT support and checksum-verified example predictions. It supports active versus localoff, active versus E1-04 and localoff versus E1-04. [Experiment launcher](../run_e1_07.sh) · [CPU launcher](../run_e1_07_features.sh) · [Paired reporting](../experiments/e1_07/compare.py)

## Execution evidence

All completed jobs in the following table exited 0. Each Slurm ID names its stdout and stderr logs under the corresponding experiment prefix in `logs/`.

| Slurm jobs | Command | Result |
|---|---|---|
| 6945, 6946 | `bash run_e1.sh E1-04 test` and `bash run_e1_06.sh test` | Both original launchers passed their suites. |
| 6954, 6962 | `bash run_e1_07_features.sh test` | Initially five, then six feature tests passed, including brute-force neighbors, cutoff ties, partial validity, fit isolation and cache integrity. |
| 6955, 6964, 6968 | `bash run_e1_07_features.sh smoke` | 17-object sizing run, expanded 19-object audit, and restart in a fresh directory. All 19 identities and payload digests matched on restart. The scaler was byte-identical. |
| 6957, 6963, 6967 | `bash run_e1_07.sh E1-07 test` | Final suite passed all 55 tests, including the three allowed comparison pairs, real model parity and checkpoint mismatch rejection. |
| 6956 | `bash run_e1_07.sh E1-07 compatibility` | Four original-evaluator L40S selection replays. All 100 IDs and partition hashes matched in each replay, with absolute mIoU error within 1e-8. |
| 6958, 6959 | `bash run_e1_07.sh E1-07 overfit-one --seed 42 --local-audit results/e1/e1_07_feature_audit/smoke-6955` and the same command with `overfit-ten` | Training loss and embedding separation improved in both runs. Both selected checkpoints replayed successfully. |
| 6960, 6961 | `bash run_e1_07.sh E1-07 smoke --seed 42 --local-audit results/e1/e1_07_feature_audit/smoke-6955` and the same command with `E1-07-localoff` | Both variants completed two epochs, bandwidth selection and independent checkpoint replay on L40S. |

[Final test log](../logs/e1_07_allgeom_multiscale_late/6967.err) · [Historical replays](../results/e1/e1_07_allgeom_multiscale_late/seed_42/compatibility-6956/) · [Expanded audit](../results/e1/e1_07_feature_audit/smoke-6964/summary.json) · [Restart](../results/e1/e1_07_feature_audit/smoke-6968/summary.json)

| Historical replay | Selection mIoU |
|---|---:|
| E1-01 full-4972 | 66.3731% |
| E1-04 full-6634 | 67.5856% |
| E1-05 full-4973 | 64.6264% |
| E1-06 pilot-6729 | 66.5559% |

E1-06 full job 6944 was training during compatibility testing. The pilot was its available completed selection. E1-02 and E1-03 remain separate, with no completed selections identified in this checkout.

## Feature coverage and cost

Audit 6964 covered 13 training and six validation objects, 190,000 member rows and 2,489 nodes. Only the 1,706 training nodes contributed to each new channel fit. All four channels had nonzero variance. All real queries were valid at both scales and zero nodes had identical capped supports in this sample. The missing, partial and collapsed-support cases were exercised by fixtures. The base scaler SHA256 was `6824834c28bba359f7a75c03583a34dad0fb51da19e1c3fc5f59dad2fb52ff30`. The expanded diagnostic local scaler SHA256 was `5966eab622edab42f11630ce63b4a7c10266d5338884eed00afb40ef3813f845`. [Validity by scale and size](../results/e1/e1_07_feature_audit/smoke-6964/validity.csv) · [Feature distributions and correlations](../results/e1/e1_07_feature_audit/smoke-6964/feature_distributions.csv) · [Scaler and inventory identities](../results/e1/e1_07_feature_audit/smoke-6964/composite_scaler.json)

The two-worker extraction took 2.84 s, peaked at 375 MiB RSS per worker and added 300,884 bytes of sidecars. Mean local sidecar read and verification took 1.28 ms per object. Linear storage extrapolation gives roughly 0.5 GB for 32,106 objects, excluding filesystem allocation overhead and run artifacts. The two-worker restart took 1.06 s. The largest archived training and validation superpoints contained 8,404 and 2,891 members, respectively. A synthetic 10,000-member node produced identical output digests with query chunks of 32 and 256, alongside duplicate-only, singleton and two-point nodes. [Observed maxima](../results/e1/e1_07_feature_audit/scale-benchmark-v1/observed_maxima.json) · [Bounded-memory fixture](../results/e1/e1_07_feature_audit/scale-benchmark-v1/summary.json)

## Seed-42 diagnostic results

| Run on audit 6955 | Epoch 1 → final training loss | Selected epoch | Bandwidth | Replayed selection mIoU |
|---|---:|---:|---:|---:|
| Active, overfit one | 2.60958 → 0.00067 | 20 | 0.85 | 100.00% |
| Active, overfit ten | 3.10868 → 0.07535 | 160 | 0.85 | 60.64% |
| Active, smoke | 3.10868 → 2.32223 | 1 | 0.5 | 52.27% |
| Localoff, smoke | 3.10884 → 2.29280 | 2 | 0.7 | 51.59% |

Overfit selections use training objects. The mean between-instance distance minus the mean within-instance distance rose from 0.5593 to 3.0959 for one object and from 0.4892 to 2.6383 for ten. Smoke selection uses the first three frozen validation-selection objects and checks integration. The paired study requires each model’s independent full-run selection. [Active smoke replay](../results/e1/e1_07_allgeom_multiscale_late/seed_42/smoke-6960/reproduction/evaluation.json) · [Localoff smoke replay](../results/e1/e1_07_allgeom_multiscale_late_localoff/seed_42/smoke-6961/reproduction/evaluation.json)

The expanded audit also passed CPU smoke training and independent selection replay for both variants in job 6969, exit 0. Active and localoff achieved 52.70% and 52.07% respectively on the three diagnostic validation objects. Their initial state SHA256 was `eb02c0455d8d50a592620fbfdc665c956f518951b08b31113802367a4c3d1b28`, and both epoch-order hashes matched. Repeat L40S jobs 6965 and 6966 also completed with exit 0 using the 6960/6961 commands with `smoke-6964` as the audit. They replayed 52.27% active and 51.59% localoff mIoU. [Active CPU replay](../results/e1/e1_07_allgeom_multiscale_late/seed_42/cpu-smoke-6969/reproduction/evaluation.json) · [Localoff CPU replay](../results/e1/e1_07_allgeom_multiscale_late_localoff/seed_42/cpu-smoke-6969/reproduction/evaluation.json)

## Verified production audit

Approved Slurm job 6970 completed with exit 0 in 14m 06s. All 23,996 train, 3,999 validation and 4,111 test objects passed. The audit verified 3,479,288 nodes, reused 19 matching sidecars, and accounted for 464,126,404 bytes of cache. The eight-worker extraction and audit took 842.50 s with peak worker RSS of 379.44 MiB. The mean sidecar read and verification took 1.19 ms per object. All query rows were valid at both scales. No node had identical capped supports. [Production audit](../results/e1/e1_07_feature_audit/full-6970/summary.json) · [Validity by scale and size](../results/e1/e1_07_feature_audit/full-6970/validity.csv)

Each local channel used the same 2,630,206 valid training nodes. All four were active and nonconstant. Independent CPU job 6971 reread the local payloads, reproduced the fitted means and population deviations, and checked bitwise parity of the first nine adapter channels on nine real objects across all three splits. The complete verification took 28.32 s and exited 0. The production local scaler SHA256 is `8e632b7e19b99a1d530930784eb6b38f3b7d0693b05c66fb479d16c00a510a0e`. [Verification](../results/e1/e1_07_feature_audit/full-6970/verification/verification.json) · [Quantiles](../results/e1/e1_07_feature_audit/full-6970/verification/distributions.csv) · [Composite scaler](../results/e1/e1_07_feature_audit/full-6970/composite_scaler.json)

| Local channel | Training mean | Population standard deviation |
|---|---:|---:|
| mean_sv_k8 | 0.0016402622 | 0.0064952847 |
| std_sv_k8 | 0.0012177682 | 0.0044969921 |
| mean_sv_k24 | 0.0018038079 | 0.0069531937 |
| std_sv_k24 | 0.0004350579 | 0.0022247442 |

Job 6971 ran `python -m scripts.verify_sp_e1_07_audit --audit results/e1/e1_07_feature_audit/full-6970 --output results/e1/e1_07_feature_audit/full-6970/verification` with an after-success dependency on 6970. The launcher includes this verification for subsequent audits.

## Production stages

| Stage | Status | Command |
|---|---|---|
| Full extraction and train-only scaler | Completed. Jobs 6970 and 6971 both exited 0. | `bash run_e1_07_features.sh full` |
| Smoke replay using the production scaler | Submitted as jobs 6991 and 6992, pending. | `bash run_e1_07.sh E1-07 smoke --seed 42 --local-audit results/e1/e1_07_feature_audit/full-6970` and the same command with `E1-07-localoff` |
| Active and localoff pilots | NOT RUN. Require the production audit and pilot approval. | `bash run_e1_07.sh E1-07 pilot --seed 42` and `bash run_e1_07.sh E1-07-localoff pilot --seed 42` |
| Active and localoff full validation | Submitted as jobs 6994 and 6995 with after-success dependencies on production smoke jobs 6991 and 6992. | `bash run_e1_07.sh E1-07 full --seed 42` and `bash run_e1_07.sh E1-07-localoff full --seed 42` |
| Active versus localoff on validation | Submitted as job 6996 after both full jobs. | `bash run_e1_07.sh E1-07 compare --run "$ACTIVE_RUN" --reference "$LOCALOFF_RUN" --split val` |
| Held-out scoring, 4,111 objects | NOT RUN. Requires frozen full selections and separate held-out authorization. | `bash run_e1_07.sh E1-07 evaluate --checkpoint "$ACTIVE_RUN/best_checkpoint.pt" --split test` and `bash run_e1_07.sh E1-07-localoff evaluate --checkpoint "$LOCALOFF_RUN/best_checkpoint.pt" --split test` |
| Three held-out comparisons | NOT RUN. Require the two scored test directories. | Use the commands below. |

`ACTIVE_RUN` and `LOCALOFF_RUN` denote the completed seed-42 full run directories. `ACTIVE_TEST` and `LOCALOFF_TEST` denote their fresh `evaluate-<job>` directories. The default reference is E1-04 full-6634. Use `AFTER_JOB` for Slurm `afterok` dependencies. When multiple production audits exist, pass the same `--local-audit DIR` to both training commands.

```bash
bash run_e1_07.sh E1-07 compare --run "$ACTIVE_RUN" --reference "$LOCALOFF_RUN" --split test --scored "$ACTIVE_TEST" --reference-scored "$LOCALOFF_TEST"
bash run_e1_07.sh E1-07 compare --run "$ACTIVE_RUN" --split test --scored "$ACTIVE_TEST"
bash run_e1_07.sh E1-07-localoff compare --run "$LOCALOFF_RUN" --split test --scored "$LOCALOFF_TEST"
```

## Full-training submission

The user requested E1-07 full training. Both seed-42 variants were submitted against the production audit `results/e1/e1_07_feature_audit/full-6970`. The two production-scaler L40S smoke jobs must complete successfully before either full job becomes eligible. The full jobs include independent selection replay, 3,999-object validation, the fixed-bandwidth diagnostic and each variant's E1-04 comparison. The matched active/localoff comparison has its own after-success dependency on both full jobs.

| Job | Stage | Dependency | Command |
|---|---|---|---|
| 6991 | Active production-scaler smoke | None | `bash run_e1_07.sh E1-07 smoke --seed 42 --local-audit results/e1/e1_07_feature_audit/full-6970` |
| 6992 | Localoff production-scaler smoke | None | `bash run_e1_07.sh E1-07-localoff smoke --seed 42 --local-audit results/e1/e1_07_feature_audit/full-6970` |
| 6994 | Active full | afterok 6991 and 6992 | `AFTER_JOB=6991:6992 bash run_e1_07.sh E1-07 full --seed 42 --local-audit results/e1/e1_07_feature_audit/full-6970` |
| 6995 | Localoff full | afterok 6991 and 6992 | `AFTER_JOB=6991:6992 bash run_e1_07.sh E1-07-localoff full --seed 42 --local-audit results/e1/e1_07_feature_audit/full-6970` |
| 6996 | Active versus localoff validation | afterok 6994 and 6995 | `AFTER_JOB=6994:6995 bash run_e1_07.sh E1-07 compare --run results/e1/e1_07_allgeom_multiscale_late/seed_42/full-6994 --reference results/e1/e1_07_allgeom_multiscale_late_localoff/seed_42/full-6995 --split val` |

At submission all five jobs were pending. Each full job requests one L40S, two CPUs, 24 GiB host memory and up to 48 hours. The frozen protocol permits up to 150 epochs with validation every five epochs. Separate 50-epoch pilots remain unexecuted, following the user's request to proceed to full training. Held-out scoring remains pending separate authorization. Submission was recorded at 2026-12-08T16:43:47.090508+00:00.

## Authorized held-out evaluation

The user authorized the remaining held-out evaluations on 2026-12-09T09:09:51.908935+00:00. Jobs 7030 (E1-06 full-6944), 7031 (E1-07 full-6994) and 7032 (localoff full-6995) score their frozen selections on all 4,111 test objects. Job 7033 depends on all three succeeding, verifies ordered test coverage and checkpoint checksums, and generates E1-06 versus E1-04, active versus E1-04, localoff versus E1-04 and active versus localoff reports. Fresh scores live under `evaluate-7030`, `evaluate-7031` and `evaluate-7032` in the respective seed-42 prefixes. At submission 7030 was running and the remaining jobs were pending.

### Held-out execution progress

Jobs 7030 and 7031 completed with exit 0. Ordered coverage and checkpoint checksums were independently verified for all 4,111 objects in each evaluation. E1-06 achieved 63.6099% test mIoU and E1-07 active achieved 63.9531%. Localoff job 7032 remains queued for an L40S, and report job 7033 awaits its successful completion. The scheduler estimated 14:22 CET on 9 December for localoff at this check. The estimate can change. The final job verifies all three outputs, adds held_out_test links in the full-run directories, then generates all four paired reports.
