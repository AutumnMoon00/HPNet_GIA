# E1-06 milestone · All geometry, early fusion

The additive implementation and CPU preflight are complete. The model uses the frozen XYZ/normal first graph and constructs 30-channel EdgeConv features from all 15 inputs. It has 1,320,992 trainable parameters, 1,152 more than E0-02 and 140,000 fewer than E1-04. The frozen protocol and manifests match E1-04 apart from experiment identity and architecture. All 139 pre-existing source and config files match the checksums in the archived working-tree snapshot. [Plan](E1-06_Implementation_Plan.md) · [Launcher](../run_e1_06.sh) · [Snapshot manifest](../results/e1/source_snapshots/pre-e1-06-v1.json)

## Verified checks

- Slurm job `6724` passed all 41 shared and E1-06 tests with exit code 0. The checks cover first-graph parity with E0, the widened edge tensor, learned graph inputs, singleton and ordered-node behavior, the production scaler on an archived object, supervised gradients on the new geometry columns, and protocol and checkpoint mismatches. Paired-reporting tests exercise the frozen 3,999-object validation join and reject a pilot and a swapped split. The five E1-06 tests passed again under their dedicated filename, outside the legacy launcher’s test discovery patterns. [Slurm log](../logs/e1_06_allgeom_early/6724.err) · [Tests](../tests/test_early_geom_fusion.py)
- Standalone CPU replays reproduced the selected early-fusion mIoU and partition hashes in all three small runs. The prediction exporter verified both early- and late-fusion partition hashes for three real objects and wrote the matched predictions and later-graph sensitivity diagnostics. [Verified examples](../results/e1/e1_06_allgeom_early/seed_42/cpu-smoke-example-check-v1/example_graph_sensitivity.csv)
- The original evaluator loaded all three archived late-fusion checkpoints on CPU. Their original selections used an L40S. The CPU check matched 83/100 E1-01, 91/100 E1-04 and 86/100 E1-05 partition hashes and failed the strict selection mIoU check for each. The same-device L40S compatibility check is queued as job `6725`, using the original evaluator and fresh E1-06 output directories.

| CPU diagnostic | Objects | Epoch 1 → final training loss | Selected epoch | Bandwidth | Replayed selection mIoU |
|---|---:|---:|---:|---:|---:|
| [Overfit one](../results/e1/e1_06_allgeom_early/seed_42/cpu-overfit-one-impl-v1/reproduction/evaluation.json) | 1 | 2.91494 → 0.02087 | 20 | 0.85 | 100.00% |
| [Overfit ten](../results/e1/e1_06_allgeom_early/seed_42/cpu-overfit-ten-impl-v1/reproduction/evaluation.json) | 10 | 3.25813 → 0.05997 | 160 | 0.85 | 58.00% |
| [Smoke](../results/e1/e1_06_allgeom_early/seed_42/cpu-smoke-impl-v1/reproduction/evaluation.json) | 3 | 3.25813 → 2.42970 | 1 | 0.7 | 39.33% |

Overfit selection uses training objects. Smoke selection uses the first three frozen validation-selection objects and checks integration. Full-validation metrics require completing the full experiment.

## Slurm and remaining stages

| Job | Command | Status at handoff |
|---|---|---|
| 6724 | `bash run_e1_06.sh test` | Completed, exit 0. |
| 6725 | `bash run_e1_06.sh compatibility` | Completed, exit 0. E1-01, E1-04 and E1-05 passed their L40S selection replays. |
| 6726 | `AFTER_JOB=6725 bash run_e1_06.sh overfit-one` | Completed, exit 0, including replay. |
| 6727 | `AFTER_JOB=6726 bash run_e1_06.sh overfit-ten` | Completed, exit 0, including replay. |
| 6728 | `AFTER_JOB=6727 bash run_e1_06.sh smoke` | Completed, exit 0, including replay. |
| 6729 | `bash run_e1_06.sh pilot --seed 42` | Completed, exit 0, in 2h 44m. Epoch 45, bandwidth 0.5, 63.66% full-validation mIoU on 3,999 objects. [Validation](../results/e1/e1_06_allgeom_early/seed_42/pilot-6729/full_validation/evaluation.json) |
| 6944 | `bash run_e1_06.sh full --seed 42` | Approved and submitted. Pending at submission. |

The full job includes training, standalone replay, full validation and the paired E1-04 validation report. E1-06 held-out scoring follows the frozen model selection and its separate authorization.

## Authorized held-out evaluation

The user authorized the remaining held-out evaluations on 2026-12-09T09:09:51.908935+00:00. Jobs 7030 (E1-06 full-6944), 7031 (E1-07 full-6994) and 7032 (localoff full-6995) score their frozen selections on all 4,111 test objects. Job 7033 depends on all three succeeding, verifies ordered test coverage and checkpoint checksums, and generates E1-06 versus E1-04, active versus E1-04, localoff versus E1-04 and active versus localoff reports. Fresh scores live under `evaluate-7030`, `evaluate-7031` and `evaluate-7032` in the respective seed-42 prefixes. At submission 7030 was running and the remaining jobs were pending.

### Held-out execution progress

Jobs 7030 and 7031 completed with exit 0. Ordered coverage and checkpoint checksums were independently verified for all 4,111 objects in each evaluation. E1-06 achieved 63.6099% test mIoU and E1-07 active achieved 63.9531%. Localoff job 7032 remains queued for an L40S, and report job 7033 awaits its successful completion. The scheduler estimated 14:22 CET on 9 December for localoff at this check. The estimate can change. The final job verifies all three outputs, adds held_out_test links in the full-run directories, then generates all four paired reports.
