# E0-01 · Seed 42

**Completed 24 November 2026.** Full job `4372` achieved **61.73% full-point matched instance mIoU** and **78.46% known-type point accuracy** on all 4,111 held-out test objects. Validation selected epoch 60 at MeanShift bandwidth 0.5. [Selected checkpoint record](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/selection.json) · [Held-out test report](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/held_out_test/REPORT.md)

## Milestone report: C

**Branch / Git SHA:** `exp-00` at `8a2e81fe93c56e41a744c1651b66cf0f2758d61a` plus the working-tree source snapshots in each run.

**Files created:** [Frozen YAML](../configs/e0/e0_01_xyz_n_k8_uniform.yaml), [manifests](../configs/e0/manifests/), [model](../models/sp_dgcnn.py), [losses](../utils/sp_losses.py), [run data and provenance](../scripts/sp_e0_data.py), [training runner](../scripts/train_sp_e0.py), and the dataset, model, loss and metric tests in [tests](../tests/).

**Files modified:** [Experiment tracker](../EXPERIMENTS.md).

**Verified dataset/schema details:** The training, validation and test manifests contain 23,996, 3,999 and 4,111 distinct objects, respectively. Every listed ID has a prepared and original file. Four expected training objects lack prepared data (`04722`, `10317`, `21759`, `22497`). The regression tests compared cached and freshly validated records for training objects with 6, 102 and 562 nodes. Counts reproduced `sp_size` exactly. Raw type IDs and direction-vector slices follow the prepared schema and the legacy head. The 10,000 original rows for object `00001` map to 45 superpoints.

**Tests run (command → result):** `bash run_e0_01_xyz_n_k8_uniform.sh test` → seven audit and eleven E0-01 CPU tests passed in Slurm job 4374. These include repository pull/push parity, empty masks, equal-node MSE across analytic types, a normal-aware neighbor fixture, input order, finite gradients and a real optimizer step. Job 4364 passed the original assertions but reported failure on login-shell exit. Job 4365 verified the corrected launcher. [Logs](../logs/e0_01_xyz_n_k8_uniform/4374.out)

**Training/evaluation actually run:** `bash run_e0_01_xyz_n_k8_uniform.sh overfit-one` → job 4366 completed 160 epochs and standalone replay on an NVIDIA L40S. The diagnostic bandwidth was 0.85 throughout. The earliest perfect checkpoint was epoch 20.

**Artifacts / metrics produced:** The final embedding separated all seven eligible instances. Mean within-instance distance fell from 0.415 to 0.244, and mean pairwise center distance grew from 0.980 to 3.493. The diagnostic object has a 100% partition accuracy ceiling. [Original GT, superpoints and final prediction](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/overfit-one-4366/final/predictions_0.85/00001.png) · [Training curves](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/overfit-one-4366/curves.png)

| On training object 00001 | Initialization | Final epoch |
|---|---:|---:|
| Total objective | 2.435746 | 0.000569 |
| Pull | 0.035996 | 0 |
| Push | 0.519633 | 0 |
| Type cross-entropy | 1.816053 | 0.000569 |
| Analytic MSE | 0.640650 | 0.00000166 |
| Predicted clusters | 1 | 7 |
| Full-point matched mIoU | 3.08% | 100.00% |

**Deviations from spec:** Used the plan's verified-subset option. Each run caches the validated E0-00 records in process memory. Five fixed smoke reads took 28–42 ms each and repeat lookup took about 1 µs. Values, masks and row order matched. The legacy point-level entry points required no changes.

**Known issues or blockers:** One training object demonstrates memorization. Its pure partition limits what this result says about mixed superpoints.

**Next recommended atomic task:** The ten-object and smoke checks below exercise more difficult partitions and validation selection.

**Uncommitted changes remaining:** Baseline code, manifests, YAML, tests, launcher, tracker and this report remain in the working tree. Run artifacts are under the repository's ignored results and logs directories.

## Milestone report: D

**Branch / Git SHA:** `exp-00` at `8a2e81f` plus the sources saved with each run.

**Files created:** [Clustering](../utils/sp_clustering.py), [original-point metrics](../utils/sp_metrics.py), [standalone evaluator](../scripts/evaluate_sp_e0.py), [Slurm launcher](../run_e0_01_xyz_n_k8_uniform.sh), and this report.

**Files modified:** [Experiment tracker and job history](../EXPERIMENTS.md).

**Verified dataset/schema details:** The evaluator expands predictions through the original `point2sp`, masks negative source instance IDs, and scores unmatched GT instances at zero. It reports all known raw primitive IDs, empty-GT counts, and recall at IoU ≥ 0.5 by intersecting-superpoint count. E0-00 reports that 27.0%, 27.2% and 26.8% of original points lie in impure superpoints on train, validation and test. [Size and purity distributions](../results/e0/e0_00_data_audit/figures/partition_distributions.png)

**Tests run (command → result):** The CPU suite passed perfect, fragmented, merged, extra-cluster, empty-GT and ignored-point fixtures. Jobs 4368 and 4369 evaluated the same saved checkpoint on the same three validation IDs. Both returned mIoU 0.5129405364. Job 4369 also checked exact per-object partition checksums against the selection pass. Independent smoke training in job 4373 selected the same epoch, bandwidth and score. Job 4375 replayed it from its saved YAML and manifests. [Replay report](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/evaluate-4375/REPORT.md)

**Training/evaluation actually run:** Jobs 4367 and 4368 completed ten-object overfit and train-to-validation smoke. Pilot job 4370 completed 50 epochs. Full job 4372 then trained from seed 42 for 150 epochs on all 23,996 verified training objects, with 3,000 optimizer updates per epoch. Job 4371 was cancelled during preflight after Slurm started it without the intended dependency. [Job history](../EXPERIMENTS.md) · [Full training log](../logs/e0_01_xyz_n_k8_uniform/4372.out)

| Run | Selected epoch | Bandwidth | Selection mIoU (100 objects) | Full validation mIoU (3,999 objects) |
|---|---:|---:|---:|---:|
| Pilot 4370 | 30 | 0.5 | 64.69% | 61.36% |
| Full 4372 | 60 | 0.5 | 64.98% | 61.97% |

The full run evaluated six bandwidths every five epochs. The standalone evaluator reproduced all 100 selected partitions exactly. It confirmed the frozen checkpoint on full validation before scoring the held-out test split. [Pilot validation](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/pilot-4370/full_validation/REPORT.md) · [Full-run sweep](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/validation_sweep.csv) · [Selection replay](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/reproduction/REPORT.md) · [Full validation](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/full_validation/REPORT.md)

Training loss fell from 1.62448 at epoch 1 to 0.18176 at the selected epoch and 0.04634 at epoch 150. The saved history includes pull, push, type and analytic parameter losses for every epoch. [Training CSV](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/training.csv) · [Learning curves](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/curves.png)

**Artifacts / metrics produced:** Ten training objects span 45–175 nodes. Their mean matched mIoU rose from 13.60% to 53.93% at fixed bandwidth 0.85. Type accuracy rose from 5.08% to 90.71%. The final model recalled 13 of 40 instances touching one superpoint and 45 of 84 touching more than five. On `00827`, 139 superpoints represented 43 GT instances and the model predicted 13 clusters, leaving 30 GT instances unmatched. Object `03806` recovered all three instances. The smoke run selected epoch 2 and bandwidth 1.0. Its ten training objects produced two optimizer updates per epoch. [Ten-object outcomes](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/overfit-ten-4367/final/objects_0.85.csv) · [Smoke validation sweep](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/smoke-4368/validation_sweep.csv)

**Pilot handoff, 23 November 2026.** The first sweep gave the following results on the frozen validation subset.

| Pilot epoch 5 bandwidth | 0.3 | 0.5 | 0.7 | 0.85 | 1.0 | 1.3 |
|---|---:|---:|---:|---:|---:|---:|
| Validation subset mIoU | 52.75% | **62.58%** | 59.44% | 54.42% | 49.61% | 41.38% |

At fixed bandwidth 0.85, initialization scored 18.72% on the same 100 objects. Epoch 5 achieved 77.20% full-point type accuracy. At bandwidth 0.5, mean forward time was 1.68 ms, mean cached-read-through-scoring time was 66.08 ms and peak GPU allocation was 162.9 MiB. The first-sweep checkpoint SHA-256 is `b9f508fceabf8c217a67285c610198c844897b61262692b2193c79333515a76e`. [Epoch-5 metrics](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/pilot-4370/epoch_5/summary.json) · [Epoch-5 checkpoint snapshot](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/pilot-4370/epoch_5/checkpoint.pt) · [Pilot curves](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/pilot-4370/curves.png)

**Deviations from spec:** The pilot and full schedules use a fixed 100-object validation subset for their bandwidth sweeps. The selected pair is replayed on that subset and confirmed on the full validation manifest. The schedules use independent seed-42 initializations. Checkpoints support standalone inference. Training resume was outside the selected protocol.

**Known issues or blockers:** These results cover one seed. On test, recall at matched IoU ≥ 0.5 was 49.49% for instances touching one superpoint, 41.68% for two, 37.50% for three to five, and 56.14% for more than five. On object `53770`, 93.9% of points belonged to impure superpoints and the model recovered zero of the 15 instances supported by one superpoint. [Test metrics](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/held_out_test/REPORT.md) · [Ranked examples](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/held_out_test/examples_0.5.md)

**Next recommended atomic task:** Use job 4372 as the seed-42 uniform-weight reference for E0-02. Compare matched mIoU and recall by superpoint support on the same object IDs. [E0-02 plan](E0-02_Implementation_Plan.md)

**Uncommitted changes remaining:** Same working tree as milestone C, including the evaluator and launcher.

### Run commands

From the repository root, each launcher call creates a new Slurm job. The full launcher includes held-out evaluation. The final command independently evaluates that same selected checkpoint.

```bash
bash run_e0_01_xyz_n_k8_uniform.sh test
bash run_e0_01_xyz_n_k8_uniform.sh overfit-one
bash run_e0_01_xyz_n_k8_uniform.sh overfit-ten
bash run_e0_01_xyz_n_k8_uniform.sh smoke
bash run_e0_01_xyz_n_k8_uniform.sh pilot
AFTER_JOB=4370 bash run_e0_01_xyz_n_k8_uniform.sh full
bash run_e0_01_xyz_n_k8_uniform.sh evaluate --checkpoint results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/best_checkpoint.pt --split test
```

Further seeds and the E0-02/E0-03 comparisons belong to subsequent experiments.
