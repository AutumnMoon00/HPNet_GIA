# E0-02 · Point-count-weighted supervision, seed 42

## Milestone report: E

**Branch / Git SHA:** `exp-00` at `8a2e81fe93c56e41a744c1651b66cf0f2758d61a`, plus each job’s working-tree source snapshot.

**Files created:** The [E0-02 protocol](../configs/e0/e0_02_xyz_n_k8_countweighted.yaml) and [launcher](../run_e0_02_xyz_n_k8_countweighted.sh) select the new workflow. The [weighted loss](../experiments/e0_02/losses.py), [training](../experiments/e0_02/train.py), [evaluation](../experiments/e0_02/evaluate.py), [provenance](../experiments/e0_02/protocol.py), [paired analysis](../experiments/e0_02/compare.py), [CPU tests](../tests/test_e0_02.py) and this report belong to E0-02.

**Files modified:** The shared [experiment tracker](../EXPERIMENTS.md) receives append-only job events. The nine source files saved with baseline job 4372, including its launcher, match their working-tree counterparts byte for byte. E0-02 imports the validated record reader, XYZ + normal forward pass, DGCNN, eligibility masks, uniform reference, optimizer accumulation update, MeanShift clustering, expansion, Hungarian scoring, summaries and fixed prediction exports. Its own entry points select the weighted loss in both training and evaluation. E0-01 continues to use its original launcher and imports.

**Verified dataset/schema details:** Job 4839 compared parsed protocols against job 4372 and verified both copies of all six manifest hashes. The scientific difference is `loss.node_weighting`. The training, validation and test splits contain 23,996, 3,999 and 4,111 objects. The same four training exclusions apply. On real objects with 6, 102 and 562 nodes, each node had a positive integer size identical to its original-point membership count. Size is used for supervision and diagnostics only.

**Tests run (command → result):** `bash -n run_e0_02_xyz_n_k8_countweighted.sh` passed. `bash run_e0_02_xyz_n_k8_countweighted.sh test` (4839) passed seven audit tests, eleven baseline tests and six E0-02 tests. The weighted fixture produced object pull 0.125 and push 0.5. Component values and gradients agreed with explicit row replication in float64 at absolute and relative tolerances of 1e-10. The real-object test verified finite losses and gradients, an optimizer update and identical predictions after changing only sizes. [Test logs](../results/e0/e0_02_xyz_n_k8_countweighted/seed_42/test-4839/)

**Training/evaluation actually run:** The baseline checkpoint replay (4840) reproduced mIoU 0.649755222761754 at epoch 60 and bandwidth 0.5 on all 100 selection objects, including every saved partition checksum. Both weighted overfit runs completed 160 epochs at bandwidth 0.85. The smoke run completed two epochs, with two updates per epoch over ten training objects. Selection and standalone replay agreed on all three smoke objects at epoch 2, bandwidth 1.0, mIoU 0.5058505670980825. [Baseline replay](../results/e0/e0_02_xyz_n_k8_countweighted/seed_42/evaluate-4840/REPORT.md) · [Smoke replay and exports](../results/e0/e0_02_xyz_n_k8_countweighted/seed_42/smoke-4843/reproduction/REPORT.md)

**Artifacts / metrics produced:** These objectives, cluster totals and mIoUs come from initialization and final evaluation on the same training IDs.

| Weighted diagnostic | Mean object objective | Total predicted clusters | Mean full-point matched mIoU |
|---|---:|---:|---:|
| [One object, job 4841](../results/e0/e0_02_xyz_n_k8_countweighted/seed_42/overfit-one-4841/final/) | 2.540411 → 0.000581 | 1 → 7 | 3.08% → 100.00% |
| [Ten objects, job 4842](../results/e0/e0_02_xyz_n_k8_countweighted/seed_42/overfit-ten-4842/final/) | 3.192476 → 0.066260 | 25 → 140 | 13.60% → 58.78% |

Pilot job **4844** completed in 2:21:00. Full job **4845** ran all 150 epochs and completed in **6:40:53**, including standalone selection replay, full validation, held-out testing and the paired report. Training loss fell from 1.50725 at epoch 1 to 0.04593 at epoch 150. Selection chose epoch **100** at bandwidth **0.5** with mIoU **64.8205%**, reproduced on all 100 selection objects.

| Full-split metric | E0-01 | E0-02 | Change (pp) |
|---|---:|---:|---:|
| Validation matched mIoU | 61.973% | 62.075% | +0.102 |
| Test matched mIoU | 61.732% | 61.564% | -0.168 |
| Test known-type point accuracy | 78.457% | 78.772% | +0.315 |
| Test recall, one touching superpoint | 49.486% | 50.666% | +1.179 |
| Test recall, two touching superpoints | 41.679% | 41.000% | -0.679 |

For seed 42, count weighting slightly improved validation mIoU and reduced held-out test mIoU. Test mIoU fell by 0.641 percentage points on high-share objects and 0.110 points on the remaining objects. [Paired report](../results/e0/e0_02_xyz_n_k8_countweighted/seed_42/full-4845/paired_comparison/REPORT.md) · [Full job log](../logs/e0_02_xyz_n_k8_countweighted/4845.out)

**Deviations from spec:** Experiment-specific files implement the changes the plan originally proposed inside E0-01 files. The archived per-instance records give baseline test recall **43.53%** (7,408 / 17,019) for GT instances touching 3–5 superpoints. The plan quotes 37.50%. The comparison uses the saved records. [Baseline held-out test](../results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372/held_out_test/REPORT.md)

**Known issues or blockers:** Slurm reported exit code 0 and the full-run error log was empty. The paired comparison covers one seed. A supplementary CPU render of the GPU smoke checkpoints differed in a cluster partition. Replay and paired-figure checks on the NVIDIA L40S reproduced all six smoke partitions across the two methods (three objects, 35 GT instances). Full scoring and figure generation use that GPU backend.

**Next recommended atomic task:** Job 4845 completed these stages. The paired report contains the selected epoch and bandwidth, percentage-point differences, known-type point accuracy, per-type IoU, support-bin recall and denominators, largest-node share analysis, timing, peak memory and matched clouds for the largest gains and losses. Interpretation is limited to seed 42. [Full validation](../results/e0/e0_02_xyz_n_k8_countweighted/seed_42/full-4845/full_validation/REPORT.md) · [Held-out test](../results/e0/e0_02_xyz_n_k8_countweighted/seed_42/full-4845/held_out_test/REPORT.md) · [Paired result](../results/e0/e0_02_xyz_n_k8_countweighted/seed_42/full-4845/paired_comparison/REPORT.md)

**Uncommitted changes remaining:** E0-02 code and documentation are in the working tree alongside pre-existing work. Logs and result directories are ignored by Git.

### Commands

From the repository root, the launch sequence used for the replay and experiments was:

```bash
launcher=run_e0_02_xyz_n_k8_countweighted.sh
baseline=results/e0/e0_01_xyz_n_k8_uniform/seed_42/full-4372
bash "$launcher" test
bash "$launcher" evaluate --checkpoint "$baseline/best_checkpoint.pt" --split selection
AFTER_JOB=4840 bash "$launcher" overfit-one
AFTER_JOB=4840 bash "$launcher" overfit-ten
AFTER_JOB=4840 bash "$launcher" smoke
bash "$launcher" pilot
AFTER_JOB=4844 bash "$launcher" full
```

For a new run, use its own job IDs for dependencies. The full launcher runs the following final steps inside its GPU allocation. Standalone replay requires a fresh evaluation output directory.

```bash
run=results/e0/e0_02_xyz_n_k8_countweighted/seed_42/full-4845
python -m experiments.e0_02.evaluate --checkpoint "$run/best_checkpoint.pt" --split selection --output "$run/reproduction"
python -m experiments.e0_02.evaluate --checkpoint "$run/best_checkpoint.pt" --split val --output "$run/full_validation"
python -m experiments.e0_02.evaluate --checkpoint "$run/best_checkpoint.pt" --split test --output "$run/held_out_test"
python -m experiments.e0_02.compare --run "$run"
```
