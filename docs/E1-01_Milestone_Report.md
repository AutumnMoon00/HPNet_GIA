# E1-01 · PCA late fusion implementation and run status

**The E1-only implementation and CPU integration checks passed. GPU overfit checks, smoke runs and paired pilots passed. Full-budget comparisons are pending.** Start from the E0-02 seed-42 parent and E1-00 audit `full-4938`. All E1 variants use the full training scaler `6824834c28bba359f7a75c03583a34dad0fb51da19e1c3fc5f59dad2fb52ff30`. The loader checks live object membership, source geometry, row order and payload digest at first read. E1-01 activates the seven standardized PCA slots and zeros the last two. The model has 1,460,992 trainable parameters, including 141,152 in residual fusion. E1-04 and E1-05 have the same topology. [Plan](E1-01_Implementation_Plan.md) · [PCA config](../configs/e1/e1_01_pca_late.yaml) · [Launcher](../run_e1.sh)

## Completed checks

Job 4958 passed 34 CPU tests. These cover geometry alignment, mask and protocol rejection, fixed-weight pre-fusion graph invariance, singleton and variable-size graphs, node permutations, real supervised gradients and strict loading of the frozen E0 checkpoint. Bypassing fusion reproduced all three E0 outputs exactly on the real fixture, with matching losses and cluster assignments. The earlier test job 4949 attempted to require nonzero gradients from trained parity-test weights on one object and failed. Its dependent job 4950 was cancelled. The corrected test uses seed-42 scratch weights and two supervised objects for the gradient check. [Regression log](../logs/e1_01_pca_late/4958.err)

Slurm scheduled a supplemental one-CPU integration job while the four L40S GPUs were allocated. Job 4957 trained and replayed all five small runs on the CPU backend. Every selected checkpoint reproduced its selection mIoU and partition hashes in the standalone evaluator. The smoke scores below cover only three validation objects and test the pipeline.

| Run | Objects scored | Epoch selected | Bandwidth | Selected matched instance mIoU |
|---|---:|---:|---:|---:|
| PCA overfit-one | 1 train | 20 | 0.85 | 100.00% |
| PCA overfit-ten | 10 train | 160 | 0.85 | 56.63% |
| PCA smoke | 3 validation | 2 | 0.85 | 51.34% |
| ALL smoke | 3 validation | 2 | 0.85 | 51.53% |
| CONTROL smoke | 3 validation | 2 | 0.85 | 51.30% |

PCA overfit-one improved from 3.08% at initialization to 100.00% at epoch 160, and training loss fell from 2.6096 to 0.0007. PCA overfit-ten improved from 13.94% to 56.63%, and training loss fell from 3.1086 to 0.1009. [One-object replay](../results/e1/e1_01_pca_late/seed_42/cpu-overfit-one-4957/reproduction/REPORT.md) · [Ten-object replay](../results/e1/e1_01_pca_late/seed_42/cpu-overfit-ten-4957/reproduction/REPORT.md) · [PCA smoke replay](../results/e1/e1_01_pca_late/seed_42/cpu-smoke-4957/reproduction/REPORT.md) · [ALL smoke replay](../results/e1/e1_04_allgeom_late/seed_42/cpu-smoke-4957/reproduction/REPORT.md) · [CONTROL smoke replay](../results/e1/e1_05_fusion_control/seed_42/cpu-smoke-4957/reproduction/REPORT.md)

Job 4961 repeated the PCA CPU smoke with per-epoch order hashes and first-contributing-object gradient norms. Both epochs had two optimizer steps and finite nonzero geometry, fusion and backbone gradient norms. The selected checkpoint again replayed at 51.34% on the three validation IDs. [Training diagnostics](../results/e1/e1_01_pca_late/seed_42/cpu-smoke-4961/training.csv) · [Standalone replay](../results/e1/e1_01_pca_late/seed_42/cpu-smoke-4961/reproduction/evaluation.json)

## GPU schedule and remaining gates

| Job | Submitted command | Prerequisite |
|---|---|---|
| 4952 | `bash run_e1.sh E1-01 overfit-one --seed 42` | Successful CPU tests and an available L40S |
| 4953 | `bash run_e1.sh E1-01 overfit-ten --seed 42` | 4952 |
| 4954 | `bash run_e1.sh E1-01 smoke --seed 42` | 4953 |
| 4955 | `bash run_e1.sh E1-04 smoke --seed 42` | 4953 |
| 4956 | `bash run_e1.sh E1-05 smoke --seed 42` | 4953 |
| 4959 | `bash run_e1.sh E1-05 pilot --seed 42` | 4954, 4955, 4956 and regression job 4958 |
| 4960 | `bash run_e1.sh E1-04 pilot --seed 42` | Same gates as 4959 |

All seven GPU jobs completed with exit code 0 and empty stderr. The approved pilots each request one GPU and 24 GiB host memory, train for up to 50 epochs, replay the selected checkpoint, and score all 3,999 validation objects. Slurm uses `afterok` dependencies. Inspect the pilot learning curves, gradient norms, replay logs, timing and full validation before freezing the common protocol for full training. Run directories use `results/e1/<experiment>/seed_42/<mode>-<job>/`.

## Full training and final scoring

| Job | Run | Work |
|---|---|---|
| 4972 | E1-01 PCA | Seed 42, up to 150 epochs, selection replay and full validation |
| 4973 | E1-05 control | Same training budget, seed, manifests and validation protocol |
| 4974 | Final scoring | Held-out evaluation of both selected checkpoints, then validation and test comparisons against each other and frozen E0-02 |

Job 4974 uses Slurm `afterok:4972:4973` so held-out scoring begins after both selected checkpoints pass validation and replay. At submission Slurm reported the GPU node unavailable. The queued training jobs will start when Slurm allocates the node.

## Verified GPU results

All seven selected checkpoint hashes matched the saved selections. Standalone replay reproduced each selected mIoU and all per-object partition hashes. Training metrics were finite. The PCA overfit runs improved from 3.08% to 100.00% on one object and from 13.94% to 58.12% on ten.

| Seed-42 pilot | Epochs run | Selected epoch | Bandwidth | Selection mIoU | mIoU on all 3,999 validation objects |
|---|---:|---:|---:|---:|---:|
| E1-05 CONTROL (4959) | 50 | 50 | 0.5 | 64.63% | 61.97% |
| E1-04 ALL (4960) | 50 | 30 | 0.5 | 65.98% | 63.53% |

[CONTROL full validation](../results/e1/e1_05_fusion_control/seed_42/pilot-4959/full_validation/REPORT.md) · [ALL full validation](../results/e1/e1_04_allgeom_late/seed_42/pilot-4960/full_validation/REPORT.md)
