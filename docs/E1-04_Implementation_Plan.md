# E1-04 implementation plan · All geometry, late fusion

## Objective and scope

Complete the seed-42 full run of `e1_04_allgeom_late` under the frozen E1 protocol. E1-04 activates PCA features, mean angular normal deviation, and log point count together. Compare with E1-05 to measure the contribution of the full geometry input under the same architecture, with E1-01 to measure the joint contribution of normal variation and point count beyond PCA, and with frozen E0-02 to measure the practical gain over the existing pipeline. The individual contributions of normal variation and point count require E1-02 and E1-03. Record those comparisons as pending for this milestone. [E1 specification](../HPNet_E1_Geometric_Features_Implementation_Spec.md#e1-04--full-geometric-representation-main-e1-model)

The shared late-fusion model, E1-04 config, and train/evaluate launcher already ran the GPU smoke and pilot. The remaining implementation work is to verify the all-channel path, extend paired reporting to E1-04, and execute the full protocol after approval. Keep the scope to E1-04 and reuse the completed references. [E1-01 implementation plan](E1-01_Implementation_Plan.md) · [E1-01 milestone report](E1-01_Milestone_Report.md)

## Starting evidence and frozen references

| Artifact | Verified status |
|---|---|
| E0-02 parent `full-4845` | Selected epoch 100 and bandwidth 0.5. Full validation mIoU 62.07%, held-out mIoU 61.56%. |
| E1-00 cache and scaler `full-4938` | Audit and independent verification passed. Covers 23,996 train, 3,999 validation, and 4,111 test objects, with 3,479,288 geometry rows. |
| E1-04 GPU smoke `4955` | Training, saved checkpoint, and standalone selection replay completed. |
| E1-04 pilot `4960` | 50 epochs, selected epoch 30 and bandwidth 0.5. Selection mIoU 65.98%, full validation mIoU 63.53%, known-type point accuracy 81.35%. |
| E1-05 paired pilot `4959` | 50 epochs, full validation mIoU 61.97%. E1-04 led by 1.56 percentage points at the pilot budget. |
| E1-01 full `4972` | Selected epoch 70 and bandwidth 0.5. Full validation mIoU 63.72%, held-out mIoU 63.27%. |
| E1-01 archived selection replay | Verified the checkpoint SHA256 against `selection.json`. The archived [replay](../results/e1/e1_01_pca_late/seed_42/full-4972/reproduction/evaluation.json) reproduced mIoU 0.6637313123280599. The epoch-70 and replay CSVs contain the same 100 unique IDs in frozen manifest order and match on all 100 partition hashes. |
| E1-05 full `4973` | Selected epoch 50 and bandwidth 0.5. Full validation mIoU 61.97%, held-out mIoU 61.79%. |
| E1 final scoring `4974` | Completed held-out scoring for E1-01 and E1-05 and paired reports for E1-01. |

Use the pilot for integration and resource sizing. For the primary result use a scratch-trained full E1-04 run and the completed full references. The pilot ran in 2 hours 49 minutes and training loss fell from 1.2501 to 0.2191. The two completed E1 full runs each took about eight hours. [E1-04 pilot validation](../results/e1/e1_04_allgeom_late/seed_42/pilot-4960/full_validation/REPORT.md) · [E1-04 pilot training](../results/e1/e1_04_allgeom_late/seed_42/pilot-4960/training.csv) · [E1-00 audit](E1-00_Milestone_Report.md)

The [pre-E1-04 source archive](../results/e1/source_snapshots/pre-e1-04-v1.tar.gz) captures the working tree at base commit `8023c39a578a180dffcc5ff831ea67b1728bce98`, including untracked E1 configs, launchers, tests and source. All 137 archived entries were checked against the working tree before this plan update. Its SHA256 is `e6cf7d814249b05a417dbebbcf160c226c96f32709dd035c74b22af1488b3958`. To recover this version, verify the digest and extract into an empty directory. Use the existing frozen datasets, cache, scaler, reference runs and environment alongside the restored source.

## A. Verify the protocol and all-channel input

1. Read the E0-02 reference lock and its saved protocol, the E1-00 audit pass marker and inventory, and the archived E1-04 pilot and E1-01/E1-05 full protocols. Confirm split checksums, ordered object IDs, schema and cache digests, and the train-only scaler SHA256 `6824834c28bba359f7a75c03583a34dad0fb51da19e1c3fc5f59dad2fb52ff30`. Resolve the full E1-04 protocol from its config and compare it with both full E1 protocols. The intentional E1 variant differences are experiment identity, feature group, and mask. Preserve completed artifacts and the original/prepared data. [Reference lock](../results/e1/reference_lock.json) · [E1-04 config](../configs/e1/e1_04_allgeom_late.yaml) · [Protocol resolver](../experiments/e1/protocol.py)
2. Verify that E1-04 supplies the existing XYZ and representative normal to the encoder and passes these nine standardized channels to residual late fusion in order:

   ```text
   lambda1, lambda2, lambda3, linearity, planarity, scattering,
   surface_variation, normal_var_rad, log_point_count
   mask = [1, 1, 1, 1, 1, 1, 1, 1, 1]
   ```

   Check at least one real cached object against the production scaler and node mapping. Confirm 1,460,992 trainable parameters, including 141,152 in fusion, and the same three heads and nominal topology as E1-01 and E1-05. With weights and XYZ/normals fixed, use a nondegenerate fixture to vary the normal-variation and point-count channels independently. Require unchanged indices for all three pre-fusion graphs and unchanged encoder features, with a measurable change in the fused tensor or head outputs. Reuse the existing model, cache, compatibility, and graph tests and extend coverage where these E1-04 checks are missing. [Fusion model](../models/sp_geom_fusion.py) · [Fusion tests](../tests/test_sp_geom_fusion.py) · [E1 integration tests](../tests/test_e1_01.py)
3. Check Slurm accounting, the smoke and pilot selections and replays, and finite training and gradient diagnostics. Rerun the shared regression suite for the final code. If changes touch training, data loading, geometry, or the model, rerun the affected GPU smoke and replay before training. Use the existing pilot evidence when its protocol and execution path still match.

**Pass when** the full protocol matches both E1 references, real cached inputs preserve row identity, the all-channel feature test passes, and the pilot and regression evidence support the launch.

## B. Implement paired reporting

Extend `experiments/e1/compare.py`, which currently accepts E1-01 as the candidate. Keep the existing E1-01 comparisons usable. For E1-04, accept the frozen E0-02 run and the full-budget E1-05 and E1-01 runs as references. Identify candidates and references by saved protocol rather than directory name alone. Require full-run selections, a matched protocol for E1 peers, a valid frozen E0-02 identity, identical split manifests, and each variant's own selected epoch and bandwidth. Validate complete unique object IDs and pair GT instances by original object and instance ID. Check GT support, known-type point counts, and partition ceiling before computing deltas. Reject a pilot, a swapped split, or a protocol mismatch. Use the existing comparison machinery for CSVs, paired effect plots, and checksum-verified prediction examples. Label the E1-04 columns and reports with its experiment identity. [Paired reporting code](../experiments/e1/compare.py)

Exercise the three E1-04 comparison paths and the existing E1-01 path. Check rejection of at least one incompatible comparison. Exercise existing archived full artifacts where possible and use fixtures for E1-04 until its real full artifacts exist.

After the final E1-04 code edits and before full training, replay E1-01 job 4972 with the current source. Submit from the repository root in a login shell. The launcher writes to a fresh `results/e1/e1_01_pca_late/seed_42/evaluate-<job-id>/` directory.

```bash
bash run_e1.sh E1-01 evaluate \
    --checkpoint results/e1/e1_01_pca_late/seed_42/full-4972/best_checkpoint.pt \
    --split selection
```

Require a successful job, epoch 70, bandwidth 0.5, all 100 frozen selection IDs, absolute mIoU difference at most `1e-8` from `0.6637313123280599`, and identical `partition_sha256` for every object against the archived epoch-70 CSV. The selection evaluator already checks checkpoint identity, mIoU and partitions. Record the job ID, coverage, measured mIoU and output path.

**Pass when** the three E1-04 comparisons and the existing E1-01 comparisons pass their protocol and split checks, and the post-edit E1-01 checkpoint replay passes.

## C. Execute the full run after approval

Before submitting the full GPU job, obtain explicit approval under the E1 specification. Verify the Slurm GPU partition, `research` QoS, the `hpnet_l40s` environment, and input paths on the compute node. Use the existing launcher with one L40S and 24 GiB host memory, consistent with the pilot and completed E1 full jobs. Record submission, status, exit code, and log locations in `EXPERIMENTS.md`.

```bash
bash -n run_e1.sh
bash run_e1.sh E1-04 test
bash run_e1.sh E1-04 full --seed 42
```

The full job trains from scratch for up to 150 epochs using the exact frozen training list, with seed 42, k=8, augmentation off, one object per forward, and eight-object gradient accumulation. Keep count-weighted E0-02 loss reductions, Adam at 0.001 and the archived LR drops at 60 and 110 with gamma 0.3. Preserve the frozen early-stop and order policies.

Validate every five epochs and at the final epoch on the same saved 100 objects using bandwidths `[0.3, 0.5, 0.7, 0.85, 1.0, 1.3]`. Select maximum matched instance mIoU, breaking ties by earliest epoch and then lowest bandwidth. Archive the sweep, selection, checkpoint digest, resolved protocol, copied hashed manifests, source snapshot, and software/hardware provenance. Require an independent replay with mIoU within `1e-8` and identical per-object partition hashes. Then score all 3,999 validation objects at the selected bandwidth and at the frozen parent's 0.5 bandwidth. Keep the latter as a diagnostic even if the bandwidths coincide. [Launcher](../run_e1.sh) · [Training](../experiments/e1/train.py) · [Checkpoint evaluator](../experiments/e1/evaluate.py)

**Pass when** Slurm reports success, the full artifacts are present, checkpoint replay passes, and both validation evaluations cover the frozen split.

## D. Evaluate and report

Run the three paired comparisons on full validation. Predeclare the same references for held-out reporting. After validation replay passes, the E1-04 checkpoint and bandwidth are frozen, and held-out scoring is authorized, evaluate all 4,111 test objects once with the approved selection. Reuse the archived E0-02, E1-01, and E1-05 test outputs. Keep held-out results out of checkpoint, bandwidth, and E2 parent selection.

From the repository root in the verified environment, set `train_job` to the completed E1-04 full job ID. Use the following validation commands after implementing step B:

```bash
run="results/e1/e1_04_allgeom_late/seed_42/full-${train_job}"
parent="results/e0/e0_02_xyz_n_k8_countweighted/seed_42/full-4845"
control="results/e1/e1_05_fusion_control/seed_42/full-4973"
pca="results/e1/e1_01_pca_late/seed_42/full-4972"

python -m experiments.e1.compare --run "$run" --reference "$parent" --split val --output "$run/vs_e0_val"
python -m experiments.e1.compare --run "$run" --reference "$control" --split val --output "$run/vs_control_val"
python -m experiments.e1.compare --run "$run" --reference "$pca" --split val --output "$run/vs_pca_val"
```

For the approved test stage, evaluate with the following command and run the same three comparisons with `--split test` and distinct `*_test` output directories:

```bash
python -m experiments.e1.evaluate --checkpoint "$run/best_checkpoint.pt" \
    --expect-experiment e1_04_allgeom_late --split test --output "$run/held_out_test"
```

Use Slurm for GPU scoring and example replay. If separately scheduled, use a dependency on successful training and validation. Give failed retries fresh output paths where needed and preserve completed evaluation artifacts.

Write `docs/E1-04_Milestone_Report.md` and link it from the tracker. Include:

- Selected epoch, bandwidth, selection and full validation mIoU, held-out status, and signed percentage-point deltas against each reference. Label results as seed 42.
- Known-type point accuracy, per-type matched instance IoU, matched-IoU ≥ 0.5 recall for instances touching 1, 2, 3–5, and more than 5 superpoints, cluster counts, and split and merge diagnostics.
- Report training and full-validation pull, push, type and parameter losses for the selected checkpoint, using the frozen E0-02 reductions. Use the selected epoch's training row and the selected checkpoint's full-validation object rows. For validation parameter loss, report valid supervision by primitive type using the same analytic mask as the loss, with the number of eligible superpoints and their represented point counts. Include zero-support types explicitly. Discuss changes across classification, clustering and parameter prediction alongside those denominators. [E1 required metrics](../HPNet_E1_Geometric_Features_Implementation_Spec.md#102-required-metrics)
- Paired per-object results and plots by node count, impurity, and the frozen E0-02 largest-node-share threshold. Link the E1-00 geometry audit for low-support and degenerate regions. Include representative fixed-ID exports and examples for the largest gains and losses.
- Synchronized forward and end-to-end timing, peak allocated GPU memory, cache size and read overhead, and the offline extraction runtime. Link the training curves, sweep, source and protocol provenance, and per-object/per-instance CSVs.
- Commands and job IDs, replay and coverage outcomes, deviations, and outstanding work with the reason and command where available. Record E1-02/E1-03 comparisons as pending until those full runs exist.

**Completion** requires the feature and comparison checks, the seed-42 full run and standalone replay, both full-validation evaluations, and the three paired validation reports. The experiment's final held-out deliverable requires the authorized test evaluation and three paired test reports. Report either stage with its actual status and keep E2 parent selection for the complete primary study.
