# E2 · Held-out evaluation of completed experiments

The user authorized held-out evaluation of the completed E2 experiments before proceeding to E2-07 and later studies. The pre-test configuration lock freezes E2-01, E2-02, E2-03, E2-04 and all three E2-06 sampling caps at their existing validation settings. E2-00 is the semantic control. E2-05 is a validation-only GT oracle diagnostic. The same ordered 4,111 test IDs and frozen E1-07-localoff full-6995 checkpoint are used for every path. [Configuration lock](../results/e2/held_out/phase1-20261218/test_lock.json)

The standalone test runner builds a checksummed test prediction cache and uses the existing E2 scoring and clustering functions. It verifies all reference assets and validation receipts before scoring. The phase-one results constitute held-out evaluation of the registered methods. Subsequent experiments retain their predeclared validation comparisons and cannot tune on these test results.

| Job | Work |
|---|---|
| 7491 | Freeze-compatible test prediction caching on one L40S |
| 7492 | Dependent CPU scoring of the frozen roster with eight workers |

The cache and score jobs have 30-minute and 45-minute time limits respectively. The scoring job verifies full ordered parent parity, reports original-point metrics and pairs each method against the frozen semantic reference. The earlier validation runners continue to enforce their validation-only split contract.

~~~bash
bash run_e2_heldout.sh freeze --output results/e2/held_out/phase1-20261218
bash run_e2_heldout.sh cache --output results/e2/held_out/phase1-20261218
bash run_e2_heldout.sh evaluate --output results/e2/held_out/phase1-20261218 --workers 8
~~~

[Cache log](../logs/e2/held_out/7491.out) · [Evaluation log](../logs/e2/held_out/7492.out)

## Held-out results

Both jobs completed with exit code 0. Job 7491 took 3 minutes 34 seconds and job 7492 took 7 minutes 29 seconds. All 4,111 ordered partitions and 67,394 instance records of the semantic control matched its archived test result. Every path retained identical known-type point accuracy of 82.355879% and complete input coverage of 41,110,000 original points. All 79 result artifact checksums independently verified.

| Method | Validation mIoU | Held-out mIoU | Held-out delta vs parent (pp) |
|---|---:|---:|---:|
| parent | 64.418139% | 63.679013% | +0.000000 |
| E2-01 | 64.022378% | 63.380011% | -0.299001 |
| E2-02 | 64.053829% | 63.426682% | -0.252331 |
| E2-03 | 64.048721% | 63.409675% | -0.269338 |
| E2-04 | 35.673100% | 36.557218% | -27.121795 |
| E2-06-S8 | 64.036997% | 63.414857% | -0.264156 |
| E2-06-S16 | 64.054738% | 63.416391% | -0.262621 |
| E2-06-S32 | 64.049256% | 63.420276% | -0.258736 |

The full-member E2-02 result is the highest held-out mIoU among the tested geometry variants, while the frozen semantic parent scored higher. All three member-sampling caps are within 0.012 percentage points of exact E2-02. The test results are descriptive and the remaining experiments must use validation for their settings and comparisons. [Verified handoff](../results/e2/held_out/phase1-20261218/E2_HELDOUT_HANDOFF.json)
