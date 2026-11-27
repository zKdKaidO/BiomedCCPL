# M9 — Class-Balanced Complementary Learning (CBCL) — BTMRI results

Generated 2026-11-27T08:42:08.573597+00:00 from M9 outputs only. 15/15 trained, 15/15 evaluated once on the audited clean VAL (n=1106, manifest `f0ebfa81ab182dc6…`). Historical model executions: **0**. TEST access: none.

Primary classifier: **Combined** `s_F = 0.5·s_G + 0.5·s_V` (M8 inference, unchanged). Training change: Stage-2 class-balanced groups (one image per class) with gradient accumulation, one SGD update per group. This changes gradient aggregation, sample ordering and the frequency of momentum / weight-decay application together; no effect can be attributed exclusively to class balancing.

## Accuracy (%)

| Path | K | seed 1 | seed 2 | seed 3 | mean | sample SD | worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| combined (primary) | 1 | 65.10 | 61.30 | 60.22 | **62.21** | 2.56 | 60.22 |
| combined (primary) | 2 | 63.11 | 75.32 | 63.47 | **67.30** | 6.95 | 63.11 |
| combined (primary) | 4 | 72.78 | 65.10 | 79.39 | **72.42** | 7.15 | 65.10 |
| combined (primary) | 8 | 79.48 | 71.52 | 78.75 | **76.58** | 4.40 | 71.52 |
| combined (primary) | 16 | 73.60 | 81.92 | 83.36 | **79.63** | 5.27 | 73.60 |
| global | 1 | 63.65 | 58.14 | 59.22 | **60.34** | 2.92 | 58.14 |
| global | 2 | 63.29 | 74.05 | 64.10 | **67.15** | 5.99 | 63.29 |
| global | 4 | 71.43 | 64.83 | 71.97 | **69.41** | 3.98 | 64.83 |
| global | 8 | 76.49 | 70.25 | 73.78 | **73.51** | 3.13 | 70.25 |
| global | 16 | 75.95 | 65.55 | 76.76 | **72.75** | 6.25 | 65.55 |
| vgap | 1 | 66.73 | 60.13 | 58.41 | **61.75** | 4.39 | 58.41 |
| vgap | 2 | 62.48 | 71.16 | 43.31 | **58.98** | 14.25 | 43.31 |
| vgap | 4 | 61.30 | 64.10 | 69.98 | **65.13** | 4.43 | 61.30 |
| vgap | 8 | 77.31 | 73.96 | 68.99 | **73.42** | 4.19 | 68.99 |
| vgap | 16 | 61.03 | 75.86 | 78.93 | **71.94** | 9.57 | 61.03 |

## Macro-F1 (%)

| Path | K | seed 1 | seed 2 | seed 3 | mean | sample SD | worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| combined (primary) | 1 | 64.04 | 57.94 | 57.17 | **59.72** | 3.77 | 57.17 |
| combined (primary) | 2 | 57.65 | 74.13 | 60.66 | **64.15** | 8.77 | 57.65 |
| combined (primary) | 4 | 70.81 | 60.47 | 78.47 | **69.92** | 9.03 | 60.47 |
| combined (primary) | 8 | 79.20 | 69.55 | 77.64 | **75.46** | 5.18 | 69.55 |
| combined (primary) | 16 | 73.21 | 80.95 | 83.05 | **79.07** | 5.18 | 73.21 |
| global | 1 | 63.31 | 54.26 | 55.35 | **57.64** | 4.94 | 54.26 |
| global | 2 | 57.20 | 73.51 | 58.28 | **63.00** | 9.12 | 57.20 |
| global | 4 | 69.01 | 62.55 | 70.15 | **67.24** | 4.10 | 62.55 |
| global | 8 | 76.36 | 68.82 | 70.85 | **72.01** | 3.90 | 68.82 |
| global | 16 | 75.72 | 61.37 | 76.16 | **71.08** | 8.42 | 61.37 |
| vgap | 1 | 63.59 | 52.39 | 57.59 | **57.86** | 5.61 | 52.39 |
| vgap | 2 | 60.78 | 66.52 | 36.47 | **54.59** | 15.95 | 36.47 |
| vgap | 4 | 52.20 | 55.78 | 67.34 | **58.44** | 7.91 | 52.20 |
| vgap | 8 | 76.48 | 69.95 | 68.72 | **71.72** | 4.17 | 68.72 |
| vgap | 16 | 60.64 | 75.43 | 79.14 | **71.74** | 9.79 | 60.64 |

## Balanced Accuracy (%)

| Path | K | seed 1 | seed 2 | seed 3 | mean | sample SD | worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| combined (primary) | 1 | 64.07 | 60.19 | 58.93 | **61.06** | 2.68 | 58.93 |
| combined (primary) | 2 | 61.85 | 74.39 | 61.91 | **66.05** | 7.22 | 61.85 |
| combined (primary) | 4 | 71.63 | 63.58 | 78.61 | **71.27** | 7.52 | 63.58 |
| combined (primary) | 8 | 79.08 | 70.11 | 77.92 | **75.70** | 4.88 | 70.11 |
| combined (primary) | 16 | 73.57 | 81.14 | 82.95 | **79.22** | 4.98 | 73.57 |
| global | 1 | 62.62 | 57.12 | 57.91 | **59.22** | 2.97 | 57.12 |
| global | 2 | 62.02 | 73.34 | 62.19 | **65.85** | 6.49 | 62.02 |
| global | 4 | 70.31 | 63.60 | 70.94 | **68.28** | 4.07 | 63.60 |
| global | 8 | 76.20 | 69.04 | 72.35 | **72.53** | 3.58 | 69.04 |
| global | 16 | 75.80 | 64.17 | 76.15 | **72.04** | 6.81 | 64.17 |
| vgap | 1 | 65.66 | 57.92 | 57.49 | **60.35** | 4.60 | 57.49 |
| vgap | 2 | 61.19 | 69.54 | 43.20 | **57.98** | 13.46 | 43.20 |
| vgap | 4 | 59.64 | 62.65 | 69.09 | **63.79** | 4.83 | 59.64 |
| vgap | 8 | 76.64 | 72.44 | 69.17 | **72.75** | 3.75 | 69.17 |
| vgap | 16 | 61.66 | 75.34 | 78.88 | **71.96** | 9.09 | 61.66 |

## Stability

| Path | mean Acc (15) | mean Macro-F1 | mean BAcc | avg per-K SD | worst run | K1→K2 | K2→K4 | K4→K8 | K8→K16 | monotone |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| combined | 71.63 | 69.66 | 70.66 | 5.27 | BTMRI.K1.seed3.M9 (60.22) | 5.09 | 5.12 | 4.16 | 3.04 | True |
| global | 68.63 | 66.19 | 67.58 | 4.45 | BTMRI.K1.seed2.M9 (58.14) | 6.81 | 2.26 | 4.10 | -0.75 | False |
| vgap | 66.24 | 62.87 | 65.37 | 7.37 | BTMRI.K2.seed3.M9 (43.31) | -2.77 | 6.15 | 8.29 | -1.48 | False |

## Complementarity (mean over 3 seeds; counts of 1106 VAL images)

| K | G✓F✓ | G✓F✗ | G✗F✓ | G✗F✗ | G✓V✓ | G✗V✗ | G✗V✗ but F✓ | R_keep | R_repair | G (pp) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 655.3 | 12.0 | 32.7 | 406.0 | 561.3 | 317.0 | 4.0 | 0.982 | 0.074 | 1.87 |
| 2 | 701.3 | 41.3 | 43.0 | 320.3 | 549.7 | 260.7 | 5.3 | 0.944 | 0.123 | 0.15 |
| 4 | 730.7 | 37.0 | 70.3 | 268.0 | 564.0 | 182.0 | 6.0 | 0.951 | 0.216 | 3.01 |
| 8 | 777.3 | 35.7 | 69.7 | 223.3 | 689.3 | 170.3 | 1.3 | 0.956 | 0.240 | 3.07 |
| 16 | 728.7 | 76.0 | 152.0 | 149.3 | 621.7 | 127.3 | 3.7 | 0.906 | 0.486 | 6.87 |
| all | 718.7 | 40.4 | 73.5 | 273.4 | 597.2 | 211.5 | 4.1 | 0.948 | 0.228 | 3.00 |

## Per-class VAL recall, combined path (mean over seeds)

| K | glioma | meningioma | pituitary | normal |
|---:|---:|---:|---:|---:|
| 1 | 0.741 | 0.195 | 0.686 | 0.820 |
| 2 | 0.393 | 0.510 | 0.859 | 0.881 |
| 4 | 0.735 | 0.374 | 0.828 | 0.915 |
| 8 | 0.729 | 0.529 | 0.866 | 0.905 |
| 16 | 0.847 | 0.644 | 0.775 | 0.902 |

## Descriptive train–validation gap (final 5 epochs, augmented training images; not proof of overfitting)

| K | train CE (combined) | train Acc combined | VAL Acc combined | gap (pp) | gap global (pp) | gap VGAP (pp) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.550 | 85.00 | 62.21 | 22.79 | 23.00 | 4.91 |
| 2 | 0.487 | 88.33 | 67.30 | 21.03 | 17.02 | 6.02 |
| 4 | 0.635 | 80.00 | 72.42 | 7.58 | 8.09 | -0.55 |
| 8 | 0.471 | 83.12 | 76.58 | 6.54 | 8.37 | 0.33 |
| 16 | 0.432 | 82.08 | 79.63 | 2.46 | -0.67 | 8.16 |

## Optimisation statistics (Stage 2, accumulated PL+attention gradient norm; mean over seeds)

| K | updates/run | mean | median | max | nonfinite | zero |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 40 | 0.9267 | 0.8175 | 2.1073 | 0 | 0 |
| 2 | 80 | 1.1639 | 1.0146 | 4.9045 | 0 | 0 |
| 4 | 160 | 2.2967 | 1.3829 | 43.7132 | 0 | 0 |
| 8 | 320 | 2.6864 | 1.9202 | 31.4446 | 0 | 0 |
| 16 | 640 | 4.0047 | 2.9745 | 111.6253 | 0 | 0 |

## VAL logit margins (median top1−top2) and inter-class SD, mean over seeds

| K | combined margin | global margin | VGAP margin | combined SD | global SD | VGAP SD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.89 | 1.46 | 0.34 | 1.87 | 3.13 | 0.64 |
| 2 | 1.01 | 1.56 | 0.64 | 1.83 | 2.61 | 1.20 |
| 4 | 1.21 | 1.67 | 0.57 | 1.73 | 2.95 | 0.67 |
| 8 | 1.42 | 1.65 | 1.30 | 2.12 | 2.81 | 1.60 |
| 16 | 1.73 | 1.16 | 2.00 | 2.58 | 2.26 | 3.15 |

## Failure / collapse flags (M8 definitions)

| run | path | late CE | collapse (max share) | low recall | compression (median margin / SD ratio) |
|---|---|---|---|---|---|
| BTMRI.K1.seed1.M9 | combined | — | 0.35 | YES meningioma tumor (min 0.29) | 0.99 / 0.59 |
| BTMRI.K1.seed1.M9 | vgap | — | 0.41 | YES meningioma tumor (min 0.19) | YES 0.41 / 0.19 |
| BTMRI.K1.seed2.M9 | combined | YES 0.760 | 0.46 | YES meningioma tumor (min 0.16) | 0.66 / 0.59 |
| BTMRI.K1.seed2.M9 | global | — | 0.50 | YES meningioma tumor (min 0.14) | 1.12 / 1.00 |
| BTMRI.K1.seed2.M9 | vgap | — | 0.55 | YES meningioma tumor (min 0.04) | YES 0.29 / 0.19 |
| BTMRI.K1.seed3.M9 | combined | — | 0.42 | YES meningioma tumor (min 0.13) | 1.01 / 0.62 |
| BTMRI.K1.seed3.M9 | global | — | 0.46 | YES meningioma tumor (min 0.08) | 1.70 / 1.00 |
| BTMRI.K1.seed3.M9 | vgap | — | 0.34 | — | YES 0.32 / 0.24 |
| BTMRI.K2.seed1.M9 | combined | YES 0.754 | 0.39 | YES glioma tumor (min 0.08) | 0.64 / 0.68 |
| BTMRI.K2.seed1.M9 | global | — | 0.39 | YES glioma tumor (min 0.06) | 0.99 / 1.00 |
| BTMRI.K2.seed1.M9 | vgap | — | 0.33 | YES glioma tumor (min 0.26) | YES 0.28 / 0.37 |
| BTMRI.K2.seed2.M9 | vgap | — | 0.32 | YES meningioma tumor (min 0.21) | 0.84 / 0.39 |
| BTMRI.K2.seed3.M9 | global | — | 0.43 | YES meningioma tumor (min 0.14) | 2.31 / 1.00 |
| BTMRI.K2.seed3.M9 | vgap | — | 0.43 | YES glioma tumor;normal brain (min 0.01) | 0.79 / 0.59 |
| BTMRI.K4.seed1.M9 | combined | YES 0.745 | 0.33 | — | 0.88 / 0.53 |
| BTMRI.K4.seed1.M9 | global | — | 0.38 | YES meningioma tumor (min 0.29) | 1.59 / 1.00 |
| BTMRI.K4.seed1.M9 | vgap | — | 0.38 | YES glioma tumor (min 0.02) | YES 0.21 / 0.08 |
| BTMRI.K4.seed2.M9 | combined | — | 0.34 | YES meningioma tumor (min 0.16) | 1.22 / 0.58 |
| BTMRI.K4.seed2.M9 | vgap | — | 0.49 | YES meningioma tumor (min 0.00) | YES 0.48 / 0.19 |
| BTMRI.K8.seed2.M9 | vgap | — | 0.34 | YES meningioma tumor (min 0.24) | 1.20 / 0.47 |
| BTMRI.K16.seed2.M9 | global | — | 0.36 | YES glioma tumor (min 0.23) | 1.30 / 1.00 |

## Execution, parameters, runtime

* Stage-1 route: independent two-stage training for 15/15 (M8 resume states deleted; exact epoch-11 state unavailable).
* Stage-1 context bit-identical to the saved M8 Stage-1 record in 15/15 conditions (integrity check).
* Image presentations: Stage 1 = 3,720, Stage 2 = 14,880, total = 18,600. Optimizer updates: Stage 1 = 3,720, Stage 2 = 3,720 (−75% vs per-image), total = 7,440. Reused = 0.
* Trainable: Stage 1 = 3,072; Stage 2 = 1,785,216; total unique = 1,788,288; additional = 0.
* Training time total 29.7 min; peak training GPU allocation 1522 MiB; evaluation total 948 s. The GPU was shared with other processes during this experiment, so wall-clock times are inflated relative to an idle GPU.
* Amendments: 1; A1: User-requested pause to free the shared GPU: runner (pid 24764) stopped by the operator during BTMRI.K2.seed2.M9 attempt 1, immediately after the epoch-25 resume state was saved; not a model/training failure, not accuracy-driven.

