# M8 — Global-Anchored Visual Grounding (GAVG) — BTMRI results

Generated 2026-11-27T03:25:42.410805+00:00 from M8 outputs only. 15/15 trained, 15/15 evaluated once on the audited clean VAL (n=1106, manifest `f0ebfa81ab182dc6…`). Historical model executions: **0**. TEST access: none.

Primary classifier: **Combined** `s_F = s_G + 0.5·(s_V − s_G)`. Global and VGAP are internal diagnostics of the same M8 checkpoint/forward.

## Accuracy (%)

| Path | K | seed 1 | seed 2 | seed 3 | mean | sample SD | worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| combined (primary) | 1 | 63.92 | 60.58 | 61.39 | **61.97** | 1.74 | 60.58 |
| combined (primary) | 2 | 63.92 | 74.68 | 60.22 | **66.27** | 7.51 | 60.22 |
| combined (primary) | 4 | 72.51 | 68.54 | 68.54 | **69.86** | 2.30 | 68.54 |
| combined (primary) | 8 | 78.12 | 77.67 | 76.40 | **77.40** | 0.89 | 76.40 |
| combined (primary) | 16 | 80.92 | 80.11 | 85.17 | **82.07** | 2.72 | 80.11 |
| global | 1 | 63.65 | 58.14 | 59.22 | **60.34** | 2.92 | 58.14 |
| global | 2 | 63.29 | 74.05 | 64.10 | **67.15** | 5.99 | 63.29 |
| global | 4 | 71.43 | 64.83 | 71.97 | **69.41** | 3.98 | 64.83 |
| global | 8 | 76.49 | 70.25 | 73.78 | **73.51** | 3.13 | 70.25 |
| global | 16 | 75.95 | 65.55 | 76.76 | **72.75** | 6.25 | 65.55 |
| vgap | 1 | 64.56 | 63.65 | 57.96 | **62.06** | 3.58 | 57.96 |
| vgap | 2 | 61.39 | 66.91 | 44.58 | **57.63** | 11.63 | 44.58 |
| vgap | 4 | 59.95 | 54.88 | 49.01 | **54.61** | 5.48 | 49.01 |
| vgap | 8 | 72.24 | 73.78 | 76.04 | **74.02** | 1.91 | 72.24 |
| vgap | 16 | 76.76 | 78.12 | 79.29 | **78.06** | 1.27 | 76.76 |

## Macro-F1 (%)

| Path | K | seed 1 | seed 2 | seed 3 | mean | sample SD | worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| combined (primary) | 1 | 63.40 | 55.42 | 60.79 | **59.87** | 4.07 | 55.42 |
| combined (primary) | 2 | 59.94 | 73.67 | 57.79 | **63.80** | 8.62 | 57.79 |
| combined (primary) | 4 | 70.45 | 62.77 | 66.13 | **66.45** | 3.85 | 62.77 |
| combined (primary) | 8 | 77.83 | 74.86 | 74.84 | **75.84** | 1.72 | 74.84 |
| combined (primary) | 16 | 80.66 | 79.92 | 85.07 | **81.89** | 2.78 | 79.92 |
| global | 1 | 63.31 | 54.26 | 55.35 | **57.64** | 4.94 | 54.26 |
| global | 2 | 57.20 | 73.51 | 58.28 | **63.00** | 9.12 | 57.20 |
| global | 4 | 69.01 | 62.55 | 70.15 | **67.24** | 4.10 | 62.55 |
| global | 8 | 76.36 | 68.82 | 70.85 | **72.01** | 3.90 | 68.82 |
| global | 16 | 75.72 | 61.37 | 76.16 | **71.08** | 8.42 | 61.37 |
| vgap | 1 | 60.33 | 55.93 | 59.46 | **58.57** | 2.33 | 55.93 |
| vgap | 2 | 58.93 | 63.52 | 41.93 | **54.79** | 11.38 | 41.93 |
| vgap | 4 | 57.87 | 48.58 | 47.48 | **51.31** | 5.71 | 47.48 |
| vgap | 8 | 71.75 | 68.95 | 74.60 | **71.77** | 2.83 | 68.95 |
| vgap | 16 | 76.77 | 78.22 | 79.38 | **78.12** | 1.31 | 76.77 |

## Balanced Accuracy (%)

| Path | K | seed 1 | seed 2 | seed 3 | mean | sample SD | worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| combined (primary) | 1 | 62.89 | 59.49 | 60.41 | **60.93** | 1.75 | 59.49 |
| combined (primary) | 2 | 62.61 | 73.90 | 59.18 | **65.23** | 7.70 | 59.18 |
| combined (primary) | 4 | 71.42 | 67.03 | 67.45 | **68.63** | 2.42 | 67.03 |
| combined (primary) | 8 | 77.76 | 76.62 | 75.21 | **76.53** | 1.28 | 75.21 |
| combined (primary) | 16 | 80.64 | 79.74 | 85.03 | **81.80** | 2.83 | 79.74 |
| global | 1 | 62.62 | 57.12 | 57.91 | **59.22** | 2.97 | 57.12 |
| global | 2 | 62.02 | 73.34 | 62.19 | **65.85** | 6.49 | 62.02 |
| global | 4 | 70.31 | 63.60 | 70.94 | **68.28** | 4.07 | 63.60 |
| global | 8 | 76.20 | 69.04 | 72.35 | **72.53** | 3.58 | 69.04 |
| global | 16 | 75.80 | 64.17 | 76.15 | **72.04** | 6.81 | 64.17 |
| vgap | 1 | 63.16 | 62.44 | 57.46 | **61.02** | 3.10 | 57.46 |
| vgap | 2 | 59.86 | 65.83 | 44.94 | **56.88** | 10.76 | 44.94 |
| vgap | 4 | 59.20 | 54.16 | 48.94 | **54.10** | 5.13 | 48.94 |
| vgap | 8 | 71.77 | 72.57 | 75.19 | **73.18** | 1.79 | 71.77 |
| vgap | 16 | 76.56 | 77.91 | 79.40 | **77.96** | 1.42 | 76.56 |

## Stability (accuracy)

| Path | mean of 15 | avg per-K SD | worst run | K1→K2 | K2→K4 | K4→K8 | K8→K16 | monotone |
|---|---:|---:|---|---:|---:|---:|---:|---|
| combined | 71.51 | 3.03 | BTMRI.K2.seed3.M8 (60.22) | 4.31 | 3.59 | 7.53 | 4.67 | True |
| global | 68.63 | 4.45 | BTMRI.K1.seed2.M8 (58.14) | 6.81 | 2.26 | 4.10 | -0.75 | False |
| vgap | 65.27 | 4.77 | BTMRI.K2.seed3.M8 (44.58) | -4.43 | -3.01 | 19.41 | 4.04 | False |

## Complementarity (counts of 1106 VAL images, mean over 3 seeds)

| K | G✓V✓ | G✓V✗ | G✗V✓ | G✗V✗ | G✓ kept by F | G✓ lost by F | G✗ repaired by F | net gain (pp) | oracle G∨V |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 548.7 | 118.7 | 137.7 | 301.0 | 643.0 | 24.3 | 42.3 | 1.63 | 72.78 |
| 2 | 499.0 | 243.7 | 138.3 | 225.0 | 658.3 | 84.3 | 74.7 | -0.87 | 79.66 |
| 4 | 479.0 | 288.7 | 125.0 | 213.3 | 692.3 | 75.3 | 80.3 | 0.45 | 80.71 |
| 8 | 677.3 | 135.7 | 141.3 | 151.7 | 754.0 | 59.0 | 102.0 | 3.89 | 86.29 |
| 16 | 689.0 | 115.7 | 174.3 | 127.0 | 743.7 | 61.0 | 164.0 | 9.31 | 88.52 |

Per-seed and per-class counts: `COMPLEMENTARITY_ANALYSIS.csv`, `CLASS_LEVEL_COMPLEMENTARITY.csv`.

## VAL logit margins (median top1−top2; mean inter-class SD), mean over seeds

| K | combined margin | global margin | VGAP margin | combined SD | global SD | VGAP SD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.96 | 1.46 | 0.47 | 1.95 | 3.13 | 0.82 |
| 2 | 1.11 | 1.56 | 1.10 | 2.15 | 2.61 | 1.88 |
| 4 | 1.51 | 1.67 | 0.92 | 2.06 | 2.95 | 1.57 |
| 8 | 2.12 | 1.65 | 2.11 | 2.62 | 2.81 | 2.67 |
| 16 | 2.55 | 1.16 | 3.57 | 3.42 | 2.26 | 4.83 |

## Failure / collapse flags (thresholds fixed in protocol)

| run | path | late CE | collapse (max share) | low recall | compression (median margin / SD ratio) |
|---|---|---|---|---|---|
| BTMRI.K1.seed1.M8 | vgap | — | 0.38 | YES meningioma tumor (min 0.18) | YES 0.06 / 0.03 |
| BTMRI.K1.seed2.M8 | combined | — | 0.55 | YES meningioma tumor (min 0.08) | 0.81 / 0.60 |
| BTMRI.K1.seed2.M8 | global | — | 0.50 | YES meningioma tumor (min 0.14) | 1.12 / 1.00 |
| BTMRI.K1.seed2.M8 | vgap | — | 0.55 | YES meningioma tumor (min 0.00) | YES 0.42 / 0.21 |
| BTMRI.K1.seed3.M8 | combined | — | 0.38 | YES meningioma tumor (min 0.27) | 1.26 / 0.78 |
| BTMRI.K1.seed3.M8 | global | — | 0.46 | YES meningioma tumor (min 0.08) | 1.70 / 1.00 |
| BTMRI.K2.seed1.M8 | combined | YES 0.731 | 0.35 | YES glioma tumor (min 0.16) | 0.58 / 0.67 |
| BTMRI.K2.seed1.M8 | global | — | 0.39 | YES glioma tumor (min 0.06) | 0.99 / 1.00 |
| BTMRI.K2.seed1.M8 | vgap | — | 0.32 | YES meningioma tumor (min 0.22) | YES 0.25 / 0.38 |
| BTMRI.K2.seed2.M8 | vgap | — | 0.51 | YES meningioma tumor (min 0.16) | 1.24 / 0.64 |
| BTMRI.K2.seed3.M8 | combined | — | 0.38 | YES glioma tumor (min 0.21) | 1.53 / 0.90 |
| BTMRI.K2.seed3.M8 | global | — | 0.43 | YES meningioma tumor (min 0.14) | 2.31 / 1.00 |
| BTMRI.K2.seed3.M8 | vgap | — | 0.51 | YES glioma tumor;normal brain (min 0.03) | 1.82 / 0.99 |
| BTMRI.K4.seed1.M8 | combined | YES 0.707 | 0.38 | — | 0.86 / 0.53 |
| BTMRI.K4.seed1.M8 | global | — | 0.38 | YES meningioma tumor (min 0.29) | 1.59 / 1.00 |
| BTMRI.K4.seed1.M8 | vgap | — | 0.48 | — | YES 0.16 / 0.08 |
| BTMRI.K4.seed2.M8 | combined | — | 0.40 | YES meningioma tumor (min 0.12) | 1.60 / 0.66 |
| BTMRI.K4.seed2.M8 | vgap | — | 0.62 | YES meningioma tumor (min 0.00) | 0.94 / 0.40 |
| BTMRI.K4.seed3.M8 | vgap | — | 0.42 | YES meningioma tumor (min 0.25) | 1.65 / 1.32 |
| BTMRI.K8.seed2.M8 | vgap | — | 0.41 | YES meningioma tumor (min 0.18) | 2.55 / 0.74 |
| BTMRI.K16.seed2.M8 | global | — | 0.36 | YES glioma tumor (min 0.23) | 1.30 / 1.00 |

## Execution, parameters, runtime

* Stage-1 route: independent two-stage training for 15/15 conditions (exact epoch-11 RNG state not recoverable; see `STAGE1_REUSE_AUDIT.json`).
* Executed optimizer steps: Stage 1 = 3,720, Stage 2 = 14,880, total = 18,600; reused = 0.
* Stage-1 context bit-identical to the saved Stage-1 protocol record in 15/15 conditions (integrity check).
* Trainable: Stage 1 = 3,072; Stage 2 = 1,785,216; total unique adapted = 1,788,288; additional parameters = 0.
* Training time total 25.7 min; peak training GPU allocation 1522 MiB; evaluation total 999 s.
* Amendment A1: `BTMRI.K8.seed2.M8` attempt 1 stopped after 40 Stage-1 steps on a Windows file-lock error while writing `STATUS.json` (bookkeeping, not training). Those steps were discarded; attempt 2 retrained from the original initialisation (1,600 steps). Steps actually executed including the discarded attempt: 18,640.

