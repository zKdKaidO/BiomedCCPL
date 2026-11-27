# M4 — Progressive Visual Grounding on BTMRI: Summary

**Runs:** 15 trained and 15 final checkpoints evaluated on the Gate5 clean validation set (1,106 images, manifest `f0ebfa81…`). There were no failures and no TEST access. No M0, M1, M2 or M3 model was executed.

**Audit (`evaluation/raw/analysis_summary.json`):** PASS, with 0 discrepancies across 15 runs. It covers:
- **Budget:** 200·K steps.
- **Parameters:** 1,788,288 adapted parameters (3,072 in Stage 1, 1,785,216 in Stage 2).
- **Stage transitions:** at epochs 1, 11 and 16.
- **Context:** frozen through Stage 2.
- **α_t:** the logged α_t equals the schedule at every step; inference uses α_target.
- **LR schedule:** not restarted.
- **Identity with M3:** same initial tensors, augmentation stream, support and Stage-1 context, checked against M3's sealed records. No M3 metric was read.

## Accuracy (%)

| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| 1 | 54.79 | 61.03 | 38.25 | 51.36 | 11.77 |
| 2 | 71.07 | 77.85 | 56.87 | 68.60 | 10.70 |
| 4 | 71.43 | 68.54 | 65.73 | 68.57 | 2.85 |
| 8 | 77.58 | 75.23 | 74.50 | 75.77 | 1.61 |
| 16 | 83.91 | 84.54 | 84.36 | 84.27 | 0.33 |

- **Mean over all 15 runs:** 69.71.
- **Average within-K SD:** 5.45.

## Macro-F1 (%)

| K | Seed 1 | Seed 2 | Seed 3 | Mean | SD |
|---|---:|---:|---:|---:|---:|
| 1 | 46.27 | 56.54 | 39.46 | 47.42 | 8.60 |
| 2 | 70.33 | 77.38 | 56.41 | 68.04 | 10.67 |
| 4 | 70.19 | 68.22 | 64.89 | 67.77 | 2.68 |
| 8 | 76.51 | 73.71 | 72.36 | 74.19 | 2.12 |
| 16 | 83.66 | 84.37 | 84.24 | 84.09 | 0.37 |

- **Mean over all 15 runs:** 68.30.
- **Average within-K SD:** 4.89.

## Balanced accuracy (%)

| K | Seed 1 | Seed 2 | Seed 3 | Mean | SD |
|---|---:|---:|---:|---:|---:|
| 1 | 53.87 | 59.94 | 38.87 | 50.89 | 10.85 |
| 2 | 70.02 | 77.36 | 56.55 | 67.97 | 10.55 |
| 4 | 70.35 | 67.51 | 65.48 | 67.78 | 2.45 |
| 8 | 76.94 | 74.08 | 73.44 | 74.82 | 1.86 |
| 16 | 83.64 | 84.27 | 84.17 | 84.03 | 0.34 |

- **Mean over all 15 runs:** 69.10.
- **Average within-K SD:** 5.21.

## Training collapses: 0

A run counts as collapsed if its mean training CE over the final 5 epochs is ≥ 1.0, or if ≥ 90% of its validation predictions fall in one class.

K1 seed3 scores only 38.25% on validation, but it does not meet either criterion: its final training CE is 0.46 and at most 48% of its predictions fall in one class. It is a poorly generalizing run, not a training collapse. It is kept in every statistic.

## Training CE by epoch, epochs 9–17 (mean over seeds)

Epochs 9–10 are Stage 1. Epochs 11–15 are the ramp (Stage 2A). Epochs 16–17 have α fixed (Stage 2B).

| K | ep9 | ep10 | ep11 | ep12 | ep13 | ep14 | ep15 | ep16 | ep17 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.457 | 0.415 | 1.218 | 0.408 | 0.807 | 0.451 | 0.963 | 0.856 | 0.814 |
| 2 | 0.956 | 0.657 | 0.920 | 0.911 | 0.681 | 0.752 | 0.842 | 0.791 | 0.573 |
| 4 | 0.887 | 0.793 | 0.627 | 0.748 | 0.983 | 1.021 | 1.027 | 1.158 | 0.996 |
| 8 | 0.873 | 0.761 | 0.890 | 0.740 | 0.830 | 0.842 | 0.973 | 1.039 | 0.905 |
| 16 | 0.930 | 0.789 | 0.825 | 0.886 | 0.736 | 0.844 | 0.802 | 0.841 | 0.801 |

Batch size is 1, so each epoch averages only 4K steps; K1 values are noisy.

## α_t at the first and last step of each ramp epoch

| K (α_target) | ep11 | ep12 | ep13 | ep14 | ep15 |
|---|---|---|---|---|---|
| 1 (0.2) | 0.960→0.840 | 0.800→0.680 | 0.640→0.520 | 0.480→0.360 | 0.320→0.200 |
| 2 (0.4) | 0.985→0.880 | 0.865→0.760 | 0.745→0.640 | 0.625→0.520 | 0.505→0.400 |
| 4 (0.1) | 0.98875→0.820 | 0.80875→0.640 | 0.62875→0.460 | 0.44875→0.280 | 0.26875→0.100 |
| 8 (0.2) | 0.995→0.840 | 0.835→0.680 | 0.675→0.520 | 0.515→0.360 | 0.355→0.200 |
| 16 (0.3) | 0.9978→0.860 | 0.8578→0.720 | 0.7178→0.580 | 0.5778→0.440 | 0.4378→0.300 |

α_t equals α_target exactly at the last ramp step and stays there for epochs 16–50.

## Cost

- **Training time:** 1,591.6 s in total (0.0856 s per optimizer step; 18,600 steps).
- **Evaluation time:** 952.5 s in total, about 63 s per checkpoint of pure GPU inference. The time per checkpoint is dominated by the per-sample text–visual grounding forward pass.
- **Peak GPU memory during training:** 1,521.7 MiB.

**Limitations:**
- BTMRI only, with 3 seeds.
- The K conditions share the same validation images, so they are not independent replicates.
- The low-K variance is high (K1 SD 11.8 pp).
- Epoch-level training CE at batch size 1 is noisy.
- No comparison with earlier variants is made here, by design.
