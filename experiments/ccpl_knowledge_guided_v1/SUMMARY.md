# M5 — Knowledge-Guided Two-Stage Learning on BTMRI: Summary

**Runs:** 15 trained and 15 final checkpoints evaluated on the Gate5 clean validation set (1,106 images, manifest `f0ebfa81…`).
- No failures and no TEST access.
- No M0–M4 model was executed and no LLM was called.
- Inference used the plain M3-architecture model; the medical bank was not loaded.

**Medical bank:** `research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json`, sha256 `c254234c…`.
- **Selection:** the accepted, primary-eligible `S_specific` class-specific diagnostic descriptions, used verbatim.
- **Counts:** 6 each for glioma, meningioma, pituitary and normal brain (24 in total), with no exact duplicates.
- **Excluded:** the shared pools (45 entries) were not mixed into the class teachers.
- **Encoding:** frozen BiomedCLIP `encode_text`, L2-normalized. It matches the bank's existing cache (minimum cosine 0.99999988).
- Full details are in `MEDICAL_BANK_MANIFEST.json`.

**Audit:** PASS, with 0 discrepancies across 15 runs. Checks covered:
- the step budget: 40·K Stage-1 steps and 160·K Stage-2 steps (200·K total);
- parameter counts: 1,788,288 in total, 3,072 in Stage 1 and 1,785,216 in Stage 2;
- medical losses present only in Stage 1, and finite;
- teacher selection never empty (at least 4 of 6 descriptions kept);
- context hash at the stage switch equal to the final context hash;
- the bank unchanged throughout;
- the learning-rate schedule not restarted;
- initial tensors, augmentation stream and support identical to M3's sealed records. No M3 metric was read.

## Accuracy (%)

| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| 1 | 63.20 | 54.61 | 70.89 | 62.90 | 8.14 |
| 2 | 71.43 | 69.80 | 63.47 | 68.23 | 4.20 |
| 4 | 62.39 | 69.62 | 67.54 | 66.52 | 3.72 |
| 8 | 79.29 | 77.85 | 81.37 | 79.51 | 1.77 |
| 16 | 79.57 | 85.17 | 84.90 | 83.21 | 3.16 |

Mean over all 15 runs: 72.07. Average within-K SD: 4.20.

## Macro-F1 (%)

| K | Seed 1 | Seed 2 | Seed 3 | Mean | SD |
|---|---:|---:|---:|---:|---:|
| 1 | 56.96 | 49.04 | 66.17 | 57.39 | 8.57 |
| 2 | 71.54 | 64.31 | 61.14 | 65.66 | 5.33 |
| 4 | 62.75 | 65.45 | 63.23 | 63.81 | 1.44 |
| 8 | 78.32 | 75.77 | 80.62 | 78.24 | 2.42 |
| 16 | 79.33 | 84.53 | 84.78 | 82.88 | 3.08 |

Mean over all 15 runs: 69.60. Average within-K SD: 4.17.

## Balanced accuracy (%)

| K | Seed 1 | Seed 2 | Seed 3 | Mean | SD |
|---|---:|---:|---:|---:|---:|
| 1 | 62.62 | 54.03 | 69.26 | 61.97 | 7.64 |
| 2 | 70.90 | 68.09 | 62.55 | 67.18 | 4.25 |
| 4 | 61.78 | 68.20 | 66.28 | 65.42 | 3.29 |
| 8 | 78.66 | 76.74 | 80.64 | 78.68 | 1.95 |
| 16 | 79.10 | 84.54 | 84.73 | 82.79 | 3.20 |

Mean over all 15 runs: 71.21. Average within-K SD: 4.07.

## Training collapses: 2 flagged (K1 seed1, K1 seed3)

A run is flagged when its mean training CE over the final 5 epochs is ≥ 1.0, or when ≥ 90% of its validation predictions fall in one class.

| Run | Final-5-epoch training CE | Validation accuracy | Largest predicted-class share |
|---|---:|---:|---:|
| K1 seed1 | 1.32 | 63.20% | 54% |
| K1 seed3 | 1.25 | 70.89% | 39% |

- Both training CE values are close to chance (ln 4 ≈ 1.386).
- Neither run collapsed on validation predictions.
- K1 averages only 20 batch-size-1 steps per window, so this criterion is noisy at K1.
- Both runs are kept in every statistic.

## Stage-1 knowledge supervision (means over seeds and Stage-1 epochs)

| K | CE | SAR | SCCM | KDSP | Share of loss: 1.0·SCCM | Share of loss: 0.5·KDSP | Descriptions kept (of 6) | SCCM, epoch 1 → 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1.301 | 0.0005 | 0.201 | 0.826 | 12.9% | 24.8% | 5.68 (min 4) | 0.203 → 0.185 |
| 2 | 1.038 | 0.0004 | 0.158 | 0.575 | 12.1% | 20.6% | 5.66 (min 4) | 0.203 → 0.131 |
| 4 | 1.308 | 0.0007 | 0.207 | 0.747 | 12.1% | 19.7% | 5.69 (min 4) | 0.202 → 0.174 |
| 8 | 1.066 | 0.0007 | 0.126 | 0.576 | 9.0% | 20.0% | 5.69 (min 4) | 0.201 → 0.096 |
| 16 | 1.027 | 0.0007 | 0.122 | 0.510 | 8.8% | 18.1% | 5.71 (min 4) | 0.200 → 0.087 |

## Cost

- **Training:** 1,603.0 s in total (0.0862 s per step, 18,600 steps).
- **Evaluation:** 936.8 s in total (about 62 s per checkpoint).
- **Peak GPU memory during training:** 1,521.8 MiB.

## Limitations

- BTMRI only, with 3 seeds.
- The K conditions share the same validation images, so they are not independent replicates.
- The bank has only 6 descriptions per class. Its wording is self-reviewed and not clinically verified.
- MAD filtering on 6 items removes few descriptions (about 0.3 per class on average).
- The SCCM and KDSP coefficients are fixed and untuned, so no ablation separates their effects.
- The collapse criterion is noisy at K1.
- By design, no comparison with earlier variants is made here.
