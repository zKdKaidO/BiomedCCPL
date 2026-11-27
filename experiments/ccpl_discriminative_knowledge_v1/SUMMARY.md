# M6: M5 with the Discriminative Medical Knowledge Bank, BTMRI Summary

## Runs

- 15 runs trained and 15 final checkpoints evaluated, with no failures.
- Evaluation used the Gate5 clean VAL set: 1,106 images, manifest `f0ebfa81…`.
- No TEST access and no M0–M5 executions.
- Inference used the plain M3-architecture model; the medical bank was not loaded.

## Medical bank

- **File:** `research/discriminative_medical_bank_v1/SELECTED_KNOWLEDGE.json`, sha256 `085a8ab9efaf42b118aeef42a0081141b956a9bbe845b3102e578de0443d6342`.
- **Size:** 24 name-free descriptions, 6 each for glioma, meningioma, pituitary and normal brain.
- **Construction:** built differential-diagnosis-first (`DIFFERENTIAL_DIAGNOSIS_MATRIX.csv`) from six open-access sources read in this session: Watts 2014, Endotext (Evanson), Radiology Assistant, Bulakbaşı 2019, StatPearls and Radiology Masterclass.
- **Freezing:** the bank was frozen before training. No training accuracy, historical errors, VAL or TEST data were used to build it.
- **Not clinically validated.** See `BANK_REVIEW.md`.
- **Encoding:** M5's rule and encoding unchanged (frozen BiomedCLIP `encode_text`, L2), giving a `[4, 6, 512]` tensor with sha `a1fa16fe…`.

## Audit: PASS, 0 discrepancies across 15 runs

The audit checked:
- 200·K steps per run: 40·K in Stage 1 and 160·K in Stage 2.
- Parameters: 1,788,288 in total, 3,072 in Stage 1 and 1,785,216 in Stage 2.
- Medical losses only in Stage 1, and finite.
- Teacher selection never empty.
- Context frozen at the stage switch.
- Bank fixed throughout.
- No learning-rate restart.
- Initial tensors, augmentation stream and support identical to the sealed M3 **and** M5 records. Only hashes were compared; no metrics were read.
- M6 bank embeddings differ from M5's.

## Accuracy (%)

| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| 1 | 68.44 | 50.99 | 62.84 | 60.76 | 8.91 |
| 2 | 72.51 | 73.33 | 58.50 | 68.11 | 8.34 |
| 4 | 70.34 | 60.04 | 61.12 | 63.83 | 5.66 |
| 8 | 79.75 | 61.93 | 79.02 | 73.57 | 10.08 |
| 16 | 82.19 | 85.17 | 84.90 | 84.09 | 1.65 |
| All 15 | | | | 70.07 | 10.64 |

## Macro-F1 (%)

| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| 1 | 66.60 | 46.88 | 60.75 | 58.07 | 10.13 |
| 2 | 71.73 | 70.42 | 56.33 | 66.16 | 8.54 |
| 4 | 69.18 | 56.32 | 61.27 | 62.26 | 6.49 |
| 8 | 78.71 | 58.57 | 77.81 | 71.70 | 11.38 |
| 16 | 81.76 | 84.63 | 84.83 | 83.74 | 1.72 |
| All 15 | | | | 68.39 | 11.61 |

## Balanced Accuracy (%)

| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| 1 | 67.40 | 51.28 | 62.00 | 60.23 | 8.21 |
| 2 | 71.69 | 72.10 | 57.87 | 67.22 | 8.10 |
| 4 | 69.37 | 59.10 | 60.78 | 63.08 | 5.51 |
| 8 | 79.05 | 60.57 | 78.03 | 72.55 | 10.38 |
| 16 | 81.81 | 84.59 | 84.74 | 83.72 | 1.65 |
| All 15 | | | | 69.36 | 10.62 |

## Mean per-class recall (%, over 3 seeds)

| K | Glioma | Meningioma | Pituitary | Normal |
|---|---:|---:|---:|---:|
| 1 | 71.2 | 37.1 | 62.6 | 69.9 |
| 2 | 48.2 | 56.7 | 78.4 | 85.5 |
| 4 | 69.6 | 38.3 | 62.6 | 81.8 |
| 8 | 72.9 | 44.2 | 80.2 | 92.9 |
| 16 | 80.8 | 75.8 | 86.1 | 92.1 |

Meningioma has the lowest recall at every K except K2. It is most often predicted as glioma.

## Knowledge supervision (Stage 1)

| K | CE | SAR | SCCM | KDSP | Teacher train acc (%) | Kept descriptions (of 6), mean |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.260 | 0.00045 | 0.188 | 0.930 | 48.3 | 5.69 |
| 2 | 1.066 | 0.00059 | 0.190 | 0.912 | 47.5 | 5.68 |
| 4 | 1.209 | 0.00070 | 0.183 | 0.824 | 43.8 | 5.63 |
| 8 | 1.134 | 0.00053 | 0.147 | 0.702 | 41.6 | 5.64 |
| 16 | 1.075 | 0.00069 | 0.151 | 0.642 | 40.6 | 5.61 |

All values are Stage-1 means over 3 seeds × 10 epochs.

**Teacher accuracy.** The label-free MAD-filtered teacher, scored against the support labels for monitoring only, averaged 44.3% over all runs. Chance is 25%. Teacher accuracy fell as K grew, and it stayed below the student's Stage-1 training accuracy.

**Teacher prompt retention.** The minimum was 4 of 6 descriptions in every run. Mean retention per class:

| Class | Mean kept (of 6) |
|---|---:|
| Glioma | 5.54 |
| Meningioma | 5.67 |
| Pituitary | 5.82 |
| Normal | 5.58 |

**Weighted shares of the Stage-1 loss:** SCCM 9–12% and KDSP 21–28%.

Per-epoch histories are in `TRAINING_BEHAVIOR.csv` and `KNOWLEDGE_SUPERVISION.csv`.

## Training collapse cases

The rule is the one used for M5: final-5-epoch mean train CE ≥ 1.0, or at least 90% of VAL predictions in one class. It flags 5 runs:

| Run | Final-5 train CE |
|---|---:|
| K1 seed 1 | 1.18 |
| K1 seed 2 | 1.26 |
| K1 seed 3 | 1.30 |
| K4 seed 1 | 1.27 |
| K8 seed 2 | 1.36 |

All 5 are flagged by the train-CE criterion. None is a prediction collapse: the largest predicted-class share was 59% (K4 seed 2, which is not flagged). K8 seed 2, at 61.9%, sends most pituitary images to normal. All runs are kept.

## Parameters, runtime and memory

- **Parameters:** 1,788,288 adapted.
- **Optimizer steps:** 18,600 in total.
- **Training time:** 1,491 s (24.8 min), about 0.080 s per step.
- **Evaluation time:** 956 s.
- **Peak training memory:** 1,522 MiB allocated, on an NVIDIA GeForce RTX 5060 Ti.

## Limitations

- The bank is supported by literature and self-reviewed, but not clinically validated.
- Plane, sequence and contrast are unknown for each BTMRI 2D slice, so many sellar, dural-tail and corpus-callosum features may not be visible in a given image.
- Variance across 3 seeds is large at K ≤ 8, with an SD of 5.7–10.1 accuracy points.
- No comparison with historical models is made here, as the protocol requires.
