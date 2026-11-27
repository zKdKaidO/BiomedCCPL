# Final Evaluation Report: Parameter-Efficient BiomedCCPL Pilot (BTMRI)

**Status: COMPLETE.** No new training, no optimizer steps, no TEST access. All results come from BTMRI only, on the audited Gate5 clean validation split (n = 1,106, evaluation-manifest sha `f0ebfa81…55be6`). The final checkpoints were used, with no checkpoint selection.

## 1. Validation of the 45 completed training runs

`VALIDATION_REPORT.json` status: **PASS: 45/45 runs validated, 0 discrepancies.**

| Check (each one applied to every run or condition) | Result |
|---|---|
| COMPLETE.json seal; dataset / K / seed / variant equal RUN_QUEUE and checkpoint metadata | 45/45 |
| Optimizer steps = 200·K (COMPLETE.json, plus per-step log 1…200·K without gaps) | 45/45 |
| All logged training losses finite (CE, SAR, total) | 45/45 |
| Checkpoint file sha256 and tensor digest match COMPLETE.json; tensors finite | 45/45 |
| Adaptable parameter count (M1 7,692,288, M2/M3 1,788,288), recomputed from checkpoint shapes | 45/45 |
| Frozen backbone: pinned BiomedCLIP revision `9f341de…`, weights `52cc993c…`, fingerprint `d3d19e00…`. Identical in every run and checked after training | 45/45 |
| Support manifest sha equals the audited support and the BASELINE_REFERENCE pair | 45/45 |
| Data/augmentation stream hash identical for M1, M2 and M3 within each (K, seed) | 15/15 |
| M2 and M3 have identical initial tensors | 15/15 |
| M1 initial tensors equal the historical M0 initial tensors (same seed) | 15/15 |
| M1, M2 and M3 have identical per-step LR sequences | 15/15 |

**M3 stage checks (15/15 pass):**
- **Stage 1 budget:** Stage 1 consumed exactly 40·K steps, which is 20% of the budget, ending at the epoch-10/11 boundary.
- **Stage 1 entry:** Stage 1 begins at step 0 with 3,072 trainable parameters and grounding disabled.
- **Stage 2 entry:** Stage 2 begins with 1,785,216 trainable parameters and grounding enabled. Every logged step carries the correct stage label.
- **Context during the stages:** The context changed during Stage 1, since its digest at the transition differs from initialization. It was then bit-exactly frozen through Stage 2: its final digest equals the digest at the transition.
- **Stage 2 updates:**
  - Every prototype-learner tensor differs from its initial value.
  - All 12 bottleneck-attention biases are non-zero. They were initialized to exactly zero, so this shows they were updated.
- **LR schedule:** The schedule was not restarted. M3's per-step LR sequence is identical to M2's, and the first Stage-2 LR is the epoch-11 cosine value, not the 1e-5 warm-up.
- **Not snapshotted:** The grounding tensors were not saved at the transition. The claim that only the context changed during Stage 1 therefore rests on three things:
  - the recorded trainable count of 3,072;
  - the `requires_grad` masks, together with SGD skipping parameters whose `grad` is None;
  - preflight check 5, which observed the update mask directly.

## 2. Evaluation protocol

- **Preprocessing:** One deterministic test transform for every variant and every K: resize the shorter side to 224, then center crop to 224, then normalize with CLIP mean/std, using bicubic interpolation and batch size 16. The class map is identical everywhere: 0 glioma, 1 meningioma, 2 pituitary, 3 normal. No classifier was fit or calibrated, and predictions are the argmax of the logits.
- **Spot check:** Batch and order invariance was checked for each variant on K1 seed1 by re-running in reversed order at batch size 8. The maximum logit difference was ≤1.2e-5 and no prediction changed.
- **Saved outputs:** Each run in `predictions/` stores logits, predicted labels, ground truth, image IDs and the manifest hash.
- **Historical M0 (11 matched conditions):**
  - **Re-evaluated (8):** K1 seeds 1–3, K2 seeds 1–3, K4 seeds 1–2. These are inference-only parity checks of the existing checkpoints. Each reproduced the stored Gate5 predictions with **0 prediction mismatches** and a maximum logit difference ≤1.2e-5. This confirms that this evaluation pipeline is identical to Gate5's.
  - **Reused (3):** K4 seed3, K8 seed1, K16 seed1. These use the stored Gate5 `validation-predictions.json` after provenance checks:
    - sealed `metrics.json`;
    - the same split and the same support sha;
    - the checkpoint sha re-hashed and matched;
    - the same image IDs, order and labels;
    - the stored metrics reproduced exactly from the predictions;
    - Gate5 batch invariance recorded as PASS.
  - **Why only 8 were re-evaluated:** The re-evaluation was stopped on your instruction. The in-memory summary was then rebuilt from the saved files by `code/rebuild_summary.py`, without any further inference.
- **Unmatched pairs:** K8 and K16 for seeds 2 and 3 have no matched M0. They are reported as **NA** and excluded from every paired comparison.

## 3. Primary results (Accuracy, %; mean ± sample SD over seeds, [n seeds])

| Variant | K1 | K2 | K4 | K8 | K16 | Mean over K | Mean over 11 matched | Trainable params |
|---|---|---|---|---|---|---:|---:|---:|
| M0 (historical) | 62.66 ± 1.01 [3] | 70.71 ± 5.00 [3] | 68.75 ± 1.22 [3] | 77.58 [1] | 79.57 [1] | 71.85* | 69.41 | 14,782,464 |
| M1 | 58.47 ± 3.39 [3] | 66.24 ± 6.29 [3] | 53.13 ± 21.12 [3] | 72.57 ± 1.85 [3] | 79.93 ± 2.35 [3] | 66.07 | 61.93 | 7,692,288 |
| M2 | 61.09 ± 5.50 [3] | 65.55 ± 6.21 [3] | 62.12 ± 8.93 [3] | 78.84 ± 2.58 [3] | 76.97 ± 10.27 [3] | 68.92 | 66.15 | 1,788,288 |
| M3 | 62.33 ± 4.16 [3] | 68.90 ± 7.84 [3] | 67.66 ± 2.45 [3] | 78.63 ± 1.97 [3] | **84.30 ± 1.62** [3] | **72.36** | 68.96 | 1,788,288 |

\*M0's mean over K mixes 3-seed means (K1, K2, K4) with single-seed values (K8, K16), so it is not a three-seed average. For a like-for-like comparison with M0, use the "mean over 11 matched" column.

**Macro-F1 (%)**

| Variant | K1 | K2 | K4 | K8 | K16 | Mean over K | Mean over 11 matched |
|---|---|---|---|---|---|---:|---:|
| M0 | 60.39 ± 2.31 [3] | 69.91 ± 4.93 [3] | 63.38 ± 4.50 [3] | 77.37 [1] | 79.71 [1] | 70.15* | 67.10 |
| M1 | 53.57 ± 5.38 | 65.84 ± 6.04 | 49.32 ± 26.07 | 70.37 ± 3.21 | 79.97 ± 2.17 | 63.81 | 59.13 |
| M2 | 59.85 ± 6.20 | 64.14 ± 5.79 | 60.11 ± 10.60 | 78.09 ± 2.97 | 74.07 ± 15.04 | 67.25 | 64.88 |
| M3 | 60.51 ± 3.49 | 68.08 ± 8.46 | 67.09 ± 1.18 | 78.03 ± 2.43 | 84.04 ± 1.65 | 71.55 | 68.05 |

**Balanced accuracy (%)**

| Variant | K1 | K2 | K4 | K8 | K16 | Mean over K | Mean over 11 matched |
|---|---|---|---|---|---|---:|---:|
| M0 | 61.78 ± 1.00 [3] | 69.94 ± 4.93 [3] | 67.58 ± 1.10 [3] | 77.19 [1] | 79.59 [1] | 71.21* | 68.60 |
| M1 | 58.04 ± 3.19 | 65.69 ± 6.26 | 53.12 ± 19.74 | 71.55 ± 1.67 | 79.82 ± 2.29 | 65.64 | 61.58 |
| M2 | 60.33 ± 5.55 | 64.84 ± 5.91 | 61.21 ± 8.64 | 78.17 ± 2.84 | 76.45 ± 10.80 | 68.20 | 65.47 |
| M3 | 61.53 ± 4.01 | 68.13 ± 8.03 | 67.15 ± 2.31 | 78.01 ± 2.19 | 83.95 ± 1.70 | 71.76 | 68.33 |

All individual-seed results are in `ALL_RUN_METRICS.csv` and on the Raw_Results sheet.

**Collapsed runs.** Two runs effectively failed to train. Their training CE stayed near ln 4 ≈ 1.386 for most of the run:
- **M1 K4 seed2:** 28.75% validation accuracy. It predicts "meningioma" for 1,041 of 1,106 images. The final-epoch training CE was 1.37 and training accuracy 56%.
- **M2 K16 seed2:** 65.55%. Glioma recall was 0.4%, and one step reached a loss of 40.8.

M3 had no collapsed run; its minimum was 57.87%. Neither collapse is excluded, because no run selection was performed.

## 4. Matched paired comparisons (accuracy differences in percentage points, unrounded)

| Comparison | n | Mean | Median | SD | W/T/L | Largest gain | Largest drop | ΔMacro-F1 | ΔBal. acc |
|---|---:|---:|---:|---:|---|---|---|---:|---:|
| A. M1 − M0 | 11 | **−7.47** | −3.53 | 11.61 | 1/0/10 | +0.27 (K1 s1) | −41.23 (K4 s2) | −7.97 | −7.02 |
| B. M2 − M1 | 15 | +2.85 | +2.62 | 12.68 | 10/0/5 | +38.88 (K4 s2) | −16.27 (K16 s2) | +3.44 | +2.56 |
| C. M3 − M2 | 15 | **+3.45** | +1.63 | 6.80 | 11/1/3 | +18.35 (K16 s2) | −7.50 (K1 s3) | +4.30 | +3.56 |
| D. M2 − M0 | 11 | −3.25 | −2.35 | 5.68 | 4/0/7 | +3.89 (K8 s1) | −16.91 (K4 s3) | −2.22 | −3.13 |
| E. M3 − M0 | 11 | −0.44 | +0.18 | 3.13 | 6/0/5 | +4.52 (K1 s1) | −5.70 (K1 s3) | +0.95 | −0.27 |

**By K** (mean pp, with wins/losses; for comparisons involving M0, K8 and K16 have n = 1):

| | K1 | K2 | K4 | K8 | K16 |
|---|---|---|---|---|---|
| A. M1 − M0 | −4.19 (1/2) | −4.46 (0/3) | −15.61 (0/3) | −7.14 (0/1) | −2.26 (0/1) |
| B. M2 − M1 | +2.62 (2/1) | −0.69 (1/2) | +8.98 (2/1) | +6.27 (3/0) | −2.95 (2/1) |
| C. M3 − M2 | +1.24 (1/1) | +3.35 (3/0) | +5.55 (2/1) | −0.21 (2/1) | +7.32 (3/0) |
| D. M2 − M0 | −1.57 (2/1) | −5.15 (0/3) | −6.63 (0/3) | +3.89 (1/0) | +0.36 (1/0) |
| E. M3 − M0 | −0.33 (2/1) | −1.81 (1/2) | −1.08 (1/2) | +1.45 (1/0) | +3.35 (1/0) |

**By seed** (mean pp): A −4.18 / −17.33 / −3.10; B +2.73 / +6.35 / −0.54; C +2.30 / +5.44 / +2.60; D −1.45 / −2.20 / −7.32; E +0.85 / +0.69 / −3.74.

**Sensitivity to the collapsed runs** (descriptive only):
- Excluding K4 seed2, B falls to +0.28 pp.
- Excluding K16 seed2, C remains +2.39 pp.

The K conditions share the same validation images and the K-specific supports overlap. The conditions are therefore **not** independent replicates, and no p-values are claimed. The per-condition table is in `MATCHED_COMPARISONS_PER_CONDITION.csv`.

## 5. Parameter efficiency and computational cost

| Variant | Trainable params | Reduction vs M0 | Mean acc (11 matched) | Mean acc (all runs) | Total train time | s/step | Peak CUDA alloc |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | 14,782,464 | — | 69.41 | 69.41 (n = 11) | 1,494 s (11 runs)† | 0.169† | 2,384 MiB |
| M1 | 7,692,288 | 48.0% | 61.93 | 66.07 | 1,746 s | 0.091 | 1,615 MiB |
| M2 | 1,788,288 | 87.9% | 66.15 | 68.92 | 1,706 s | 0.089 | 1,549 MiB |
| M3 | 1,788,288 unique (S1 3,072 / S2 1,785,216) | 87.9% | 68.96 | 72.36 | 1,538 s | 0.080 | 1,522 MiB |

**Mean training seconds by K (K1 / K2 / K4 / K8 / K16):**
- M0: 35 / 66 / 136 / 268 / 513
- M1: 17 / 34 / 74 / 151 / 306
- M2: 17 / 33 / 74 / 145 / 300
- M3: 15 / 30 / 68 / 134 / 267

Total M1–M3 training time was 4,991 s (83.2 min). Validation inference took about 62 s per checkpoint for M1–M3.

†M0 timings come from the historical Gate5 sessions and are not strictly comparable. Peak memory for M0 K1 seed1 was not recorded.

**Trade-off:**
- M3 reaches 68.96% against M0's 69.41% on the matched conditions, a difference of −0.44 pp, with 12.1% of M0's trainable parameters.
- On this hardware M3 is the fastest per step, because Stage 1 runs no grounding forward pass.
- M2 has the same parameter count as M3 but scores 2.8 pp lower.
- **Caveat:** Every variant carries the same frozen BiomedCLIP of roughly 196M parameters. Fewer trainable parameters do not mean a smaller model, and they do not guarantee faster inference. M1, M2 and M3 inference time per checkpoint was about the same, roughly 62 s.

## 6. Training behaviour (existing logs; epoch-level means)

| Variant / K | CE ep1 → ep10 → ep11 → ep50 | Final-epoch train acc | Train − val gap (pp) |
|---|---|---:|---:|
| M1 K1 / K4 / K16 | 2.04→1.21→1.23→0.93 / 1.32→1.35→1.32→0.66 / 1.32→0.82→0.80→0.31 | 75.0 / 77.1 / 87.5 | 16.5 / 23.9 / 7.6 |
| M2 K1 / K4 / K16 | 1.57→0.85→0.90→0.33 / 1.30→1.24→1.20→1.02 / 1.29→1.07→1.04→0.66 | 91.7 / 70.8 / 75.0 | 30.6 / 8.7 / −2.0 |
| M3 K1 / K4 / K16 | 2.54→0.42→1.10→0.63 / 2.44→0.79→1.18→0.34 / 1.85→0.79→0.96→0.41 | 75.0 / 89.6 / 82.3 | 12.7 / 21.9 / −2.0 |

All values are seed-means. The full table, including K2 and K8 and per-run values, is in `TRAINING_BEHAVIOR.csv`.

- **CE:** CE falls for most runs. The M1 and M2 means at K4 and K16 stay high because of the two collapsed seeds, whose CE remained ≈1.37 throughout.
- **SAR:** SAR is small throughout (about 1e-3 to 4e-3) and roughly flat. In M3 Stage 1 it is about 6e-5, because the ungrounded text stays near the hand-crafted anchor. It rises to about 3e-3 once grounding is enabled.
- **M3 at the transition:** CE consistently jumps at epoch 11 (for example K1: 0.42 → 1.10) and training accuracy drops (K1: 83 → 50%). This happens because the newly enabled grounding mixes freshly initialized attention output into the text CLS token. CE then recovers by epoch 50.
- **Generalization gap:**
  - **Two different conditions:** Training accuracy is a per-epoch mean over random-resized-crop augmented supports, at batch size 1 and with weights still changing. Validation uses the center-crop transform on the final weights. The gap is therefore only indicative. Negative gaps at K16 come from this mismatch.
  - **Size of the gap:** The gap is largest at low K (9–31 pp).
  - **No causal claim:** This alone does not establish overfitting causally.
- **Stability across seeds:** The mean within-K SD of accuracy is:
  - M1: 7.00 pp
  - M2: 6.70 pp
  - M3: 3.61 pp
  - M0: 2.41 pp over K1, K2 and K4 only. M3's SD over the same K values is 4.82 pp.

## 7. Answers to the research questions (BTMRI only; descriptive evidence)

1. **Does removing the non-causal branch improve accuracy? NOT_SUPPORTED_IN_TESTED_CONFIGURATION.**
   - M1 − M0 = −7.47 pp mean (median −3.53) with 1 win and 10 losses. Macro-F1 −7.97 and balanced accuracy −7.02.
   - M1 is worse than M0 at every K.
2. **Does lightweight attention preserve VGAP's useful functionality? PARTIALLY_SUPPORTED.**
   - M2 − M1 = +2.85 pp mean (median +2.62, 10 wins / 5 losses) with 4.3× fewer trainable parameters. Accuracy is therefore at least preserved relative to full-width attention.
   - However, M2 is still below M0 (D: −3.25 pp, 4 wins / 7 losses) and is unstable: K16 has SD 10.27 and one collapsed run.
   - Only accuracy was measured, not attention behavior itself.
3. **Does M2 outperform M1 with fewer parameters? INCONCLUSIVE.**
   - The mean is +2.85 pp and the median +2.62, but the SD is 12.68.
   - Without the collapsed M1 K4 seed2 run, the mean is +0.28 pp.
   - Results go both ways by K: K2 −0.69, K16 −2.95, K4 +8.98, K8 +6.27.
4. **Does two-stage context learning improve M3 over M2? SUPPORTED in this BTMRI configuration.**
   - M3 − M2 = +3.45 pp mean (median +1.63) with 11 wins, 1 tie and 3 losses. Macro-F1 +4.30 and balanced accuracy +3.56.
   - The difference is positive at 4 of 5 K values; K8 is neutral at −0.21.
   - It remains +2.39 pp without the M2 collapse.
   - M3 also had no collapsed runs.
5. **Strongest at low K (K1/K2)?**
   - M0 is marginally strongest: K1 62.66 vs M3 62.33; K2 70.71 vs M3 68.90.
   - M3 is the strongest of the new variants. Paired M3 − M0 is −0.33 pp at K1 and −1.81 pp at K2, so the difference is within seed noise.
6. **Strongest at high K (K8/K16)?**
   - M3: K16 84.30 ± 1.62 (best 3-seed result), K8 78.63 ± 1.97 (tied with M2's 78.84).
   - Against M0 only seed 1 is matched: M3 − M0 = +1.45 pp at K8 and +3.35 pp at K16, with n = 1 each.
   - The M0 seed-1 values (77.58 / 79.57) are not 3-seed averages.
7. **Most stable across seeds?**
   - Among the new variants, M3: mean within-K SD 3.61 pp vs 6.70 (M2) and 7.00 (M1), and no collapses.
   - At K1, K2 and K4, where M0 has three seeds, M0 is more stable: 2.41 vs 4.82 pp.
8. **Does the best parameter-efficient variant outperform matched M0? NOT_SUPPORTED_IN_TESTED_CONFIGURATION.**
   - The result is parity, not superiority: M3 − M0 = −0.44 pp mean (median +0.18), 6 wins / 5 losses, Macro-F1 +0.95, balanced accuracy −0.27.
   - Those 6 wins / 5 losses are split by K: M3 is ahead at K8 and K16 (seed 1 only) and behind at K2 and K4.
   - It reaches parity with 12.1% of M0's trainable parameters and about 0.5× its per-step training time (on historical timings).
9. **Are improvements accompanied by degradation in individual class recall? SUPPORTED.**
   - **M3 vs M0:**
     - Glioma recall rises +7.20 pp.
     - Pituitary recall falls −7.02 pp, lower in 8 of 11 conditions.
     - Meningioma −0.53 and normal −0.73.
   - **M3 vs M2:** All mean class recalls rise (glioma +9.22, meningioma +2.38, pituitary +0.97, normal +1.66). However, individual conditions still drop: meningioma in 8 of 15 and pituitary in 8 of 15. Confusion between glioma and meningioma remains the dominant error.
10. **Which variant, if any, deserves evaluation on more datasets? PARTIALLY_SUPPORTED: M3.**
    - M3 is the only new variant that matches M0 on matched conditions, with 87.9% fewer trainable parameters, no collapsed runs, the best K16 result and the lowest training cost.
    - M1 and M2 are not recommended: M1 is consistently below M0, and M2 is below M0 and unstable.
    - Whether to expand is your decision. Nothing has been launched.

## 8. Limitations

- **Single dataset:** BTMRI only, with no generalization to other medical datasets. TEST was never used.
- **Few independent replicates:** Three seeds per condition. K conditions share the validation images and are not independent replicates, so all statistics are descriptive.
- **Missing M0 baselines:**
  - M0 is single-seed at K8 and K16, so 4 of the 15 pairs are NA.
  - The 11-condition M0 comparisons are weighted toward low K: 9 of the 11 conditions are K1, K2 or K4.
- **Collapsed runs:** Two runs collapsed (M1 K4 seed2, M2 K16 seed2). They are kept in every statistic because no run selection was performed, and they drive the large SDs.
- **Train/val gap:** The gap compares augmented, mid-training accuracy with center-crop validation on final weights.
- **M0 timing:** M0 timings come from different historical sessions.
- **M3 Stage-1 evidence:** The "only context updated" claim relies on the recorded trainable count plus preflight, not on a transition snapshot of the grounding tensors.
- **Partial M0 re-evaluation:** 8 of 11 M0 checkpoints were re-evaluated, all bit-consistent with the stored predictions; 3 use stored predictions after provenance checks.
- **Inherited from Gate5:** Patient independence is unverified.
- **Evaluation-time encoder fingerprint:** For the 45 new runs this was computed during evaluation but lost when the process was stopped. The encoder loader still checks the pinned weights sha on every load, and the training-time fingerprint check is recorded in COMPLETE.json.
