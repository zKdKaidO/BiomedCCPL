# M7 — Teacher-Free Knowledge-Augmented Context Learning (TKAC) — Summary

BTMRI only, K ∈ {1,2,4,8,16} × seeds {1,2,3}: 15/15 training runs and 15/15 final-checkpoint evaluations completed, 0 failed.
Audited clean VAL (1,106 images). Primary result = M3-style grounded inference. Only M7 results are reported here.
Validation audit (`VALIDATION_REPORT.json`): PASS, 0 discrepancies (22 checks per run). Preflight: PASS (17 checks).
M0–M6 executions: 0. New LLM calls: 0. Medical teacher / SCCM / KDSP / MAD / KL: disabled. TEST access: none.

Medical bank: `research/discriminative_medical_bank_v1/SELECTED_KNOWLEDGE.json`, SHA256 `085a8ab9efaf42b118aeef42a0081141b956a9bbe845b3102e578de0443d6342` (unmodified; 24 descriptions, 6 per class).
Trainable parameters: 1,788,288 total (Stage 1: 3,072 context; Stage 2: 1,785,216 VGAP). 18,600 optimizer steps total.

## Primary results (%; mean ± sample SD over 3 seeds)

| K | Accuracy | Macro-F1 | Balanced Acc. |
|---|---|---|---|
| 1 | 58.59 ± 1.37 | 57.71 ± 2.82 | 58.02 ± 1.10 |
| 2 | 66.91 ± 5.93 | 64.58 ± 5.68 | 65.89 ± 5.62 |
| 4 | 68.90 ± 3.90 | 67.92 ± 3.29 | 68.12 ± 3.66 |
| 8 | 72.69 ± 9.45 | 70.64 ± 12.02 | 71.80 ± 9.89 |
| 16 | 83.48 ± 2.23 | 83.31 ± 2.08 | 83.23 ± 2.12 |
| All 15 | 70.11 ± 9.57 | 68.83 ± 10.23 | 69.41 ± 9.70 |

Average within-K seed SD: Accuracy 4.58, Macro-F1 5.18, Balanced Accuracy 4.48.
Per-seed values: `AGGREGATED_METRICS.csv`; per-class: `PER_CLASS_METRICS.csv`.

## Gradient integration (Stage 1, 3,720 steps)
- Conflicting (dot < 0) and therefore projected steps: 8.2 % overall (K1 13.3 %, K2 7.1 %, K4 11.9 %, K8 9.0 %, K16 6.8 %).
- Norm-capped steps: 80.1 % overall (78–83 % per K). Zero auxiliary gradient steps: 0 %.
- Raw g_CE–g_K cosine: mean 0.119, median 0.110 (per-K means 0.089–0.130).
- Safe knowledge / CE gradient-norm ratio: mean 0.218, median 0.250 (the cap), max 0.25; raw |g_K| was on average comparable to |g_CE| in absolute norm, but its ratio to |g_CE| is heavy-tailed (mean 78×, driven by steps with very small CE gradients).
- dot(g_CE, g_K^safe) ≥ 0 within FP32 tolerance at every step (minimum −5.6e−5, relative tolerance check passed).
- Interpretation: the knowledge gradient contributed at every Stage-1 step, almost always at the 25 % cap, and was mostly weakly aligned with the main CE gradient. This shows it influenced the context optimisation; it does not show that it improved validation performance.

## Prompt usage
All 24 descriptions used in every run (coverage 24/24); deterministic cycle j_c = (q + c) mod 6. Uses per description per run: K1 6–7, K16 106–107; totals 612–627 across all 15 runs (`PROMPT_USAGE.csv`).

## M7 internal diagnostic — ungrounded context (not a variant, not the primary result)

| K | Grounded Acc | Ungrounded Acc | Grounded F1 | Ungrounded F1 |
|---|---|---|---|---|
| 1 | 58.59 | 60.28 | 57.71 | 58.66 |
| 2 | 66.91 | 66.49 | 64.58 | 63.54 |
| 4 | 68.90 | 65.58 | 67.92 | 62.53 |
| 8 | 72.69 | 73.42 | 70.64 | 71.89 |
| 16 | 83.48 | 79.75 | 83.31 | 79.18 |

Computed in the same evaluation job from the same global image embeddings (one visual pass). Most of the classification capability comes from the learned context alone: VGAP adds about 3–4 points at K4 and K16 and about none (−1.7 to +0.4) at K1, K2 and K8. Meningioma has the lowest ungrounded recall at every K (23–68 %).

## Training-behaviour flags (kept distinct)
- High late-training CE (epochs 46–50 mean ≥ 1.0): BTMRI.K8.seed2.M7 (1.33). It is also the low run at K8 (Acc 62.0) and drives the large K8 SD.
- Single-class prediction collapse (≥ 90 % of predictions in one class): none (max share 47.5 %, K1 seed1).
- Low recall for individual classes (< 50 %): 9 runs, all at K ≤ 8. Meningioma is affected in 7 runs, glioma in 3 and pituitary in 2. No K16 run has a class below 71 % recall.

## Runtime
Training 1,837 s total (30.6 min, 0.099 s/step); evaluation 945 s total (15.8 min; the diagnostic added 0.5 s). Peak GPU allocation: 2,894 MiB training, 1,539 MiB evaluation (RTX 5060 Ti).

## Limitations
- Single dataset (BTMRI), 3 seeds per K. Seed variance is large at K2 and K8 relative to the K-to-K differences.
- The bank descriptions are literature-supported and self-reviewed but not expert-validated. They are used as "possible" appearances and are not checked against individual images.
- Projection and capping act only on the auxiliary gradient before SGD momentum and weight decay. They make no claim about the full update or about convergence.
- The cap was active in about 80 % of steps, so the effective knowledge contribution is set mainly by ρ = 0.25, which was fixed and not tuned.
- There is no within-experiment control arm by design, so this experiment alone cannot attribute performance to the knowledge path.
