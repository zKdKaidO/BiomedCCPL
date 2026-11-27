# Research History: M0 → M9 on BTMRI

This document traces the BiomedCCPL adaptation line from the reproduced original model (M0) to class-balanced optimisation (M9). Every number below is read from stored experiment records. Each entry separates **observations** from **interpretations**. No entry claims that an intervention has been causally isolated when several factors changed together.

**Common setting.**
- Dataset: BTMRI, 4 classes (glioma, meningioma, pituitary, normal brain).
- Split: Gate5 exact-hash leakage-filtered split (`e08dbc2a…`).
- Grid: K ∈ {1, 2, 4, 8, 16} × seeds {1, 2, 3}.
- Evaluation: final checkpoint only, on the **development VAL** set (1,106 images, manifest `f0ebfa81…`). No TEST result exists for M1–M9.
- Budget: 50 epochs, batch 1, SGD 0.0025 / 0.9 / 5e-4, cosine with 1 warm-up epoch, 200·K updates per run, unless stated otherwise.

"Matched Δ vs M3" means the mean of the paired (K, seed) accuracy differences against M3, with wins / losses.

| Variant | Directory | Trainable params | Mean Acc (15 runs) | Avg per-K SD | Matched Δ vs M3 (pp, W/L) | Decision |
|---|---|---:|---:|---:|---|---|
| M0 | historical Gate5 E0 runs (referenced in [`BASELINE_REFERENCE.json`](../../experiments/ccpl_parameter_efficient_v1/BASELINE_REFERENCE.json)) | 14,782,464 | 69.41 (11 matched runs) | 2.41 (3 K only) | +0.44 (5/6, n = 11) | reference only; do not re-reproduce |
| M1 | [`ccpl_parameter_efficient_v1`](../../experiments/ccpl_parameter_efficient_v1) | 7,692,288 | 66.07 | 7.00 | −6.29 (2/13) | deprioritised |
| M2 | same | 1,788,288 | 68.92 | 6.70 | −3.45 (3/11, 1 tie) | superseded by M3 |
| **M3** | same | 1,788,288 | **72.36** | 3.61 | — | **retained: accuracy reference** |
| M4 | [`ccpl_progressive_grounding_v1`](../../experiments/ccpl_progressive_grounding_v1) | 1,788,288 | 69.71 | 5.45 | −2.65 (5/10) | deprioritised |
| **M5** | [`ccpl_knowledge_guided_v1`](../../experiments/ccpl_knowledge_guided_v1) | 1,788,288 | 72.07 | 4.20 | −0.29 (8/7) | **retained: knowledge reference** |
| M6 | [`ccpl_discriminative_knowledge_v1`](../../experiments/ccpl_discriminative_knowledge_v1) | 1,788,288 | 70.07 | 6.93 | −2.29 (6/9) | bank preserved; mechanism deprioritised |
| M7 | [`ccpl_teacher_free_knowledge_v1`](../../experiments/ccpl_teacher_free_knowledge_v1) | 1,788,288 | 70.11 | 4.58 | −2.25 (6/9) | deprioritised |
| **M8** | [`ccpl_global_anchored_grounding_v1`](../../experiments/ccpl_global_anchored_grounding_v1) | 1,788,288 | 71.51 | **3.03** | −0.85 (4/11) | **retained: architecture reference** |
| **M9** | [`ccpl_class_balanced_learning_v1`](../../experiments/ccpl_class_balanced_learning_v1) | 1,788,288 | 71.63 | 5.27 | −0.74 (5/10) | **retained as negative result** |

Per-K means for all variants are in [`results/stability_comparison.csv`](results/stability_comparison.csv) and [`results/raw_results_all_models.csv`](results/raw_results_all_models.csv).

```mermaid
flowchart LR
    M0["M0 original BiomedCCPL<br/>dual branch, 14.8M"] --> M1["M1 causal only<br/>7.7M"]
    M1 --> M2["M2 bottleneck attention<br/>1.79M"]
    M2 --> M3["M3 two-stage<br/>ctx then grounding"]
    M3 --> M4["M4 progressive alpha ramp"]
    M3 --> M5["M5 knowledge teacher<br/>SCCM + KDSP"]
    M5 --> M6["M6 discriminative bank"]
    M6 --> M7["M7 teacher-free knowledge<br/>prompts, projected gradient"]
    M3 --> M8["M8 Global-Anchored VGAP<br/>fused 0.5/0.5"]
    M8 --> M9["M9 class-balanced<br/>gradient accumulation"]
```

---

## M0 — Reproduced original BiomedCCPL

1. **Research question.** Can the published BiomedCCPL be run on an audited, leakage-controlled BTMRI split, to serve as a baseline?
2. **Motivation.** The original BTMRI split contained byte-identical images across train, val and TEST. The integrity gate ([`biomedccpl_reproduction_integrity_gate_v1`](../../experiments/biomedccpl_reproduction_integrity_gate_v1/SCIENTIFIC_DECISION.md)) found inherited support/TEST byte identity, and it found published-method equivalence unresolved.
3. **Intervention.** The original code (`trainers/biomedccpl.py`, semantic mode `none`), run as Gate5 "E0" on the filtered split ([`docs/BTMRI_GATE5_DATA_PROVENANCE.md`](../BTMRI_GATE5_DATA_PROVENANCE.md)).
4. **Architecture.** Causal and non-causal 4-token context branches; 3 prototype learners; full 768-D, 12-head cross-attention per branch; CE + SAR + NEM + ORTHO. 14,782,464 trainable parameters.
5. **Results.** Accuracy 62.66 ± 1.01 (K1), 70.71 ± 5.00 (K2), 68.75 ± 1.22 (K4), 77.58 (K8, 1 seed), 79.57 (K16, 1 seed). Mean of the 11 matched runs: 69.41. Source: [`evaluation/ALL_RUN_METRICS.csv`](../../experiments/ccpl_parameter_efficient_v1/evaluation/ALL_RUN_METRICS.csv). Eight runs were re-evaluated inference-only during the M1–M3 study, with 0 prediction mismatches against the stored predictions.
6. **Observed failure.**
   - The released-code K4 TEST accuracy on the original split, 75.73 ± 5.43, is 8.72 pp below the published 84.45. That figure is from the integrity gate.
   - Paper and code differ in NEM direction, orthogonality pairs and SAR scale.
   - K8/K16 seeds 2–3 were never trained.
7. **Lesson.** The published number is not a reliable target. The original model is large relative to the data, and its paper-equivalence cannot be established from available evidence.
8. **Decision.** Use M0 only as a matched historical reference. **Do not repeat CCPL reproduction.**

## M1 — Causal-only adaptation

1. **Question.** Is the non-causal branch, with its NEM and ORTHO losses, necessary?
2. **Motivation.** Halve the parameters and simplify the objective.
3. **Intervention.** Keep only the causal context branch and its 768-D 12-head attention. Loss CE + SAR. M0's initial tensors are reproduced exactly.
4. **Change.** 7,692,288 trainable parameters, joint optimisation of all of them from epoch 1.
5. **Results.** Mean 66.07. K4 mean 53.13 ± 21.12. M1 − M0 = −7.47 pp over 11 matched pairs (1 win / 10 losses).
6. **Failure.** K4 seed 2 collapsed to 28.75 %, near chance.
7. **Lesson.** Removing the second branch without other changes hurts. Joint full-width optimisation at batch 1 is fragile.
8. **Decision.** Deprioritised. The stored M1–M3 report labels the branch-removal hypothesis "not supported in tested configuration".

## M2 — Parameter-efficient bottleneck attention

1. **Question.** Can the 768-D attention be replaced by a low-rank bottleneck without losing accuracy?
2. **Motivation.** Most of M1's parameters are in the three attention modules.
3. **Intervention.** Q/K/V 768→128, 2 heads × 64, output 128→768. Each module has 394,368 parameters.
4. **Change.** 1,788,288 parameters in total (4.3× fewer than M1), still trained jointly.
5. **Results.** Mean 68.92. M2 − M1 = +2.85 pp (10 wins / 5 losses). M2 − M0 = −3.25 pp (4/7).
6. **Failure.** Still unstable: K4 SD 8.93, and K16 seed 2 fell to 65.55 % (K16 SD 10.27).
7. **Lesson.** Capacity was not the bottleneck: the small attention module is sufficient. The instability remained.
8. **Decision.** Keep the bottleneck. Address the optimisation schedule next.

## M3 — Two-stage learning

1. **Question.** Does learning the context first, and grounding second with the context frozen, stabilise M2?
2. **Motivation.** *Hypothesis:* context learning and grounding learning interfere when both start at once.
3. **Intervention.**
   - Stage 1 (epochs 1–10): context only, grounding disabled.
   - Stage 2 (epochs 11–50): context permanently frozen; prototype learners and attention trained.
   - One optimizer and scheduler, with no restart.
4. **Change.** Schedule only. Architecture, parameters, data stream and budget are identical to M2.
5. **Results.** Mean **72.36** (highest of M0–M9). M3 − M2 = +3.45 pp (11 wins / 1 tie / 3 losses). Average per-K SD 3.61. M3 − M0 = −0.44 pp over 11 matched pairs (6/5) at 12.1 % of the parameters.
6. **Failure.** Non-monotone K2 → K4 (68.90 → 67.66). K1 meningioma recall 25.2 %.
7. **Lesson.** The schedule, not capacity, drove the stability gain. *Why* it helps is not isolated.
8. **Decision.** **Retained as the accuracy reference.** See [M3_ANALYSIS.md](M3_ANALYSIS.md).

## M4 — Progressive grounding

1. **Question.** Does ramping the grounding strength smoothly help?
2. **Motivation.** At the Stage-2 switch, M3 inserts the attention output abruptly.
3. **Intervention.** α_t ramps linearly per step from ≈ 1 down to α_target over epochs 11–15, then stays fixed. Inference uses α_target.
4. **Change.** Training-time α schedule only.
5. **Results.** Mean 69.71. Per K: 51.36, 68.60, 68.57, 75.77, 84.27. K1 SD 11.77. M4 − M3 = −2.65 pp (5/10).
6. **Failure.** K1 seed 3 reached only 38.25 %. That is a poorly generalising run, not a collapse: final CE 0.46, maximum class share 48 %.
7. **Lesson.** Smoother grounding onset did not help, and it hurt the lowest-shot regime.
8. **Decision.** **Deprioritise progressive grounding schedules.**

## M5 — Knowledge-guided adaptation

1. **Question.** Does supervising the Stage-1 context with class-specific medical descriptions improve the starting point for grounding?
2. **Motivation.** Low-shot context learning has almost no semantic signal.
3. **Intervention.** Stage 1 adds SCCM (1.0) and KDSP (0.5), with a label-free MAD-filtered teacher. Stage 2 and inference are M3's. The bank is 24 class-specific descriptions from `research/dual_teacher_ccpl_v1`.
4. **Change.** Stage-1 objective only.
5. **Results.** Mean 72.07. M5 − M3 = −0.29 pp (8/7). Macro-F1 −1.95 pp (6/9). Teacher accuracy on the supports 54.9 %, below the student from K2 on.
6. **Failure.** Two K1 runs flagged with train CE ≥ 1.0. Both have severely compressed grounded logits (median margin 0.04 and 0.08). There is a large class trade-off, for example K4 meningioma recall −26 pp against M3.
7. **Lesson.** Knowledge as a teacher on the shared context does not give a reliable gain, and the teacher is weaker than the student.
8. **Decision.** **Retained as the knowledge reference.** The mechanism is not to be inherited. See [M5_ANALYSIS.md](M5_ANALYSIS.md).

## M6 — Discriminative medical knowledge bank

1. **Question.** Was M5 limited by the *quality* of its bank?
2. **Motivation.** M5's descriptions were generic. A differential-diagnosis-first bank might discriminate better.
3. **Intervention.** The same M5 mechanism with a new bank ([`research/discriminative_medical_bank_v1`](../../research/discriminative_medical_bank_v1)): 24 name-free descriptions built from six open-access radiology sources, frozen before training.
4. **Change.** Bank content only.
5. **Results.** Mean 70.07. Per K: 60.76, 68.11, 63.83, 73.57, 84.09. Average per-K SD 6.93. M6 − M3 = −2.29 pp (6/9). Teacher accuracy fell to 44.3 %.
6. **Failure.** 5 runs flagged for high train CE. K8 seed 2 reached 61.93 %, with most pituitary images predicted as normal.
7. **Lesson.** A better-sourced bank did **not** help this mechanism. *Plausible:* the bottleneck is how knowledge is used (teacher on a shared context), not the text quality. This is not proven.
8. **Decision.** **Preserve the M6 bank** as a research resource. Deprioritise repeated teacher-loss tuning.

## M7 — Teacher-free knowledge-augmented context learning (TKAC)

1. **Question.** Can knowledge help the context without a teacher, by classifying with knowledge-augmented prompts?
2. **Motivation.** M5 and M6 teachers were weaker than the students.
3. **Intervention.** Stage 1 adds a supervised CE on prompts of the form `"{class}. Possible MRI appearance: {description}"`, using the M6 bank with a deterministic description cycle. Its gradient on the context is projected away from conflict with the CE gradient and norm-capped at ρ = 0.25·|g_CE|.
4. **Change.** Stage-1 gradient integration. Stage 2 is M3's.
5. **Results.** Mean 70.11. Per K: 58.59, 66.91, 68.90, 72.69, 83.48. Average SD 4.58. M7 − M3 = −2.25 pp (6/9). The cap was active in 80 % of steps.
6. **Failure.** K8 seed 2 scored 62.03 %, with late train CE 1.33. Its stored grounded logits are **severely compressed**: median margin 0.05, inter-class SD 0.07, every VAL margin below 0.5. Its *ungrounded* diagnostic logits from the same checkpoint were healthy (median margin 1.90). An internal ungrounded diagnostic also showed that most classification ability comes from the context alone: VGAP adds about 3–4 pp at K4/K16 only.
7. **Lesson.** The grounded path can fail on its own while the global classifier is intact, and M3-style inference has no fallback. This directly motivated M8.
8. **Decision.** Deprioritise gradient-projection sweeps.

## M8 — Global–Local complementary classification (GAVG)

1. **Question.** Does fusing a frozen global classifier with a trainable grounded path give more stable classification and complementary errors?
2. **Motivation.** M7 K8 seed 2: grounded collapse with an intact global path.
3. **Intervention.** Stage 1 as M3. In Stage 2, `s_F = 0.5·s_G + 0.5·s_V` is trained with CE + SAR and used at inference. `t_G` is cached in eval mode and detached.
4. **Change.** Stage-2 objective and inference. 0 added parameters.
5. **Results.** Mean 71.51, the **lowest average SD (3.03)**, worst run 60.22, monotone in K. M8 − M3 = −0.85 pp (4/11). R_keep 0.920, R_repair 0.267, net gain +2.88 pp (pooled).
6. **Failure.** At K2, Combined (66.27) is below Global (67.15). 4 VGAP runs are compressed, but no Combined run is. Meningioma recall at K4 falls below Global's.
7. **Lesson.** Fusion gives a graceful fallback and diagnosable Global/Local evidence. The fixed γ caps high-K accuracy.
8. **Decision.** **Retained as the preferred architecture reference.** See [M8_ANALYSIS.md](M8_ANALYSIS.md).

## M9 — Class-balanced optimisation (CBCL)

1. **Question.** Does averaging Stage-2 gradients over one image per class improve M8's complementary learning?
2. **Motivation.** Batch-1 updates may carry class-specific bias into momentum.
3. **Intervention.** Balanced groups of C = 4 with gradient accumulation and one SGD step per group. Stage 2 has 3,720 updates instead of 14,880, with 14,880 presentations kept.
4. **Change.** Stage-2 aggregation, order, update count, and momentum and weight-decay frequency, **all together**.
5. **Results.** Mean 71.63; average SD 5.27; K16 79.63. M9 − M8 = +0.12 pp (9/6). The Global logits are bit-identical to M8's.
6. **Failure.** Stability deteriorated. K16 seed 1 dropped to 73.60 (M8: 80.92). There are 6 compressed VGAP runs, and gradient spikes up to 111.6.
7. **Lesson.** Optimisation alone shifts the preservation–repair balance: higher R_keep, lower R_repair. The update count is a major confound.
8. **Decision.** **Recorded as a negative result.** Do not inherit by default. See [M9_ANALYSIS.md](M9_ANALYSIS.md).
