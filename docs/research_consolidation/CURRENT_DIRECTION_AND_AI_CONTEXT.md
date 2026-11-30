# Current direction and AI handover context

A self-contained briefing for future ChatGPT, Claude and Codex sessions working on BiomedCCPL. Read this
first; follow links only when you need evidence.

## 1. Research objective

Few-shot medical image classification with a frozen **BiomedCLIP** (ViT-B/16 image encoder, PubMedBERT text
encoder) adapted by learned prompts and **visual grounding of class text**. The goal is a parameter-efficient
model whose decisions improve with K (images per class) and stay stable across support draws, and an
understanding of **where visual evidence helps or harms the decision**. Datasets used in M1–M17: BTMRI
(4 classes, primary) and Kvasir (8 classes, cross-dataset check).

## 2. Exact M3 architecture

M3 = M2's network trained with a staged schedule. Verified from
[pe_model.py](../../experiments/ccpl_parameter_efficient_v1/pe_model.py),
[pe_train.py](../../experiments/ccpl_parameter_efficient_v1/pe_train.py),
[PARAMETER_COUNTS.csv](../../experiments/ccpl_parameter_efficient_v1/PARAMETER_COUNTS.csv) and
[M3_ARCHITECTURE_VERIFICATION.md](../ccpl_final_classification_m17_e1_m3_v1/M3_ARCHITECTURE_VERIFICATION.md).

```text
image 224×224 ──► frozen ViT-B/16 ──► patch tokens X_l [B,196,768] at zero-based blocks l = 3, 7, 11
                                    └► image CLS ─► frozen visual projection ─► ẑ(x) ∈ R^512 (unit)
text: [4 learned context vectors (768-D, shared)] + class name/template ─► frozen PubMedBERT, 12 blocks

at each l ∈ {3,7,11}:
  PrototypeLearner_l: Linear 768→256, LayerNorm, ReLU, Linear 256→14  → softmax over 196 patches per prototype
                      P_l = weighted patch sums                         [B,14,768]
  CrossAttn_l:  query = text CLS per candidate [B,C,768]; key/value = P_l
                q,k,v projections 768→128, 2 heads × 64, output 128→768 → U_l [B,C,768]
  CLS update:   H_l' = α·H_l + (1−α)·U_l     (only token 0; later text blocks receive H_l')

score:  s_c(x) = exp(τ) · ẑ(x)ᵀ t̂(x,c),   t̂ = normalize(frozen text projection(final CLS)) ∈ R^512
decision: argmax_c s_c       (single grounded path; no Global fusion in M3's native rule)
```

| Stage | Epochs | Trainable | Params | Loss |
|---|---|---|---:|---|
| 1 | 1–10 | 4 context vectors | 3,072 | CE + SAR (ungrounded Global cosine) |
| 2 | 11–50 | 3 prototype learners + 3 cross-attentions (context frozen) | 602,112 + 1,183,104 | CE + SAR (grounded cosine) |
| Total | 50 | union | **1,788,288** | SGD, one cosine schedule |

SAR = MSE between normalized learned class text features and frozen hand-template features (weight 1).
BTMRI: LR 0.0025, momentum 0.9, weight decay 5e-4, batch one; α = 0.2 / 0.4 / 0.1 / 0.2 / 0.3 for
K = 1 / 2 / 4 / 8 / 16. Kvasir uses its own M0 configs for α.

"Global" = the same model with grounding disabled (Stage-1 context only); it is a diagnostic path and the
anchor used by M17 readouts, not part of M3's native decision.

## 3. Key discoveries from M1–M17 (one line each)

1. Staged training (M3) beats identical joint training (M2) by +3.45 pp; M3 has the best native BTMRI K16
   (84.30%). → [findings A](ESTABLISHED_FINDINGS.md#a-architecture-efficiency-m1m3)
2. Intermediate visual evidence has incremental predictive utility on BTMRI K ≥ 4, but harms on some datasets
   (CTKidney). → [B](ESTABLISHED_FINDINGS.md#b-visual-evidence-availability)
3. Retrieved evidence is ~95–100% **shared across candidates**, yet that shared part is image-discriminative;
   the class-dependent residual is tiny and unhelpful. → [C](ESTABLISHED_FINDINGS.md#c-shared-visual-evidence)
4. Fixing grounding geometry (coverage, sharpness, separation, outlier channels) does not fix accuracy.
   → [D](ESTABLISHED_FINDINGS.md#d-grounding-geometry-is-not-accuracy)
5. L11 dominates native grounding; L3 is natively inactive but can be the best complement in a readout;
   retrieval gains do not predict native gains. → [E](ESTABLISHED_FINDINGS.md#e-sequential-grounding-roles-of-l3-l7-l11)
6. At K ≤ 4 grounding acts mainly as an image-independent text adaptation; image-specific use appears at
   K16. → [F](ESTABLISHED_FINDINGS.md#f-static-and-dynamic-conditioning-m15-m16)
7. A support-fitted Global ridge alone gains +8.89 pp at K16; evidence adds +2–2.7 pp beyond it; shared ≈ full
   grounded readout. → [G](ESTABLISHED_FINDINGS.md#g-final-classification-m17)
8. Every added source both repairs and harms; preservation penalties lose repairs, replacement loses correct
   native decisions. → [H](ESTABLISHED_FINDINGS.md#h-preservationrepair-trade-off)

## 4. Current preferred backbone and latest classifier findings

**Backbone: M3.** Simpler and cheaper than M16 (no extra Stage-2, no SLIG, no 14-token pooling), best native
K16 on BTMRI and Kvasir, and equal or better than M16 under matched readouts.

| | BTMRI K1 / K4 / K16 | Kvasir K1 / K2 / K4 / K8 / K16 |
|---|---|---|
| M3 Native | 62.33 / 67.66 / **84.30** | 60.54 / 65.25 / **74.75** / 76.17 / **82.42** |
| M3 + Shared (Global-anchored D4 ridge) | 62.18 / **72.88** / 84.33 | **63.42** / **66.79** / 72.29 / **77.17** / 80.00 |
| Δ (Shared − Native) | −0.15 / **+5.21** / +0.03 | +2.88 / +1.54 / **−2.46** / +1.00 / **−2.42** |
| M16 + Full M17 | 62.36 / 72.88 / 83.79 | 62.17 / 67.38 / 70.42 / (77.12 s1) / NA |

**Distinguish M3 Native from M3 + Shared.** M3 + Shared is not uniformly better: on Kvasir it loses correct
native decisions at K4 (62 repairs vs 82 harms per seed) and K16 (35 vs 55). Its apparent advantage over
historical M0 (+1.84 pp) is driven by one M0 collapse and must not be used to claim a classifier improvement.
The residual is fitted relative to the **Global** prior, which is weaker than the native M3 decision at
K4/K16, so the residual can overturn good native decisions. Full numbers and sources:
[M1_M17_ARCHITECTURE_AND_RESULTS.md §4.3, §6](M1_M17_ARCHITECTURE_AND_RESULTS.md#6-kvasir-results-m17-e3-official-val-n--800-development-only).

## 5. Active, paused and discontinued directions

| Status | Directions |
|---|---|
| **ACTIVE** | Native-anchored shared-evidence classification (§6); support reliability at low K; paired preservation/repair accounting; separation of classifier adaptation vs evidence increment |
| **PAUSED** | M16/SLIG expansion; full multi-layer CLS readout (C8) as classifier; M15-A multiplicative conditioning; GDP-style preservation penalties; M12 pooling; M13-A depth routing; projection redesign; M5-style description supervision |
| **DISCONTINUED** | M16 + Full M17 (user decision 2026-11-30); M13-B coverage constraints; M10 router; M11 centred correction; M9 grouping; M4 ramp; M15-B additive; removing shared evidence / forcing class-specific messages; SAR ×16 |

Rationale per row: [FAILURES_AND_RESEARCH_DECISIONS.md](FAILURES_AND_RESEARCH_DECISIONS.md).

## 6. Proposed next experiment: Native-Anchored Shared Evidence Classification

> **Status: PROPOSED. Not implemented, not run. No results exist.** Do not report any NASEC number unless a
> later, separately authorized study produces it.

**Score.**

$$
s_c(x) = q_{\mathrm{M3},c}(x) + r_c(z, S),\qquad r_c(z,S) = x_c^\top w_c,\quad x = [\,z,\ S_3,\ S_7,\ S_{11}\,]
$$

where $q_{\mathrm{M3},c}$ is the class softmax of **native M3 grounded logits** (including M3's logit scale)
and $S_l$ is the candidate-mean retrieved message at stage $l$, preprocessed exactly as in the archived D4
recipe (support-centred non-Global blocks, L2 normalization, $1/\sqrt{4}$ block scaling).

**Motivation.** The current D4 residual corrects the Global prior. On Kvasir K4/K16 the Global prior is much
weaker than M3 Native (69.08 vs 74.75; 74.96 vs 82.42), so the residual is trained to fix errors that M3 Native
does not make and overturns correct native decisions. Anchoring on M3 Native asks the residual to correct only
what remains, which should preserve native decisions while keeping shared-evidence repairs.

**Ridge must be refitted against the new anchor.** With native-M3 support softmax $Q^{N}$:

$$
w_c = (X^c)^\top \big(X^c (X^c)^\top + \lambda_c I\big)^{-1} \big(Y_{:,c} - Q^{N}_{:,c}\big),\qquad
\lambda_c = \max\!\big(0.1\,\mathrm{tr}(X^c X^{c\top})/n,\ 10^{-12}\big)
$$

Swapping the query prior under the **old** Global-fitted weights is invalid: those weights approximate
$Y - Q^{\mathrm{Global}}$, not $Y - Q^{N}$. Caveat: M3 native support logits come from a model trained on the
same supports, so $Q^{N}$ may be over-confident on support and leave a small residual target; report this.

**Controlled comparison** (all on frozen M3, same supports, VAL rows, preprocessing and λ rule):

| ID | Score | Answers |
|---|---|---|
| A0 | M3 Native | reference decisions |
| A1 | Global prior + Ridge(z) | adapted-Global baseline |
| A2 | Global prior + Ridge(z, S₃, S₇, S₁₁) | current M3 + Shared; A2 − A1 = shared increment (old anchor) |
| A3 | Native M3 prior + Ridge(z) | native correction without evidence |
| A4 | Native M3 prior + Ridge(z, S₃, S₇, S₁₁) | **NASEC**; A4 − A3 = shared increment (native anchor) |

Report per K/seed/dataset: accuracy, macro-F1, balanced accuracy, per-class recall, paired Δ vs A0 and A3,
repairs/harms vs A0 with denominators, worst seed. Success requires A4 ≥ A0 without trading more repairs
than harms saved; a gain over M0 alone is not sufficient. Use only existing M3 activations where they exist;
any new forward pass requires explicit authorization.

## 7. Remaining scientific questions

1. Does native anchoring preserve M3 decisions on Kvasir K4/K16 while keeping BTMRI K4 gains?
2. How should the residual be regularized when native support confidence is near one (support reuse)?
3. Is low-K instability caused by unrepresentative support draws, by narrow support span, or by anchor quality?
4. Why does M3 Native beat M16 Native at K16 (2.38 pp) when matched readouts nearly erase the gap — pooling,
   interpolation, or fusion?
5. Is low-K grounding benefit image-independent because of optimization or capacity?
6. Do these findings hold on independent test cohorts and other datasets (patient-level splits)?

## 8. Important artifact paths

| Purpose | Path |
|---|---|
| M1–M3 code and protocol | `experiments/ccpl_parameter_efficient_v1/` (`pe_model.py`, `pe_train.py`, `EXPERIMENT_PROTOCOL.md`, `evaluation/`) |
| M3–M9 milestone archive | `docs/research_milestone_m3_m9/` |
| M10 / M11 / M12 | `experiments/ccpl_evidence_aware_mutual_correction_v1/`, `experiments/ccpl_global_guided_evidence_correction_v1/`, `experiments/ccpl_coverage_preserving_grounding_v1/` |
| M13-A / M13-B | `docs/ccpl_m13_research_comparison_v1/SUMMARY.md`; `experiments/ccpl_constrained_depth_routing_v1/`, `experiments/ccpl_coverage_constrained_attention_v1/` |
| Phase I-B | `docs/ccpl_incremental_evidence_utility_v1/` |
| GDP / P2 | `docs/ccpl_global_decision_preservation_p2_v1/` |
| P1 | `docs/ccpl_sequential_grounding_interaction_p1_v1/` |
| M15 | `docs/ccpl_conditional_grounding_interaction_m15_v1/` |
| M16 | `docs/ccpl_support_centered_latent_grounding_m16_v1/` (code `experiments/ccpl_support_centered_latent_grounding_m16_v1/code/m16_model.py`, `m16_reference.py`) |
| M17 (M16 backbone) | `docs/ccpl_final_classification_m17_v1/`; code `experiments/ccpl_final_classification_m17_v1/code/readout.py` |
| M17-E1 (M3 vs M16, BTMRI) | `docs/ccpl_final_classification_m17_e1_m3_v1/recovery_v2/` (authoritative M3 readouts) |
| M17-E3 (Kvasir) | `docs/ccpl_final_classification_m17_e3_kvasir_v1/`; scope record `experiments/ccpl_final_classification_m17_e3_kvasir_v1/derived/SCOPE_CHANGE.json` |
| BTMRI split provenance | `docs/BTMRI_GATE5_DATA_PROVENANCE.md`; clean VAL manifest `f0ebfa81…655be6` |

## 9. Restrictions for future sessions

- **Do not** reproduce BiomedCCPL, retrain M0–M17, re-evaluate historical checkpoints, regenerate activations
  or rerun GPU experiments to "check" archived numbers. Use the aggregated CSVs and reports above.
- **Do not** complete the descoped Kvasir M16 + Full M17 conditions.
- **Do not** read TEST, select hyper-parameters on VAL, or tune the ridge coefficient on VAL; a support-only
  cross-validated choice is the protocol-compliant alternative.
- **Do not** modify or delete historical result directories.
- **Do not** compare a new classifier only against historical M0; always compare against M3 Native and an
  adapted-Global control, with paired repairs/harms.
- **Do not** describe probe accuracy as information content, or claim generalization beyond BTMRI/Kvasir
  development VAL.
- Any new experiment (including NASEC) needs explicit user authorization and its own frozen protocol.
