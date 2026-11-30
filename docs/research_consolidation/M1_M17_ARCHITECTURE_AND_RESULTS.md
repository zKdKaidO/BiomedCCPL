# M1–M17: architecture evolution and consolidated results

This document records **what each model is** and **what it scored**. Interpretation lives in
[ESTABLISHED_FINDINGS.md](ESTABLISHED_FINDINGS.md); decisions live in
[FAILURES_AND_RESEARCH_DECISIONS.md](FAILURES_AND_RESEARCH_DECISIONS.md).

## 0. Reading conventions

| Convention | Meaning |
|---|---|
| **K** | Support images per class (few-shot budget). |
| Triplets `a / b / c` | K1 / K4 / K16 unless a table header says otherwise. |
| `mean ± SD` | Mean and **sample** SD over support seeds 1–3. |
| **BTMRI clean VAL** | Leakage-filtered Gate-5 development VAL, 4 classes, n = 1,106 rows (1,096 unique content hashes), manifest `f0ebfa81…655be6`. Repeatedly examined; **not** an independent test set. |
| **Kvasir official VAL** | 8 classes, n = 800. 0 exact train–VAL duplicates, but 61 dHash near-duplicate candidate pairs remain unresolved. |
| **TEST** | Never read by any M1–M17 study. The only TEST numbers in this archive are the historical released-code reproduction (§5), a different protocol. |
| **Native** | The model's own trained decision rule. |
| **Readout / M17** | New classifier coefficients fitted in closed form (ridge) on support features of a **frozen** backbone. No encoder, prompt, prototype, attention or grounding weight changes. |
| **Global** | Ungrounded path: frozen image embedding `z` scored against text built from the learned Stage-1 context. |
| **VGAP** | Visual-grounded text path (grounded class text scored against `z`). |
| **Combined** | Fixed 0.5 Global + 0.5 VGAP logit fusion (M8 and its descendants). |
| NA | Not available in the saved artifacts. |

All paths below are repository-relative. Many evidence directories under `docs/ccpl_*` and
`experiments/ccpl_*` exist in the local workspace but are **not yet committed** to Git; see the
[README](README.md#provenance-and-git-status).

## 1. Architecture lineage

```text
BiomedCLIP (frozen ViT-B/16 + PubMedBERT)
 └─ M0  released-code BiomedCCPL (two context branches, NEM, orthogonality)
     └─ M1  causal-only (remove non-causal branch, NEM, orthogonality)
         └─ M2  128-D two-head bottleneck cross-attention
             └─ M3  same network, staged training (10 ep. context → 40 ep. grounding)   ◀ preferred backbone
                 ├─ M4  visual-share ramp            ├─ M5 → M6 → M7  knowledge/description supervision
                 └─ M8  + Global path, fixed 0.5/0.5 logit fusion
                     ├─ M9   class-grouped gradient accumulation
                     ├─ M10  8-parameter support-conditioned router
                     ├─ M11  parallel Global-guided centred evidence correction
                     └─ M12  deterministic 14-token area pooling (1×1, 2×2, 3×3), no prototype learner
                         ├─ M13-A  constrained depth routing     ├─ M13-B  coverage-constrained attention
                         ├─ M14 / GDP (P2)  Global-decision-preservation hinge
                         │     └─ P1  layer-mask interventions on GDP checkpoints (no training)
                         ├─ M15-A multiplicative / M15-B additive conditional grounding
                         │     └─ M16  SLIG: support-centred latent interaction grounding
                         │           └─ M17  frozen-representation ridge readout (also applied to M15-A/B, GDP, M3)
                         └─ Phase I / I-B  CPU probes of saved M0 evidence (no training)
```

"Parent" means design relationship. M11–M16 continue from the **M10 epoch-10 Stage-1 endpoints** (tensors
reused, no router or grounding weights inherited), so their Global anchor is bit-identical to M8's.

## 2. Model registry

| ID | Parent | Key change (verified from reports) | Native score | Adapted params |
|---|---|---|---|---:|
| M0 | BiomedCLIP | Released BiomedCCPL: causal + non-causal context, 3 learned prototype pools, full-width attention; CE + SAR + NEM + orthogonality | grounded cosine | 14,782,464 |
| M1 | M0 | Remove non-causal context, NEM and orthogonality together; keep full-width causal path | grounded cosine | 7,692,288 |
| M2 | M1 | Replace three 768-D attention modules with two-head 128-D bottlenecks (394,368 each) | grounded cosine | 1,788,288 |
| **M3** | M2 | **Same network as M2.** Stage 1: 10 epochs, context only (3,072). Stage 2: 40 epochs, prototype learners (602,112) + attention (1,183,104) | grounded cosine | **1,788,288** |
| M4 | M3 | Ramp the visual share over the first five Stage-2 epochs | grounded cosine | 1,788,288 |
| M5 | M3 | Stage-1 SCCM/KDSP terms from filtered medical descriptions | grounded cosine | 1,788,288 |
| M6 | M5 | Differential-diagnosis description bank | grounded cosine | 1,788,288 |
| M7 | M3/M6 | Direct description supervision with gradient-conflict control | grounded cosine | 1,788,288 |
| M8 | M3 | Keep Stage-1 Global path; fixed `0.5·s_G + 0.5·s_V` | Combined | 1,788,288 |
| M9 | M8 | One sample per class per effective update (gradient accumulation), batch-one execution | Combined | 1,788,288 |
| M10 | M8 | 7 features + bias → bounded scalar router on disagreements | routed fusion | 1,788,296 |
| M11 | M8 / M10 Stage 1 | Parallel retrieval; `s_F = s_G + ρ·(e − mean_c e)` | Global + centred evidence | 1,788,288 |
| M12 | M8 / M10 Stage 1 | Exact area pooling on 1×1/2×2/3×3 grids → 14 tokens per stage; prototype learner removed | Combined | 1,186,176 |
| M13-A | M12 | Frozen eligibility rule selects visual depth triple; default = M12 | Combined | 1,186,176 |
| M13-B | M12 | Bound aggregation weights, mix toward fixed coverage (λ = 0.5) | Combined | 1,186,176 |
| M14 (GDP) | M12 | One-sided hinge `L_keep` on fused true-class margin where Global is correct | Combined | 1,186,176 |
| M15-A | M12 | `h' = h ⊙ (1 + a)`, `a = tanh(W_up GELU(W_down RMSNorm(U)))`, rank 16 | Combined | 1,259,904 |
| M15-B | M12 | `h' = h + RMS(h)·a` (additive control, same budget) | Combined | 1,259,904 |
| M16 (SLIG) | M15-A question / M12 backbone | Bounded text projection + support-centred evidence in a 16-D latent space; static + dynamic residual (§3) | Combined | 1,296,816 |
| M17 | frozen M16 (also M15-A/B, GDP, M3) | Closed-form ridge readout anchored on native Global softmax | Global prior + ridge residual | 0 backbone; C × 2,816 classifier coefficients |

Sources: [PARAMETER_COUNTS.csv](../../experiments/ccpl_parameter_efficient_v1/PARAMETER_COUNTS.csv) ·
[pe_model.py](../../experiments/ccpl_parameter_efficient_v1/pe_model.py) ·
[EXPERIMENT_PROTOCOL.md](../../experiments/ccpl_parameter_efficient_v1/EXPERIMENT_PROTOCOL.md) ·
[M10 SUMMARY](../../experiments/ccpl_evidence_aware_mutual_correction_v1/SUMMARY.md) ·
[M11 SUMMARY](../../experiments/ccpl_global_guided_evidence_correction_v1/SUMMARY.md) ·
[M12 SUMMARY](../../experiments/ccpl_coverage_preserving_grounding_v1/SUMMARY.md) ·
[M13 comparison](../ccpl_m13_research_comparison_v1/SUMMARY.md) ·
[GDP SUMMARY](../ccpl_global_decision_preservation_p2_v1/SUMMARY.md) ·
[M15 SUMMARY](../ccpl_conditional_grounding_interaction_m15_v1/SUMMARY.md) ·
[M16 ARCHITECTURE_DESIGN](../ccpl_support_centered_latent_grounding_m16_v1/ARCHITECTURE_DESIGN.md) ·
[M17 REPORT](../ccpl_final_classification_m17_v1/REPORT.md).

## 3. Key equations

**M3 native path** (exact specification in [CURRENT_DIRECTION_AND_AI_CONTEXT.md §2](CURRENT_DIRECTION_AND_AI_CONTEXT.md#2-exact-m3-architecture)):

```text
P_l   = PrototypeLearner_l(X_l)                 X_l: [B,196,768] patches after block l ∈ {3,7,11}; P_l: [B,14,768]
U_l   = CrossAttn_l(query = H_l[CLS], key/value = P_l)   2 heads, width 128 → 768; U_l: [B,C,768]
H_l'  = α·H_l + (1−α)·U_l                       only the CLS token is replaced; later text blocks see H_l'
s_c   = exp(τ) · ẑ(x)ᵀ t̂(x,c)                    t̂: projected, normalized final grounded CLS
```

**M8 fusion**: `s_F = 0.5·s_G + 0.5·s_V`, where `s_G` uses the Stage-1 context without grounding.

**M14 / GDP**: CE + SAR + `L_keep`, a one-sided hinge on the fused true-class margin, active only on
support presentations where Global is already correct.

**M15**: `M15-A: h' = h ⊙ (1+a)`; `M15-B: h' = h + RMS(h)·a`.

**M16 (SLIG)**, per grounding stage, elementwise products:

```text
r = sqrt(mean(H²) + 1e-5)          t = tanh(W_h (H / (r + |H|)))
q = U / sqrt(mean(U²) + 1e-5)      d = tanh(W_u (q − μ))         μ: support-mean reference buffer (per epoch)
static  = r · W_o (t ⊙ (1 + b))    dynamic = r · W_o (t ⊙ d)
H'      = H + static + dynamic     W_h, W_u: 768→16;  W_o: 16→768;  110,640 new parameters
```

**M17 readout** (per candidate class c, support matrix `X^c ∈ R^{n×d}`, `n = C·K`):

```text
Q      = softmax_c(native Global logits)                 support prior (uncalibrated)
G^c    = X^c X^cᵀ,   λ_c = max(0.1·tr(G^c)/n, 1e-12)
w_c    = X^cᵀ (G^c + λ_c I)^{-1} (Y[:,c] − Q[:,c])
score  = q_c(x) + x_cᵀ w_c
```

Feature blocks are support-centred (except `z`), L2-normalized and concatenated with scale `1/√(#blocks)`.
**D4 / "Shared"** = `[z, S3, S7, S11]` where `S_l` is the candidate-mean retrieved message; **C8 / "Full M17"** =
`[z, post-grounding CLS at L3, L7, L11]` per candidate; both 2,816-D. Code:
`experiments/ccpl_final_classification_m17_v1/code/readout.py`,
`experiments/ccpl_final_classification_m17_e1_m3_v1/recovery_v2/code/fit.py`,
`experiments/ccpl_final_classification_m17_e3_kvasir_v1/code/kv_fit.py`.

> **Classifier fitting is not backbone retraining.** M17 solves a linear system on stored support features.
> No SGD, epochs or backpropagation; every representation-generating weight is frozen. The support images,
> however, already shaped the backbone's prompts and grounding during its original training.

## 4. BTMRI results (clean VAL, n = 1,106, development only)

### 4.1 M0–M9, all five K (15 runs each; M0 has 11 matched runs)

| Model | K1 | K2 | K4 | K8 | K16 | 15-run mean | Avg per-K SD | Worst run |
|---|---|---|---|---|---|---:|---:|---:|
| M0 | 62.66 ± 1.01 | 70.71 ± 5.00 | 68.75 ± 1.22 | 77.58 (1 seed) | 79.57 (1 seed) | 69.41 (11 runs) | 2.41 | 61.57 |
| M1 | 58.47 ± 3.39 | 66.24 ± 6.29 | 53.13 ± 21.12 | 72.57 ± 1.85 | 79.93 ± 2.35 | 66.07 | 7.00 | 28.75 |
| M2 | 61.09 ± 5.50 | 65.55 ± 6.21 | 62.12 ± 8.93 | 78.84 ± 2.58 | 76.97 ± 10.27 | 68.92 | 6.70 | 51.81 |
| **M3** | 62.33 ± 4.16 | 68.90 ± 7.84 | 67.66 ± 2.45 | 78.63 ± 1.97 | **84.30 ± 1.62** | **72.36** | 3.61 | 57.87 |
| M4 | 51.36 ± 11.77 | 68.60 ± 10.70 | 68.57 ± 2.85 | 75.77 ± 1.61 | 84.27 ± 0.33 | 69.71 | 5.45 | 38.25 |
| M5 | 62.90 ± 8.14 | 68.23 ± 4.20 | 66.52 ± 3.72 | 79.51 ± 1.77 | 83.21 ± 3.16 | 72.07 | 4.20 | 54.61 |
| M6 | 60.76 ± 8.91 | 68.11 ± 8.34 | 63.83 ± 5.66 | 73.57 ± 10.08 | 84.09 ± 1.65 | 70.07 | 6.93 | 50.99 |
| M7 | 58.59 ± 1.37 | 66.91 ± 5.93 | 68.90 ± 3.90 | 72.69 ± 9.45 | 83.48 ± 2.23 | 70.11 | 4.58 | 57.32 |
| M8 | 61.97 ± 1.74 | 66.27 ± 7.51 | 69.86 ± 2.30 | 77.40 ± 0.89 | 82.07 ± 2.72 | 71.51 | 3.03 | 60.22 |
| M9 | 62.21 ± 2.56 | 67.30 ± 6.95 | 72.42 ± 7.15 | 76.58 ± 4.40 | 79.63 ± 5.27 | 71.63 | 5.27 | 60.22 |

M2 → M3 (same parameters, staged schedule): **+3.45 pp** over 15 matched pairs (11 wins, 1 tie, 3 losses).
Sources: [ALL_RUN_METRICS.csv](../../experiments/ccpl_parameter_efficient_v1/evaluation/ALL_RUN_METRICS.csv) ·
[raw_results_all_models.csv](../research_milestone_m3_m9/results/raw_results_all_models.csv) ·
[accuracy_comparison.csv](../research_milestone_m3_m9/results/accuracy_comparison.csv) ·
[stability_comparison.csv](../research_milestone_m3_m9/results/stability_comparison.csv) ·
[evaluation SUMMARY.md](../../experiments/ccpl_parameter_efficient_v1/evaluation/SUMMARY.md) (M3 − M2 row C).

### 4.2 M10–M13, all five K (native Combined unless stated)

| Model | K1 | K2 | K4 | K8 | K16 | 15-run mean | Avg per-K SD |
|---|---|---|---|---|---|---:|---:|
| Global anchor (= M8 Global) | 60.34 ± 2.92 | 67.15 ± 5.99 | 69.41 ± 3.98 | 73.51 ± 3.13 | 72.75 ± 6.25 | 68.63 | 4.45 |
| M10 routed | 61.39 ± 2.45 | 65.91 ± 7.71 | 69.89 ± 1.91 | 77.52 ± 1.13 | 82.04 ± 2.57 | 71.35 | 3.15 |
| M11 | 61.12 ± 2.73 | 67.03 ± 5.94 | 69.89 ± 4.82 | 75.05 ± 2.65 | 77.58 ± 5.63 | 70.13 | 4.35 |
| M12 | 60.07 ± 1.12 | 65.10 ± 7.16 | 73.27 ± 3.34 | 78.42 ± 2.31 | 80.68 ± 3.79 | 71.51 | 3.54 |
| M13-A (14/15 = M12) | 60.07 | 65.31 | 73.27 | 78.42 | 80.68 | 71.55 | 3.61 |
| M13-B | 59.10 ± 2.19 | 64.13 ± 8.04 | 71.04 ± 4.75 | 76.46 ± 2.73 | 83.24 ± 0.52 | 70.80 | 3.65 |

M13 per-K values recomputed on CPU from
`experiments/ccpl_coverage_constrained_attention_v1/ALL_RUN_METRICS.csv` and
`experiments/ccpl_constrained_depth_routing_v1/ALL_RUN_METRICS.csv`; means match
[M13 SUMMARY](../ccpl_m13_research_comparison_v1/SUMMARY.md). M10 routed equals M8 fixed fusion when the router
abstains; its fixed path reproduces M8 exactly.

### 4.3 M12 descendants and M17 readouts, K1 / K4 / K16 (9 runs each)

| Model / readout | K1 | K4 | K16 | 9-run mean | Source |
|---|---|---|---|---:|---|
| Native Global (shared anchor) | 60.34 ± 2.92 | 69.41 ± 3.98 | 72.75 ± 6.25 | 67.50 | M17 MAIN_ACCURACY |
| M3 Native | 62.33 ± 4.16 | 67.66 ± 2.45 | **84.30 ± 1.62** | 71.43 | E1 recovery_v2 |
| M8 | 61.97 ± 1.74 | 69.86 ± 2.30 | 82.07 ± 2.72 | 71.30 | M16 AGGREGATED_METRICS |
| M12 | 60.07 ± 1.12 | 73.27 ± 3.34 | 80.68 ± 3.79 | 71.34 | GDP SUMMARY |
| GDP (M14) | 61.03 ± 1.82 | 71.07 ± 2.77 | 82.01 ± 1.49 | 71.37 | GDP SUMMARY |
| M15-A | 61.15 ± 2.97 | 72.78 ± 3.00 | 81.89 ± 2.34 | 71.94 | M16 SUMMARY |
| M15-B | 60.43 ± 2.91 | 70.86 ± 3.22 | 80.68 ± 3.13 | 70.66 | M16 SUMMARY |
| M16 Native | 60.61 ± 2.64 | 72.60 ± 2.59 | 81.92 ± 4.41 | 71.71 | M16 SUMMARY |
| Global ridge (E4/C4, unanchored) | 59.19 ± 2.67 | 72.00 ± 6.15 | 82.43 ± 1.44 | 71.21 | E1 recovery_v2 |
| Global anchored ridge (E5/C5) | 61.97 ± 1.86 | 71.82 ± 4.28 | 81.65 ± 0.55 | 71.81 | E1 recovery_v2 |
| **M3 + Shared (E6/D4)** | 62.18 ± 2.06 | 72.88 ± 4.33 | **84.33 ± 1.20** | **73.13** | E1 recovery_v2 |
| M3 + Full M17 (E9/C8) | 62.24 ± 2.09 | 72.85 ± 4.30 | 84.18 ± 1.18 | 73.09 | E1 recovery_v2 |
| M16 + Shared (E6/D4) | 61.97 ± 2.19 | 72.30 ± 4.36 | 84.03 ± 0.38 | 72.76 | E1 recovery_v2 |
| M16 + Full M17 (E9/C8) | 62.36 ± 1.09 | 72.88 ± 2.71 | 83.79 ± 0.50 | 73.01 | M17 REPORT |

The Global anchor, its ridge fits (E4, E5) and their priors are identical for M3 and M16 (verified in
`GLOBAL_AUDIT.csv`). E1's top-level [REPORT.md](../ccpl_final_classification_m17_e1_m3_v1/REPORT.md) marks
all M3 readouts NA ("BLOCKED"); those were later produced by the recovery pass in
[recovery_v2/](../ccpl_final_classification_m17_e1_m3_v1/recovery_v2/MAIN_ACCURACY.csv), which is the
authoritative source for M3 readout numbers.

**Same-backbone classifier gains on BTMRI** (paired, pp):

| Contrast | K1 | K4 | K16 |
|---|---:|---:|---:|
| M3 + Shared − M3 Native | −0.15 | **+5.21** | +0.03 |
| M3 + Full M17 − M3 Native | −0.09 | +5.18 | −0.12 |
| M16 + Full M17 − M16 Native | +1.75 | +0.27 | +1.87 |
| Adapted Global, E5 − native Global (both backbones) | +1.63 | +2.41 | +8.89 |
| M3 shared increment, E6 − E5 | +0.21 | +1.05 | +2.68 |
| M16 shared increment, E6 − E5 | +0.00 | +0.48 | +2.38 |
| M16 grounded increment, E9 − E5 | +0.39 | +1.05 | +2.14 |

Sources: [ATTRIBUTION_SUMMARY.csv](../ccpl_final_classification_m17_e1_m3_v1/recovery_v2/ATTRIBUTION_SUMMARY.csv) ·
[REPAIR_HARM.csv](../ccpl_final_classification_m17_e1_m3_v1/recovery_v2/REPAIR_HARM.csv).
M3 Full M17 versus M3 Native repairs/harms per seed: 63/64 (K1), 145.3/88 (K4), 53/54.3 (K16). The K4 gain
is driven by two seeds (+9.31, +8.68 pp) and one loss (−2.44 pp).

## 5. Historical M0 references (different protocols, do not mix)

| Reference | Split | K1 | K2 | K4 | K8 | K16 | Source |
|---|---|---|---|---|---|---|---|
| Paper-reported BiomedCCPL BTMRI | official TEST | 71.64 | 77.64 | 84.45 | 93.90 | 96.37 | paper, via `DATASET_K_SUMMARY.csv` |
| Local released-code reproduction | official TEST, last epoch | 66.71 | 69.83 | 75.73 | 69.11 | 83.27 | `experiments/ccpl_full_learning_curve_analysis_v1/DATASET_K_SUMMARY.csv` |
| M0 on clean VAL (matched to M1–M3) | BTMRI clean VAL | 62.66 | 70.71 | 68.75 | 77.58* | 79.57* | §4.1 |
| M0 (Phase I native, seed 1) | BTMRI clean VAL | 61.6 | NA | 68.1 | NA | 75.5 | [Phase I-B README](../ccpl_incremental_evidence_utility_v1/README.md) |
| M0 Kvasir (cep_t1, matched) | Kvasir official VAL | 59.50 | 66.29 | 66.17 | 77.04 | 81.46 | §6 |

\* one seed. The original Gate-5 data audit found exact byte-hash overlaps between official train/val/test
partitions (train/test 77 groups), which is why all M1–M17 work uses the filtered split; see
[BTMRI_GATE5_DATA_PROVENANCE.md](../BTMRI_GATE5_DATA_PROVENANCE.md).

## 6. Kvasir results (M17-E3, official VAL, n = 800, development only)

| Method | K1 | K2 | K4 | K8 | K16 | Mean 5 K | Mean K1–K4 |
|---|---|---|---|---|---|---:|---:|
| Native Global (shared Stage-1) | 61.21 ± 7.37 | 65.75 ± 1.02 | 69.08 ± 2.22 | 74.17 ± 1.01 | 74.96 ± 1.28 | 69.03 | 65.35 |
| M0 (historical, not re-run) | 59.50 ± 3.78 | 66.29 ± 1.58 | 66.17 ± 16.53 | 77.04 ± 4.28 | 81.46 ± 2.20 | 70.09 | 63.99 |
| **M3 Native** | 60.54 ± 5.44 | 65.25 ± 4.34 | **74.75 ± 2.41** | 76.17 ± 3.00 | **82.42 ± 2.87** | **71.83** | 66.85 |
| M3 + Shared (D4) | 63.42 ± 6.53 | 66.79 ± 0.64 | 72.29 ± 2.56 | 77.17 ± 0.26 | 80.00 ± 0.94 | 71.93 | 67.50 |
| M16 Native (0.5 G + 0.5 grounded) | 62.08 ± 6.50 | 66.21 ± 2.24 | 70.54 ± 4.25 | 78.62 (seed 1) | descoped | NA | 66.28 |
| M16 + Full M17 (C8) | 62.17 ± 6.48 | 67.38 ± 0.12 | 70.42 ± 2.69 | 77.12 (seed 1) | descoped | NA | 66.65 |

**Same-backbone classifier change on Kvasir** (mean repairs / harms per seed vs the method's own native):

| Contrast | K1 | K2 | K4 | K8 | K16 |
|---|---|---|---|---|---|
| M3 + Shared − M3 Native | +2.88 (108/85) | +1.54 (97/85) | **−2.46 (62/82)** | +1.00 (64/56) | **−2.42 (35/55)** |
| M16 + Full − M16 Native | +0.08 (28/27) | +1.17 (42/33) | −0.12 (41/42) | −1.50 (s1 only) | NA |

Native means/SDs computed on CPU from
[NATIVE_DIAGNOSTICS.csv](../ccpl_final_classification_m17_e3_kvasir_v1/NATIVE_DIAGNOSTICS.csv); readout rows from
[MAIN_ACCURACY.csv](../ccpl_final_classification_m17_e3_kvasir_v1/MAIN_ACCURACY.csv) and
[REPAIR_HARM_SUMMARY.csv](../ccpl_final_classification_m17_e3_kvasir_v1/REPAIR_HARM_SUMMARY.csv).
M3 Native 5-K mean (71.83) is computed here from the per-K means; it is not printed in the E3 report.

**Scope change.** On 2026-11-30 the user stopped M16 + Full M17 after K8 seed 1 (record:
`experiments/ccpl_final_classification_m17_e3_kvasir_v1/derived/SCOPE_CHANGE.json`). 25 of 30 planned
method-conditions ran; M3 vs M16 is comparable only for K1–K4. The interrupted K8 seed-2 run is unused.
**These conditions must not be completed retroactively.**

**Kvasir caveats.** The ridge coefficient (0.1) and feature recipe were fixed from BTMRI, not tuned on Kvasir.
61 near-duplicate train–VAL candidates (dHash) remain, so E3 is development evidence. M3 + Shared beats M0 in
only 6 of 15 seed pairs (8 losses); its +1.84 pp mean over M0 is driven by M0's K4 seed-3 collapse (47.13%).

## 7. Unmatched protocols and comparability notes

- BTMRI tables §4 share data, split, supports and VAL rows; Kvasir §6 shares supports and VAL rows with M0.
- M3 Native is a **single grounded path**; M8–M16 native is **0.5 Global + 0.5 VGAP**. "Native" comparisons
  across this boundary mix backbone and scoring rule.
- M17 readouts use support features of checkpoints trained on those same supports.
- Phase I / I-B and P2 probe numbers (nearest-centroid accuracies) are **diagnostic readouts**, not models,
  and are reported in [ESTABLISHED_FINDINGS.md](ESTABLISHED_FINDINGS.md).
- Macro-F1 and balanced accuracy are in each source report; this file reports accuracy only.
