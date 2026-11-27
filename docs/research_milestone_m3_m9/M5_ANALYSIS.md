# M5 — Knowledge-Guided Two-Stage Adaptation

**Role in the milestone:** the **medical-knowledge research reference**. M5 is the strongest of the knowledge experiments (M5, M6, M7) by mean accuracy. It does **not** establish a reliable improvement over M3.

| | |
|---|---|
| Experiment directory | [`experiments/ccpl_knowledge_guided_v1`](../../experiments/ccpl_knowledge_guided_v1) |
| Model code | [`kg_model.py`](../../experiments/ccpl_knowledge_guided_v1/kg_model.py) (`KnowledgeGuidedCCPL`, a subclass of M3's `SingleBranchCCPL`) |
| Training / common | [`kg_train.py`](../../experiments/ccpl_knowledge_guided_v1/kg_train.py), [`kg_common.py`](../../experiments/ccpl_knowledge_guided_v1/kg_common.py), [`prepare_bank.py`](../../experiments/ccpl_knowledge_guided_v1/prepare_bank.py) |
| Protocol / summary | [`EXPERIMENT_PROTOCOL.md`](../../experiments/ccpl_knowledge_guided_v1/EXPERIMENT_PROTOCOL.md), [`SUMMARY.md`](../../experiments/ccpl_knowledge_guided_v1/SUMMARY.md) |
| Knowledge bank (M5) | [`research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json`](../../research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json) (sha256 `c254234c…`), selection recorded in [`MEDICAL_BANK_MANIFEST.json`](../../experiments/ccpl_knowledge_guided_v1/MEDICAL_BANK_MANIFEST.json) |
| Knowledge bank (M6, preserved resource) | [`research/discriminative_medical_bank_v1/`](../../research/discriminative_medical_bank_v1) (sha256 `085a8ab9…`) |
| Per-epoch supervision log | [`KNOWLEDGE_SUPERVISION.csv`](../../experiments/ccpl_knowledge_guided_v1/KNOWLEDGE_SUPERVISION.csv) |
| Paired predictions | [`evaluation/predictions/`](../../experiments/ccpl_knowledge_guided_v1/evaluation/predictions) |

---

## A. Research motivation

M3's learned context is a 4×768 prompt optimised by CE on a handful of augmented images. At K = 1 it sees 4 images. Nothing in that objective says what the classes *mean* medically.

M5 asked a narrow question. If the Stage-1 context is pulled toward a **fixed bank of class-specific radiological descriptions**, does the frozen context become a better starting point for Stage-2 grounding?

The intended effects were:

- regularise low-shot context learning, through **SCCM**;
- add a label-free soft target from the knowledge bank, through **KDSP**, via a frozen-feature "teacher".

The architecture, inference path and Stage 2 are exactly M3's. Knowledge acts **only during Stage 1** and **only on the context**.

## B. Complete architecture

```mermaid
flowchart LR
    subgraph S1["Stage 1 (epochs 1-10): context only, grounding off"]
        X1["image x"] --> Z1["frozen ViT -> z(x)  B x 512"]
        C1["ctx 4 x 768 (trainable)"] --> T1["frozen BERT -> t_G(c)  C x 512"]
        Z1 --> S1L["s_G = beta z t_G^T"]
        T1 --> S1L
        BANK["Medical bank m_cj<br/>4 classes x 6 descriptions x 512<br/>(frozen BiomedCLIP text, buffer)"] --> MEAN["m_c = norm(mean_j m_cj)"]
        MEAN -- "SCCM: 0.5 ||t_c - m_c||^2" --> T1
        BANK --> TEA["Teacher (detached, label-free)<br/>per-image MAD filter over sims z.m_cj<br/>-> teacher logits"]
        Z1 --> TEA
        TEA -- "KDSP: KL(p_teacher || p_student)" --> S1L
    end
    subgraph S2["Stage 2 (epochs 11-50): exactly M3 Stage 2"]
        CF["ctx frozen"] --> GR["grounded text t_V(x,c)<br/>PL + bottleneck attention at blocks 3/7/11"]
        GR --> S2L["s_V = beta z t_V^T ; CE + SAR"]
    end
    S1 --> S2
```

| Component | M5 | Inherited / changed |
|---|---|---|
| Vision and text encoders | frozen BiomedCLIP | inherited (M3) |
| Context | 4 × 768 = 3,072, trained in Stage 1 | inherited; **Stage-1 objective changed** |
| Prototype learners, bottleneck attention | 1,785,216, trained in Stage 2 | inherited, unchanged |
| Medical bank | `[4, 6, 512]` non-persistent buffer; never saved and never used at inference | **new** (training-only) |
| Teacher | no parameters; detached per-image MAD-filtered description mean | **new** (training-only) |
| Inference | plain M3 grounded forward; the evaluation builds `SingleBranchCCPL('M3')` without the bank | inherited |

**Is knowledge directly available to VGAP?** **No.** The bank is used only in the Stage-1 ungrounded loss. In Stage 2 and at inference, the prototype learners and cross-attention see only the frozen context, the class names and the image. Knowledge can influence grounding only **indirectly**, through the context values reached at the end of Stage 1.

## C. Mathematical formulation (as implemented in `kg_model.py`)

Let `m_cj ∈ R^512` be the L2-normalised frozen BiomedCLIP text embedding of description `j` of class `c` (J = 6). Then:

$$\bar m_c = \mathrm{norm}\Big(\tfrac{1}{J}\textstyle\sum_j m_{cj}\Big)$$

**Stage 1 student.** As in M3, `s_G(x,c) = β z(x)ᵀ t_G(c)`.

**SCCM.** This is semantic class-centre matching on the context-generated class text:

$$\mathcal L_{\text{SCCM}} = \frac{1}{C}\sum_c \tfrac12\,\lVert t_G(c) - \bar m_c\rVert_2^2$$

**Teacher with MAD-based description selection.** It is per image and per class, label-free and fully detached:

$$\sigma_{cj}(x)=z(x)^\top m_{cj},\qquad \tilde\sigma_c=\mathrm{median}_j\,\sigma_{cj},\qquad \mathrm{MAD}_c=\mathrm{median}_j\lvert\sigma_{cj}-\tilde\sigma_c\rvert$$

$$\mathcal J_c(x)=\{\,j:\ \lvert\sigma_{cj}-\tilde\sigma_c\rvert\le 3\cdot1.4826\cdot\mathrm{MAD}_c\,\}$$

The selection falls back to all J descriptions if J < 3, if MAD = 0, or if the kept set is empty.

$$u_c(x)=\mathrm{norm}\Big(\tfrac{1}{|\mathcal J_c|}\textstyle\sum_{j\in\mathcal J_c} m_{cj}\Big),\qquad s^{T}(x,c)=\beta\, z(x)^\top u_c(x),\qquad p^{T}=\mathrm{softmax}(s^{T}/T)$$

**KDSP.** This is knowledge-distilled soft prediction, with T = 1 and `batchmean`:

$$\mathcal L_{\text{KDSP}} = \mathrm{KL}\big(p^{T}\,\Vert\,\mathrm{softmax}(s_G/T)\big)$$

**Stage-1 loss.** The coefficients are fixed and were not tuned:

$$\mathcal L_1=\mathrm{CE}(s_G,y)+\mathrm{SAR}+1.0\cdot\mathcal L_{\text{SCCM}}+0.5\cdot\mathcal L_{\text{KDSP}}$$

**Stage 2.** This is M3 Stage 2 exactly: `L_2 = CE(s_V, y) + SAR`, with the context frozen.

**Gradient flow.**
- SCCM sends gradients to the context through `t_G`.
- KDSP sends gradients only through the student logits `s_G`, into the context.
- The teacher (`z` detached, bank buffer) receives no gradient.
- The image encoder is frozen.

**Class-specific versus shared knowledge.** The source bank contains:
- class-specific `S_specific` diagnostic descriptions;
- shared pools: modality 10, anatomy 16, shared diagnostic context 12, tumor-group 7, for 45 shared entries in total.

M5 uses **only** the 24 class-specific descriptions. Shared descriptions would pull all class centres toward the same point and could not discriminate. Their exclusion is recorded in `MEDICAL_BANK_MANIFEST.json`.

## D. Training protocol

Everything not listed here is identical to M3 ([M3_ANALYSIS.md §D](M3_ANALYSIS.md#d-training-protocol)): split, supports, seeds, initial tensors, augmentation stream, SGD (0.0025 / 0.9 / 5e-4), 1-epoch warm-up + cosine without restart, batch 1, 50 epochs, 200·K updates, and final-checkpoint-only evaluation.

| Item | M5 value |
|---|---|
| Stage 1 | epochs 1–10, 40·K updates, `CE + SAR + 1.0·SCCM + 0.5·KDSP` |
| Stage 2 | epochs 11–50, 160·K updates, `CE + SAR`, context frozen, no medical path |
| Bank | 24 descriptions (6 per class). Text used verbatim; status `plausible_qualified_wording_self_reviewed_not_expert_validated` |
| Bank encoding | frozen BiomedCLIP `encode_text`, L2-normalised. Matches the pre-existing cache (minimum cosine 0.99999988) |
| Teacher | label-free; MAD k = 3, scale 1.4826; T = 1 |
| Inference | M3 grounded forward; bank not loaded |
| Audit | PASS, 0 discrepancies. Initial tensors, augmentation stream and support verified identical to M3's sealed records |

## E. Quantitative results (development VAL)

### Accuracy (%)

<!-- BEGIN:ACC_M5 -->
| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD | Worst seed |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 63.20 | 54.61 | 70.89 | **62.90** | 8.14 | 54.61 |
| 2 | 71.43 | 69.80 | 63.47 | **68.23** | 4.20 | 63.47 |
| 4 | 62.39 | 69.62 | 67.54 | **66.52** | 3.72 | 62.39 |
| 8 | 79.29 | 77.85 | 81.37 | **79.51** | 1.77 | 77.85 |
| 16 | 79.57 | 85.17 | 84.90 | **83.21** | 3.16 | 79.57 |
| All 15 | | | | **72.07** | avg per-K **4.20** | 54.61 |
<!-- END:ACC_M5 -->

### Macro-F1 (%)

<!-- BEGIN:F1_M5 -->
| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD | Worst seed |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 56.96 | 49.04 | 66.17 | **57.39** | 8.57 | 49.04 |
| 2 | 71.54 | 64.31 | 61.14 | **65.66** | 5.33 | 61.14 |
| 4 | 62.75 | 65.45 | 63.23 | **63.81** | 1.44 | 62.75 |
| 8 | 78.32 | 75.77 | 80.62 | **78.24** | 2.42 | 75.77 |
| 16 | 79.33 | 84.53 | 84.78 | **82.88** | 3.08 | 79.33 |
| All 15 | | | | **69.60** | avg per-K **4.17** | 49.04 |
<!-- END:F1_M5 -->

### Balanced accuracy (%)

<!-- BEGIN:BA_M5 -->
| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD | Worst seed |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 62.62 | 54.03 | 69.26 | **61.97** | 7.64 | 54.03 |
| 2 | 70.90 | 68.09 | 62.55 | **67.18** | 4.25 | 62.55 |
| 4 | 61.78 | 68.20 | 66.28 | **65.42** | 3.29 | 61.78 |
| 8 | 78.66 | 76.74 | 80.64 | **78.68** | 1.95 | 76.74 |
| 16 | 79.10 | 84.54 | 84.73 | **82.79** | 3.20 | 79.10 |
| All 15 | | | | **71.21** | avg per-K **4.07** | 54.03 |
<!-- END:BA_M5 -->

### Per-class recall (%, mean of 3 seeds)

<!-- BEGIN:PCR_M5 -->
| K | Glioma | Meningioma | Pituitary | Normal |
|---|---:|---:|---:|---:|
| 1 | 57.95 | 40.78 | 61.38 | 87.77 |
| 2 | 51.52 | 49.67 | 79.08 | 88.44 |
| 4 | 80.56 | 24.58 | 66.32 | 90.24 |
| 8 | 79.42 | 54.64 | 88.97 | 91.69 |
| 16 | 79.55 | 73.73 | 85.06 | 92.82 |
<!-- END:PCR_M5 -->

### Matched comparison with M3 (same K, seed, support, initial tensors, augmentation stream)

<!-- BEGIN:MATCHED_M5M3 -->
| Contrast | Metric | n | Mean Δ (pp) | Median Δ | Win / tie / loss | ΔK1 | ΔK2 | ΔK4 | ΔK8 | ΔK16 |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| M5-M3 | accuracy | 15 | -0.29 | 0.27 | 8/0/7 | 0.57 | -0.66 | -1.15 | 0.87 | -1.08 |
| M5-M3 | macro_f1 | 15 | -1.95 | -1.11 | 6/0/9 | -3.12 | -2.42 | -3.28 | 0.21 | -1.16 |
| M5-M3 | balanced_accuracy | 15 | -0.55 | -0.41 | 7/0/8 | 0.44 | -0.96 | -1.73 | 0.67 | -1.17 |
<!-- END:MATCHED_M5M3 -->

### Knowledge supervision and teacher reliability (Stage 1, stored `KNOWLEDGE_SUPERVISION.csv`)

| K | Teacher accuracy on augmented supports (%) | Student Stage-1 train accuracy (%) | Weighted SCCM share of loss | Weighted KDSP share of loss | Descriptions kept (of 6) |
|---|---:|---:|---:|---:|---:|
| 1 | 61.7 | 60.0 | 12.9 % | 24.8 % | 5.68 (min 4) |
| 2 | 59.6 | 65.0 | 12.1 % | 20.6 % | 5.66 (min 4) |
| 4 | 50.0 | 58.1 | 12.1 % | 19.7 % | 5.69 (min 4) |
| 8 | 51.9 | 61.2 | 9.0 % | 20.0 % | 5.69 (min 4) |
| 16 | 51.4 | 60.5 | 8.8 % | 18.1 % | 5.71 (min 4) |
| All | **54.9** | **61.0** | | | |

Teacher accuracy is measured against support labels for monitoring only. The labels are never used by the teacher. Chance is 25 %.

### Failure indicators

| Run | Final-5-epoch train CE | VAL accuracy | Largest predicted-class share | Median grounded margin | Mean inter-class SD | Notes |
|---|---:|---:|---:|---:|---:|---|
| K1 seed 1 | **1.32** (flagged) | 63.20 | 53.9 % | **0.04** | **0.06** | glioma recall 3.4 %, meningioma 93.7 % |
| K1 seed 3 | **1.25** (flagged) | 70.89 | 38.6 % | **0.08** | **0.09** | meningioma recall 20.0 % |
| K1 seed 2 | 0.35 | 54.61 | 59.0 % | 1.83 | 2.01 | glioma 98.9 %, meningioma 8.6 %, pituitary 22.8 % |

Margins are computed from the stored M5 prediction logits ([`results/logit_margin_comparison.csv`](results/logit_margin_comparison.csv)). Every VAL image of K1 seeds 1 and 3 has a top-1 − top-2 margin below 0.5. That is **severe logit compression without single-class collapse**.

<!-- BEGIN:MARGINS_M5 -->
| Model | K | Global median margin | Grounded / VGAP median margin | Combined median margin | Global inter-class SD | Grounded / VGAP inter-class SD | Combined inter-class SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| M5 | 1 | NA | 0.65 | — | NA | 0.72 | — |
| M5 | 2 | NA | 2.47 | — | NA | 3.05 | — |
| M5 | 4 | NA | 1.20 | — | NA | 2.04 | — |
| M5 | 8 | NA | 2.39 | — | NA | 2.97 | — |
| M5 | 16 | NA | 2.64 | — | NA | 3.29 | — |
<!-- END:MARGINS_M5 -->

### Parameters and cost

| Item | Value |
|---|---:|
| Trainable parameters | 1,788,288: Stage 1 3,072, Stage 2 1,785,216; 0 added |
| Updates / presentations | 18,600 / 18,600 |
| Training (15 runs) | 26.7 min |
| Evaluation (15 checkpoints) | 937 s |
| Peak training GPU allocation | 1,521.8 MiB |

## F. Mechanism analysis

1. **No reliable gain over M3.**
   - Accuracy: M5 − M3 = −0.29 pp mean, +0.27 median, 8 wins / 7 losses.
   - Macro-F1: −1.95 pp, 6 / 9.
   - Balanced accuracy: −0.55 pp, 7 / 8.
   - The matched SD of the differences is 5.0 pp, so the M5 mean is statistically indistinguishable from M3.
   - M5's apparent "second place" by mean accuracy (72.07) is driven by K8 (+0.87) and by K1 seed 3 (70.89, +13.0 over M3 K1 seed 3).
2. **Accuracy hides a class trade-off.**
   - The M5 Accuracy − Macro-F1 gap is 2.47 pp, against M3's 0.81 pp. M5 more often predicts some classes and neglects others.
   - At K1: meningioma recall +15.6 pp, normal +13.5 pp, glioma −22.0 pp.
   - At K4: meningioma recall 24.6 % against M3's 50.6 % (−26.0 pp).
   - Knowledge did not uniformly help the hard Glioma–Meningioma pair. It moved the error between them.
3. **Teacher limitations.**
   - The label-free teacher averages 54.9 % on augmented supports and falls with K: 61.7 % at K1 to about 51 % at K≥4.
   - From K2 on it is below the student's own Stage-1 training accuracy.
   - KDSP therefore distils a target that is often *less* accurate than the student. Its weighted share is 18–25 % of the Stage-1 loss.
   - *Plausible, not established:* the KDSP term acts more as a regulariser toward a frozen-feature prior than as a source of extra discriminative information.
4. **Low-shot compression.**
   - The two flagged K1 runs (seeds 1 and 3) end Stage 2 with grounded logits compressed to median margins 0.04–0.08, while their argmax still reaches 63–71 %.
   - Training CE near ln 4 together with almost-flat logits suggests that the grounded path learned only a *very small* class-dependent offset. Two explanations remain open: knowledge-pulled class centres that are too close together, or the M3 Stage-2 optimisation failing to separate them.
   - The stored logs cannot distinguish these. **Unverified.**
5. **Why the knowledge cannot act at inference.**
   - The bank is never shown to the grounding modules.
   - Any medical "evidence" must be compressed into 3,072 context values that are frozen before grounding starts.
   - This is a structural limitation of the M5 design, not a tuning problem. It motivates the knowledge-as-query direction ([NEXT_RESEARCH_DIRECTION.md](NEXT_RESEARCH_DIRECTION.md)).

## G. Limitations and unresolved questions

| Type | Statement |
|---|---|
| Verified | Knowledge losses active only in Stage 1 and finite; bank fixed; teacher never empty (≥ 4 of 6 kept); identical initial tensors, supports and augmentation to M3; all metrics above |
| Plausible interpretation | KDSP behaves as a weak, sometimes misleading prior because the teacher is less accurate than the student |
| Unsupported hypothesis | That a *better* bank or larger coefficients would turn M5 into a reliable improvement. M6 (better-sourced discriminative bank, same mechanism) scored *lower* (70.07) |
| Missing evidence | No ablation separates SCCM from KDSP; no shared-context capacity measurement; no attention or prototype inspection; no TEST result |

Additional limits:
- 6 descriptions per class, self-reviewed and not expert-validated.
- MAD on 6 items removes only about 0.3 descriptions per class.
- Plane, sequence and contrast of each BTMRI slice are unknown, so many described findings may be invisible in a given image.

## H. Final research decision

**Retain M5 as the knowledge reference, not as an architecture to extend.**

**What to keep:**
- the bank construction and provenance discipline, including class-specific versus shared separation, verbatim text and a frozen encoding;
- the M5 and M6 banks themselves;
- the evidence that *knowledge-as-teacher on the context* does not reliably help.

**What not to inherit:**
- the Teacher (KDSP);
- MAD teacher selection;
- SCCM on a shared context;
- any further tuning of their coefficients.

The preserved banks, M5's bank and especially M6's discriminative bank ([`research/discriminative_medical_bank_v1`](../../research/discriminative_medical_bank_v1), built differential-diagnosis-first from six open-access sources), are kept as resources for testing *alternative* knowledge-grounding mechanisms. One candidate is knowledge-conditioned queries for visual grounding. That remains an **unverified future hypothesis**.
