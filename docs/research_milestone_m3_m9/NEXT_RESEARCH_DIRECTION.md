# Research Decisions and Future Direction

This document records the decisions taken at the M3–M9 milestone and states the next research question. **It does not implement M10 or any new architecture, and no follow-up experiment was launched.**

## 1. Primary goals

1. **Accurate** few-shot medical image classification. Development-VAL mean accuracy is the primary metric; Macro-F1 and Balanced Accuracy are always reported alongside.
2. **Stable** classification across seeds and shot counts: low per-K SD, an acceptable worst seed, and monotone behaviour in K.
3. **Parameter-efficient** adaptation of a frozen biomedical vision–language model.

## 2. Retain

| Decision | Evidence |
|---|---|
| **M3 as the accuracy reference** | Highest mean accuracy (72.36); every new method reports matched (K, seed) differences against M3 ([M3_ANALYSIS.md](M3_ANALYSIS.md)) |
| **M8 as the preferred architecture reference** | Lowest SD (3.03); best worst run (60.22); monotone in K; collapse-safe Global anchor; diagnosable Global/VGAP/Combined outputs ([M8_ANALYSIS.md](M8_ANALYSIS.md)) |
| **Parameter-efficient adaptation** | 1.79 M trainable parameters (12.1 % of M0) reaches M0-level accuracy (M3 − M0 = −0.44 pp, 6/5 on 11 matched pairs) |
| **Global–Local complementarity** | At every K, many images are correct on only one path; the oracle G ∨ V accuracy is 72.8–88.5 %, against 71.5 % for Combined; R_repair reaches 0.54 at K16 |
| **The existing medical knowledge banks** | The M5 bank ([`research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json`](../../research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json)) and the M6 discriminative bank ([`research/discriminative_medical_bank_v1`](../../research/discriminative_medical_bank_v1)) are preserved unchanged, with provenance |
| **Two-stage training with a frozen context** | Stable across M3, M5, M8 and M9; context verified bit-exact in Stage 2 |
| **Evaluation discipline** | Final checkpoint only; store Global and grounded logits separately; report margins, compression, collapse and per-class recall |

## 3. Deprioritise

| Item | Reason |
|---|---|
| Repeating original CCPL reproduction | Paper-equivalence is not resolvable from available evidence (integrity gate); M0 matched runs already exist |
| Progressive grounding schedules (M4-style) | −2.65 pp against M3 (5/10); K1 SD 11.77 |
| Repeated Teacher-loss tuning (SCCM/KDSP coefficients, MAD variants) | Teachers are weaker than the students (54.9 % and 44.3 %); a better bank (M6) did worse; no reliable gain over M3 |
| Gradient-projection sweeps (M7-style ρ, projection rules) | The cap was active in 80 % of steps; −2.25 pp against M3 |
| Default inheritance of M9 class-balanced accumulation | No mean gain over M8 (+0.12 pp); worse SD (5.27) and K16; confounded with a 75 % update reduction |
| Indiscriminate capacity increases | M1 (7.7 M) was worse than M2/M3 (1.79 M); capacity is not the bottleneck |
| Hyperparameter sweeps without a mechanism-based hypothesis | Seed variance (SD 3–7 pp) swamps sub-2-pp differences; VAL is already reused for development |

## 4. The next research question

> **Can medical knowledge provide discriminative queries that guide visual grounding toward useful class-specific evidence, rather than acting as a Teacher or an auxiliary classification target?**

**Status: unverified future hypothesis.** It is supported only indirectly by the failure analysis. It has not been implemented or tested.

### 4.1 Why this question follows from the evidence

- In M5–M7, knowledge **never reached the grounding modules**. It only shaped 3,072 context values, which were then frozen ([FAILURE_ANALYSIS.md §D](FAILURE_ANALYSIS.md#d-knowledge-transfer-limitations)).
- The dominant error is **glioma versus meningioma** at K ≤ 4 ([§C2](FAILURE_ANALYSIS.md#c2-gliomameningioma-confusion)). The discriminating findings are spatial and local: intra- versus extra-axial location, dural attachment and infiltrative margins. These are exactly the kind of evidence that a local query could retrieve.
- In M3 and M8, the grounding query is the **class-name text CLS token**. That token carries no description of what to look for.
- M8 provides a safe test bed:
  - a frozen, reproducible Global path, bit-identical across M8 and M9;
  - a VGAP path whose contribution can be measured as preservation or repair, per class.

### 4.2 Conceptual distinctions

| Concept | Meaning in this repository |
|---|---|
| **Shared medical knowledge** | Descriptions that apply to several or all classes (modality, anatomy, tumour group). Useful context; **not discriminative**. M5 excluded 45 such entries from its teacher |
| **Class-specific discriminative knowledge** | Descriptions whose findings separate one class from its confusers (the M6 bank, built differential-diagnosis-first from six open-access sources) |
| **Global classification** | `s_G = β z(x)ᵀ t_G(c)`: the frozen whole-image embedding against a context-generated class text. In M8 it is frozen after Stage 1 and deterministic |
| **Local visual evidence** | Patch tokens at ViT blocks 3/7/11, summarised by the prototype learners into 14 prototypes per block |
| **Visual grounding** | Cross-attention from a text query to the visual prototypes, mixed into the class text: `h ← α h + (1−α) Attn(h, P)` (M3/M8 VGAP) |
| **Knowledge-guided attention** (hypothetical) | Grounding whose **queries** are derived from class-specific discriminative descriptions, so that attention retrieves the evidence the description names. Knowledge acts as a *query*, not as a *target* or *teacher* |

### 4.3 What a future study would need, without prescribing an architecture

- **A mechanism hypothesis stated before training.** For example: knowledge-derived queries raise the meningioma R_repair of the M8 Global path at K ≤ 4 without lowering R_keep.
- **M8 as the base.** Change only the grounding query, and keep the Global path, the budget and the update count fixed. M9 showed that the update count is a confound.
- **Reporting.**
  - Matched differences against both M3 and M8.
  - Per-class R_keep and R_repair, margins and compression.
  - Shared-knowledge and shuffled-knowledge controls, if a control arm is authorised.
- **Bank.** The preserved M6 bank, unchanged. No new LLM generation unless separately authorised.
- **Evaluation.** Pre-registered, on development VAL for development. Any claim of improvement must then be confirmed on an independent split, or on a held-out dataset with verified patient independence.

## 5. Explicitly not done in this milestone

- No M10 design, code or experiment.
- No training, inference, evaluation or parity check of any model.
- No new LLM knowledge generation and no change to the banks.
- No TEST access.
