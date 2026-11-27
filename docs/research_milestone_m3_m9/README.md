# BiomedCCPL Research Milestone: M3 – M9

**Scope.** Few-shot brain-MRI classification (BTMRI, 4 classes) by parameter-efficient adaptation of a frozen BiomedCLIP. This milestone consolidates ten model variants (M0–M9) into four representative models, together with their code, results, failure analysis and the next research question.

**Status of evidence.**
- Every number in this folder is read from stored experiment records.
- No model was trained, evaluated or re-run to build this archive.
- All results are on a **development validation set**. **No TEST results exist** for M1–M9.

---

## 1. Problem

Given **K labelled images per class** (K ∈ {1, 2, 4, 8, 16}), adapt a frozen vision–language model to classify brain MRI slices into **glioma, meningioma, pituitary tumour or normal brain**.

Formally, the model sees a support set $\mathcal S_K=\{(x_i,y_i)\}_{i=1}^{4K}$ and learns a small set of parameters $\theta$ on top of the frozen encoders $f_{\text{img}}, f_{\text{txt}}$. It predicts

$$\hat y(x)=\arg\max_{c}\ \beta\,\cos\big(f_{\text{img}}(x),\ t_\theta(x,c)\big),$$

where $t_\theta(x,c)$ is a learned, possibly image-conditioned, text representation of class $c$.

Each variant is trained on **3 seeds × 5 shot counts = 15 runs**. Each run uses its final checkpoint only and is evaluated on the same 1,106 development-VAL images of a leakage-filtered split.

## 2. Why the original BiomedCCPL needed rethinking

The original BiomedCCPL (M0) learns two prompt branches, causal and non-causal. It uses full-width 12-head cross-attention between text and visual prototypes and four losses (CE, SAR, NEM, ORTHO), for **14.8 M trainable parameters** on as few as 4 images.

On an audited split, M0 reached 69.41 % mean development-VAL accuracy over its 11 available matched runs. Its released-code TEST accuracy on the original split is 8.7 pp below the published figure, and paper–code differences are unresolved ([RESEARCH_HISTORY.md § M0](RESEARCH_HISTORY.md#m0--reproduced-original-biomedccpl)).

The research line M1 → M9 asked:
- *Which parts are necessary?*
- *How should the parts be trained?*
- *Can medical knowledge and global–local fusion make the result more accurate and more stable?*

## 3. Research progression at a glance

| | Change | Mean Acc | Avg seed SD | Outcome |
|---|---|---:|---:|---|
| M0 | original dual-branch BiomedCCPL (14.8 M params) | 69.41* | 2.41* | baseline only |
| M1 | causal branch only (7.7 M) | 66.07 | 7.00 | worse, unstable |
| M2 | 768→128 bottleneck attention (1.79 M) | 68.92 | 6.70 | same accuracy, 4.3× fewer params; still unstable |
| **M3** | **two-stage: learn context, freeze it, then learn grounding** | **72.36** | 3.61 | **best mean accuracy** |
| M4 | progressive grounding ramp | 69.71 | 5.45 | worse at K1 |
| **M5** | **Stage-1 medical-knowledge teacher (SCCM + KDSP)** | **72.07** | 4.20 | **no reliable gain over M3** |
| M6 | M5 with a discriminative knowledge bank | 70.07 | 6.93 | worse |
| M7 | teacher-free knowledge prompts with projected gradients | 70.11 | 4.58 | worse; one grounded-logit collapse |
| **M8** | **frozen Global path fused 0.5/0.5 with grounded VGAP** | **71.51** | **3.03** | **most stable; monotone in K** |
| **M9** | **M8 + class-balanced gradient accumulation** | **71.63** | 5.27 | **negative: less stable, worse at K16** |

\*M0: 11 matched runs only (K8 and K16 have one seed each); its SD covers K1, K2 and K4 only. The full history is in [RESEARCH_HISTORY.md](RESEARCH_HISTORY.md).

## 4. The four representative models and why they were selected

| Model | Selected because | Report |
|---|---|---|
| **M3** Parameter-efficient two-stage adaptation | **Accuracy reference.** Highest 15-run mean (72.36 %) with 12.1 % of M0's parameters; the clean M2 → M3 comparison shows that staged training fixes M2's instability | [M3_ANALYSIS.md](M3_ANALYSIS.md) |
| **M5** Knowledge-guided adaptation | **Knowledge reference.** Strongest medical-knowledge experiment (72.07 %); documents what knowledge-as-teacher can and cannot do; holds the knowledge-bank provenance | [M5_ANALYSIS.md](M5_ANALYSIS.md) |
| **M8** Global-Anchored Visual Grounding | **Architecture and stability reference.** Lowest seed SD (3.03), best worst run, monotone in K, collapse-safe, and an explicit Global/Local decomposition | [M8_ANALYSIS.md](M8_ANALYSIS.md) |
| **M9** Class-Balanced Complementary Learning | **Informative negative result.** Same architecture as M8 with bit-identical Global logits, so it isolates a Stage-2 optimisation change, and shows the change hurt stability | [M9_ANALYSIS.md](M9_ANALYSIS.md) |

## 5. Architecture

**Intuition.**
- A frozen image encoder produces one global embedding of the scan.
- A frozen text encoder turns a learned prompt into one vector per class.
- The classifier compares the two by cosine similarity.
- *Grounding* lets each class's text vector look at the image's local patches before the comparison, so the class description becomes image-specific.
- M8 keeps both versions, the plain *global* class text and the *grounded* one, and averages their votes.

```mermaid
flowchart TB
    X["MRI slice x"] --> V["Frozen BiomedCLIP ViT-B/16"]
    V --> Z["global image embedding z(x)"]
    V -- "patch tokens, blocks 3/7/11" --> P["prototype learners<br/>14 prototypes per block"]
    CTX["learned context, 4 x 768<br/>(Stage 1, then frozen)"] --> T["Frozen PubMedBERT"]
    T --> TG["global class text t_G(c)<br/>(cached, frozen)"]
    P --> A["bottleneck cross-attention 768-128-768<br/>text CLS queries prototypes"]
    A -- "alpha-mix into text stream" --> T
    T --> TV["grounded class text t_V(x,c)"]
    Z --> SG["Global logits s_G = beta cos(z, t_G)"]
    TG --> SG
    Z --> SV["VGAP logits s_V = beta cos(z, t_V)"]
    TV --> SV
    SG --> F["M8/M9: s_F = 0.5 s_G + 0.5 s_V"]
    SV --> F
    SV -. "M3/M5: predict from s_V only" .-> OUT["prediction"]
    F --> OUT
```

**Mathematics.** All four models share the same 1,788,288 trainable parameters: context 3,072, prototype learners 602,112 and attention 1,183,104. They also share two-stage training.

- **Stage 1** (epochs 1–10), context only:
  $\mathcal L_1=\mathrm{CE}(s_G,y)+\mathrm{MSE}(t_G,t_{\text{hand}})$.
  M5 adds $1.0\,\mathcal L_{\text{SCCM}}+0.5\,\mathcal L_{\text{KDSP}}$.
- **Stage 2** (epochs 11–50), context frozen, grounding trained:
  - **M3 and M5:** $\mathcal L_2=\mathrm{CE}(s_V,y)+\mathrm{SAR}$.
  - **M8:** $\mathcal L_2=\mathrm{CE}(\tfrac12 s_G+\tfrac12 s_V,\,y)+\mathrm{SAR}$, with $s_G$ detached.
  - **M9:** M8's loss averaged over balanced groups of one image per class, with one SGD step per group:
    $\mathcal L_{\text{group}}=\tfrac1C\sum_{c}\big[\mathrm{CE}(s_F(x_c),c)+\mathrm{SAR}\big]$.

Detailed equations, tensor shapes and gradient flow are in each model report.

## 6. Main quantitative comparison (development VAL, %)

<!-- BEGIN:CMP_ACC -->
| Model | K=1 | K=2 | K=4 | K=8 | K=16 | Mean (15 runs) | Avg per-K SD | Worst run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3 | 62.33 ± 4.16 | 68.90 ± 7.84 | 67.66 ± 2.45 | 78.63 ± 1.97 | 84.30 ± 1.62 | **72.36** | 3.61 | 57.87 |
| M5 | 62.90 ± 8.14 | 68.23 ± 4.20 | 66.52 ± 3.72 | 79.51 ± 1.77 | 83.21 ± 3.16 | **72.07** | 4.20 | 54.61 |
| M8 | 61.97 ± 1.74 | 66.27 ± 7.51 | 69.86 ± 2.30 | 77.40 ± 0.89 | 82.07 ± 2.72 | **71.51** | 3.03 | 60.22 |
| M9 | 62.21 ± 2.56 | 67.30 ± 6.95 | 72.42 ± 7.15 | 76.58 ± 4.40 | 79.63 ± 5.27 | **71.63** | 5.27 | 60.22 |
<!-- END:CMP_ACC -->

![Accuracy with seed-SD error bars](figures/accuracy_sd_errorbars.png)

<!-- BEGIN:STAB_FOUR -->
| Model | Runs | Mean Acc | Mean Macro-F1 | Mean Bal. Acc | Avg per-K SD (Acc) | Worst run (Acc) | ΔK1→2 | ΔK2→4 | ΔK4→8 | ΔK8→16 | Monotone |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| M3 | 15 | 72.36 | 71.55 | 71.76 | 3.61 | BTMRI.K1.seed3.M3 (57.87) | 6.57 | -1.24 | 10.97 | 5.67 | False |
| M5 | 15 | 72.07 | 69.60 | 71.21 | 4.20 | BTMRI.K1.seed2.M5 (54.61) | 5.33 | -1.72 | 12.99 | 3.71 | False |
| M8 | 15 | 71.51 | 69.57 | 70.63 | 3.03 | BTMRI.K2.seed3.M8 (60.22) | 4.31 | 3.59 | 7.53 | 4.67 | True |
| M9 | 15 | 71.63 | 69.66 | 70.66 | 5.27 | BTMRI.K1.seed3.M9 (60.22) | 5.09 | 5.12 | 4.16 | 3.04 | True |
<!-- END:STAB_FOUR -->

Matched (K, seed) accuracy differences against M3:
- M5 − M3: −0.29 pp (8 wins / 7 losses);
- M8 − M3: −0.85 pp (4 / 11);
- M9 − M3: −0.74 pp (5 / 10).

M9 − M8 is +0.12 pp (9 / 6). Macro-F1, Balanced Accuracy, per-class recall, complementarity, margins and runtime are in [COMPARATIVE_ANALYSIS.md](COMPARATIVE_ANALYSIS.md). The reference values supplied for this milestone were **all verified** against the stored records, with no discrepancy.

## 7. Principal failures

Full detail is in [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md).

1. **Seed sensitivity at K ≤ 4.** The per-K SD (3–7 pp) is larger than most differences between methods.
2. **Grounded-logit compression.** In M7 K8 seed 2, M5 K1 seeds 1 and 3, and several M8/M9 VGAP runs, the class logits are nearly flat; this is distinct from single-class collapse. M8/M9 fusion protects the final prediction: no Combined run is compressed.
3. **Glioma–meningioma confusion.** Meningioma recall is 19–41 % at K1 for every model, and no intervention fixed it.
4. **Knowledge used as a teacher did not transfer.** The teachers were weaker than the students, and a better bank (M6) did worse.
5. **Optimisation confounds.** M9 cut Stage-2 updates by 75 % together with class balancing, which degraded stability and K16.
6. **Generalisation limits.** There are large train–VAL gaps at low K; supports are not nested across K; VAL was reused; patient independence is unverified.

## 8. Lessons

- **Training schedule matters more than capacity.** M2 → M3 gave +3.45 pp with identical parameters.
- **A frozen global anchor makes few-shot grounding safe and diagnosable,** at a modest cost in mean accuracy.
- **Equal fusion weights are not equal contributions.** Each path's influence follows its learned logit spread.
- **Knowledge must reach the place where evidence is chosen.** In M5–M7 it never reached the grounding modules.
- **Change one factor at a time, and hold the update count fixed.**

## 9. Recommended direction

**Retain:**
- M3 as the accuracy reference;
- M8 as the architecture reference;
- parameter-efficient two-stage adaptation;
- Global–Local complementarity;
- the M5 and M6 knowledge banks.

**Deprioritise:**
- CCPL reproduction;
- progressive grounding;
- teacher-loss tuning;
- gradient-projection sweeps;
- default class-balanced accumulation;
- blind capacity increases;
- unmotivated sweeps.

**Next question (an unverified hypothesis; nothing is implemented):** *Can medical knowledge provide discriminative **queries** that guide visual grounding toward class-specific evidence, rather than acting as a teacher or an auxiliary target?* See [NEXT_RESEARCH_DIRECTION.md](NEXT_RESEARCH_DIRECTION.md).

## 10. Limitations

- **One dataset** (BTMRI), **3 seeds**, and **development VAL only**. VAL was reused across M1–M9 for development decisions, so the numbers are not unbiased performance estimates.
- **Patient independence is unverified.** The split removes exact duplicates only.
- **K conditions share VAL images**, and their supports are not nested; per-K budgets differ (200·K updates).
- **M3 and M5 Global logits were never stored**, so their Global/Local decomposition is unavailable.
- **No internal measurements** (attention maps, prototypes) exist; mechanism statements are interpretations of outputs.

## 11. Contents

| Document | Purpose |
|---|---|
| [RESEARCH_HISTORY.md](RESEARCH_HISTORY.md) | M0 → M9: question, intervention, results, failure, lesson, decision |
| [M3_ANALYSIS.md](M3_ANALYSIS.md) · [M5_ANALYSIS.md](M5_ANALYSIS.md) · [M8_ANALYSIS.md](M8_ANALYSIS.md) · [M9_ANALYSIS.md](M9_ANALYSIS.md) | Full technical reports (architecture, equations, protocol, results, mechanism, limits, decision) |
| [COMPARATIVE_ANALYSIS.md](COMPARATIVE_ANALYSIS.md) | Matched comparisons, stability, per-class, Global/Local, complementarity, cost |
| [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md) | Failures by mechanism, with evidence and status |
| [NEXT_RESEARCH_DIRECTION.md](NEXT_RESEARCH_DIRECTION.md) | Decisions and the knowledge-guided grounding question |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Commits, environment, data provenance, hashes, budgets, artifacts |
| [REPOSITORY_AUDIT.md](REPOSITORY_AUDIT.md) | Git state before archiving and what was committed |
| [ARCHIVE_VALIDATION_REPORT.json](ARCHIVE_VALIDATION_REPORT.json) | Automated checks of this archive |
| [results/](results) | CSV tables, [`research_summary.xlsx`](results/research_summary.xlsx), [`artifact_manifest.json`](results/artifact_manifest.json) |
| [figures/](figures) | Charts generated from stored results |
| [tools/](tools) | CPU-only scripts that regenerate the tables, figures and workbook from stored records |

**Source code of the four models:**
- M3: [`experiments/ccpl_parameter_efficient_v1`](../../experiments/ccpl_parameter_efficient_v1)
- M5: [`experiments/ccpl_knowledge_guided_v1`](../../experiments/ccpl_knowledge_guided_v1)
- M8: [`experiments/ccpl_global_anchored_grounding_v1`](../../experiments/ccpl_global_anchored_grounding_v1)
- M9: [`experiments/ccpl_class_balanced_learning_v1`](../../experiments/ccpl_class_balanced_learning_v1)

**Knowledge banks:**
- M5: [`research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json`](../../research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json)
- M6: [`research/discriminative_medical_bank_v1`](../../research/discriminative_medical_bank_v1)
