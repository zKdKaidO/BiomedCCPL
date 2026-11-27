# M8 — Global-Anchored Visual Grounding (GAVG)

**Role in the milestone:** the **preferred Global–Local architecture reference and stability reference**. M8 has the lowest average per-K seed SD (3.03 pp), the best worst-run accuracy (60.22 %) and monotone accuracy across K among M3, M5, M8 and M9. Its mean accuracy (71.51 %) is 0.85 pp below M3's.

| | |
|---|---|
| Experiment directory | [`experiments/ccpl_global_anchored_grounding_v1`](../../experiments/ccpl_global_anchored_grounding_v1) |
| Model code | [`m8_model.py`](../../experiments/ccpl_global_anchored_grounding_v1/m8_model.py) (`GAVGModel`, built on M3 `SingleBranchCCPL`) |
| Training / evaluation | [`m8_train.py`](../../experiments/ccpl_global_anchored_grounding_v1/m8_train.py), [`m8_eval.py`](../../experiments/ccpl_global_anchored_grounding_v1/m8_eval.py), [`m8_common.py`](../../experiments/ccpl_global_anchored_grounding_v1/m8_common.py), [`runner.py`](../../experiments/ccpl_global_anchored_grounding_v1/runner.py) |
| Protocol / summary | [`EXPERIMENT_PROTOCOL.md`](../../experiments/ccpl_global_anchored_grounding_v1/EXPERIMENT_PROTOCOL.md), [`SUMMARY.md`](../../experiments/ccpl_global_anchored_grounding_v1/SUMMARY.md), [`VALIDATION_REPORT.json`](../../experiments/ccpl_global_anchored_grounding_v1/VALIDATION_REPORT.json) |
| Paired predictions | [`predictions/`](../../experiments/ccpl_global_anchored_grounding_v1/predictions): Global, VGAP and Combined logits per image, from one forward |

---

## A. Research motivation

M3 learns two things in sequence: a **global** prompt classifier (Stage 1) and a **grounded** classifier (Stage 2). At inference it discards the first.

Earlier experiments showed two behaviours of this design:

- The grounded output can be *compressed*: near-equal class logits, as in M5 K1 seeds 1 and 3 and the historical M7 K8 seed 2 ([FAILURE_ANALYSIS.md §B](FAILURE_ANALYSIS.md#b-logit-compression)).
- When this happens, nothing in M3 falls back to the global classifier that was already trained.

M8 makes the global classifier an explicit, frozen **anchor** and trains the grounded path, VGAP, as a **complement** to it. It asks: *does fusing a fixed global path with a trainable local-evidence path give more stable few-shot classification, and do the two paths make complementary errors?*

## B. Complete architecture

```mermaid
flowchart TB
    X["image x (3x224x224)"] --> VIT["Frozen ViT-B/16<br/>blocks 0..11"]
    VIT --> Z["z(x): shared global image embedding<br/>B x 512, L2-normalised"]
    VIT -- "patch tokens at blocks 3, 7, 11" --> PL["3 prototype learners<br/>-> 14 prototypes each"]
    subgraph GP["Global path (frozen in Stage 2)"]
        CTX["ctx 4 x 768<br/>(frozen after Stage 1)"] --> TG["t_G(c): cached once<br/>eval mode, no_grad<br/>C x 512"]
        TG --> SG["s_G = beta * z t_G^T<br/>(detached)"]
    end
    subgraph VP["VGAP: visually grounded path (trainable in Stage 2)"]
        CTX2["same frozen ctx"] --> BERT["Frozen BERT, train-mode dropout in training"]
        PL --> ATT["bottleneck cross-attention<br/>alpha-mix into text CLS token"]
        ATT --> BERT
        BERT --> TV["t_V(x,c)  B x C x 512"]
        TV --> SV["s_V = beta * cos(z, t_V)"]
    end
    Z --> SG
    Z --> SV
    SG --> F["s_F = s_G + 0.5 (s_V - s_G) = 0.5 s_G + 0.5 s_V"]
    SV --> F
    F --> Y["prediction = argmax s_F"]
```

| Component | Shape / size | Stage 1 | Stage 2 | Relative to M3 |
|---|---|---|---|---|
| Vision encoder, `z(x)` | B × 512 | frozen | frozen | same; **shared by both paths** |
| Text encoder | 12 × 768; dropout 0.1 in train mode | frozen | frozen | same |
| Context | 3,072 | trainable | frozen (bit-exact checked every epoch) | same |
| Global text `t_G` | C × 512 | computed in train mode | **cached once at transition** in eval mode under `no_grad`; computed twice and required bit-identical; rechecked at evaluation | **new handling** |
| Prototype learners (3) + bottleneck attention (3) | 602,112 + 1,183,104 | unused | trainable | same |
| Fusion | γ = 0.5, fixed, applied to raw logits | — | training **and** inference | **new** |
| Added parameters | 0 | | | |

**Inference.** One forward yields `z`, `t_V` and the cached `t_G`. All three logit vectors, Global, VGAP and Combined, are stored per image. The primary prediction is `argmax s_F`.

## C. Mathematical formulation (as implemented)

**Stage 1** (epochs 1–10), identical to M3 Stage 1:

$$s_G(x,c)=\beta\, z(x)^\top t_G(c),\qquad \mathcal L_{\text{stage1}}=\mathrm{CE}(s_G,y)+\mathrm{SAR}(t_G)$$

**Stage 2** (epochs 11–50):

$$s_G=\beta\,\cos(z,t_G)\ (\text{detached; } t_G \text{ cached in eval mode}),\qquad s_V=\beta\,\cos(z,t_V)$$

$$s_F = s_G + \gamma\,(s_V-s_G)=0.5\,s_G+0.5\,s_V,\qquad \mathcal L_{\text{stage2}}=\mathrm{CE}(s_F,y)+\mathrm{SAR}(t_V)$$

Here β = exp(frozen logit scale) and SAR(t) = MSE(t, hand_feas) with coefficient 1.0. No other loss term is used. The standalone Global and VGAP CEs are logged detached only.

**Gradient flow in Stage 2.**

$$\frac{\partial\,\mathrm{CE}(s_F,y)}{\partial s_V}=\gamma\,(p_F-e_y)=0.5\,(p_F-e_y),\qquad \frac{\partial\,\cdot}{\partial s_G}=0\ (\text{detached})$$

VGAP is trained against the **fused** posterior `p_F`. Whenever Global is already confident and correct, `p_F ≈ e_y` and VGAP receives little gradient. VGAP's gradient concentrates on images that the fused classifier still gets wrong or finds uncertain.
- *Interpretation:* VGAP learns a **residual correction** to Global, not a standalone classifier. This explains why VGAP's standalone accuracy can be poor (54.61 % at K4) while the Combined accuracy is not.

**Why constant grounded logits preserve the Global ordering.** If `s_V(x,·) = a·𝟙` is constant across classes (complete compression), then

$$s_F = 0.5\,s_G + 0.5\,a\,\mathbf 1 \;\Rightarrow\; \arg\max_c s_F=\arg\max_c s_G .$$

A fully collapsed grounded path therefore degrades M8 to its Global classifier instead of to chance. This is the protective property absent from M3, where a compressed grounded path is the only output.

**Why fixed fusion does not preserve every correct Global prediction.** With non-constant `s_V`, Combined flips a correct Global decision whenever

$$0.5\,[s_G(y)-s_G(c)] < 0.5\,[s_V(c)-s_V(y)]\quad\text{for some } c\ne y,$$

that is, whenever VGAP's disagreement margin exceeds Global's own margin. Fusion is a convex combination of logits, not a gate. Measured over all 15 runs, M8 loses on average 60.8 correct Global predictions per run (R_keep pooled 0.920) and repairs 92.7 Global errors per run (R_repair pooled 0.267).

**Why γ = 0.5 does not mean equal contribution.** What matters for argmax is each path's *spread across classes*, not its coefficient. Measured mean inter-class logit SD on VAL:
- **K1:** Global 3.13, VGAP 0.82, so Global dominates the decision.
- **K16:** Global 2.26, VGAP 4.83, so VGAP dominates.

The effective weighting therefore shifts automatically with K, through the scale that each path learns. γ is fixed, but the influence is not.

## D. Training protocol

Identical to M3 ([M3_ANALYSIS.md §D](M3_ANALYSIS.md#d-training-protocol)) unless listed: same split, supports (verified), seeds, SGD settings, schedule (no restart), batch 1, α per K, 50 epochs and 200·K updates.

| Item | M8 value |
|---|---|
| Stage 1 | M3 Stage 1, executed independently. The context endpoint is bit-identical to the saved M3 Stage-1 record in 15/15 runs |
| Stage-1 reuse | not possible: M3 deleted its transient `resume.pt`, so the exact epoch-11 RNG state is unavailable. Route `INDEPENDENT_TWO_STAGE_TRAINING`, reused steps 0 ([`STAGE1_REUSE_AUDIT.json`](../../experiments/ccpl_global_anchored_grounding_v1/STAGE1_REUSE_AUDIT.json)) |
| Stage 2 | `CE(s_F) + SAR(t_V)`, γ = 0.5, context frozen, `t_G` cached |
| Updates / presentations | 18,600 / 18,600 planned and kept. **18,640 executed** including 40 discarded Stage-1 steps (amendment A1) |
| Amendment A1 | `BTMRI.K8.seed2.M8` attempt 1 failed after 40 steps on a Windows file lock on `STATUS.json` (bookkeeping, not training). Status writes were made retrying; attempt 2 retrained from the original initialisation |
| Evaluation | one pass per final checkpoint; Global, VGAP and Combined from the same forward and the same image tensor (`image_tensor_sha256` recorded) |
| Failure-flag thresholds | fixed before results: late CE > 0.5·ln 4; collapse ≥ 80 % predictions in one class; low recall < 0.30; compression if median margin < 0.5 **or** inter-class SD < 0.25 × Global SD |

## E. Quantitative results (development VAL; primary = Combined)

### Accuracy (%)

<!-- BEGIN:ACC_M8 -->
| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD | Worst seed |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 63.92 | 60.58 | 61.39 | **61.97** | 1.74 | 60.58 |
| 2 | 63.92 | 74.68 | 60.22 | **66.27** | 7.51 | 60.22 |
| 4 | 72.51 | 68.54 | 68.54 | **69.86** | 2.30 | 68.54 |
| 8 | 78.12 | 77.67 | 76.40 | **77.40** | 0.89 | 76.40 |
| 16 | 80.92 | 80.11 | 85.17 | **82.07** | 2.72 | 80.11 |
| All 15 | | | | **71.51** | avg per-K **3.03** | 60.22 |
<!-- END:ACC_M8 -->

### Macro-F1 (%)

<!-- BEGIN:F1_M8 -->
| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD | Worst seed |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 63.40 | 55.42 | 60.79 | **59.87** | 4.07 | 55.42 |
| 2 | 59.94 | 73.67 | 57.79 | **63.80** | 8.62 | 57.79 |
| 4 | 70.45 | 62.77 | 66.13 | **66.45** | 3.85 | 62.77 |
| 8 | 77.83 | 74.86 | 74.84 | **75.84** | 1.72 | 74.84 |
| 16 | 80.66 | 79.92 | 85.07 | **81.89** | 2.78 | 79.92 |
| All 15 | | | | **69.57** | avg per-K **4.21** | 55.42 |
<!-- END:F1_M8 -->

### Balanced accuracy (%)

<!-- BEGIN:BA_M8 -->
| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD | Worst seed |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 62.89 | 59.49 | 60.41 | **60.93** | 1.75 | 59.49 |
| 2 | 62.61 | 73.90 | 59.18 | **65.23** | 7.70 | 59.18 |
| 4 | 71.42 | 67.03 | 67.45 | **68.63** | 2.42 | 67.03 |
| 8 | 77.76 | 76.62 | 75.21 | **76.53** | 1.28 | 75.21 |
| 16 | 80.64 | 79.74 | 85.03 | **81.80** | 2.83 | 79.74 |
| All 15 | | | | **70.63** | avg per-K **3.20** | 59.18 |
<!-- END:BA_M8 -->

### Global versus VGAP versus Combined accuracy (mean ± sample SD)

<!-- BEGIN:GL_M8 -->
| Model | K | Global | VGAP | Combined (primary) |
|---|---:|---:|---:|---:|
| M8 | 1 | 60.34 ± 2.92 | 62.06 ± 3.58 | 61.97 ± 1.74 |
| M8 | 2 | 67.15 ± 5.99 | 57.63 ± 11.63 | 66.27 ± 7.51 |
| M8 | 4 | 69.41 ± 3.98 | 54.61 ± 5.48 | 69.86 ± 2.30 |
| M8 | 8 | 73.51 ± 3.13 | 74.02 ± 1.91 | 77.40 ± 0.89 |
| M8 | 16 | 72.75 ± 6.25 | 78.06 ± 1.27 | 82.07 ± 2.72 |
| M8 | all | 68.63 | 65.28 | 71.51 |
<!-- END:GL_M8 -->

### Per-class recall, Combined (%, mean of 3 seeds)

<!-- BEGIN:PCR_M8 -->
| K | Glioma | Meningioma | Pituitary | Normal |
|---|---:|---:|---:|---:|
| 1 | 74.49 | 22.35 | 64.94 | 81.93 |
| 2 | 40.15 | 54.77 | 81.38 | 84.62 |
| 4 | 80.18 | 24.97 | 82.18 | 87.21 |
| 8 | 77.53 | 50.85 | 89.08 | 88.66 |
| 16 | 79.92 | 76.73 | 79.54 | 91.02 |
<!-- END:PCR_M8 -->

### Paired-prediction complementarity (counts per run, mean of 3 seeds; G = Global, V = VGAP, F = Combined)

<!-- BEGIN:COMP_M8 -->
| Model | K | G✓V✓ | G✓V✗ | G✗V✓ | G✗V✗ | G✓F✓ | G✓F✗ | G✗F✓ | G✗F✗ | G✗V✗F✓ | R_keep pooled | R_keep mean-of-runs | R_repair pooled | R_repair mean-of-runs | Net gain G (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M8 | 1 | 548.7 | 118.7 | 137.7 | 301.0 | 643.0 | 24.3 | 42.3 | 396.3 | 2.7 | 0.964 | 0.963 | 0.097 | 0.093 | 1.63 |
| M8 | 2 | 499.0 | 243.7 | 138.3 | 225.0 | 658.3 | 84.3 | 74.7 | 288.7 | 9.0 | 0.886 | 0.884 | 0.205 | 0.206 | -0.87 |
| M8 | 4 | 479.0 | 288.7 | 125.0 | 213.3 | 692.3 | 75.3 | 80.3 | 258.0 | 3.7 | 0.902 | 0.902 | 0.237 | 0.235 | 0.45 |
| M8 | 8 | 677.3 | 135.7 | 141.3 | 151.7 | 754.0 | 59.0 | 102.0 | 191.0 | 1.7 | 0.927 | 0.927 | 0.348 | 0.344 | 3.89 |
| M8 | 16 | 689.0 | 115.7 | 174.3 | 127.0 | 743.7 | 61.0 | 164.0 | 137.3 | 3.7 | 0.924 | 0.923 | 0.544 | 0.533 | 9.31 |
| M8 | all | 578.6 | 180.5 | 143.3 | 203.6 | 698.3 | 60.8 | 92.7 | 254.3 | 4.1 | 0.920 | 0.920 | 0.267 | 0.282 | 2.88 |
<!-- END:COMP_M8 -->

Definitions:
- `R_keep = #(G✓∧F✓)/#G✓` is the Global preservation rate.
- `R_repair = #(G✗∧F✓)/#G✗` is the Global error repair rate.
- `G = Acc_F − Acc_G` is the net complementarity gain.
- **Pooled** rates sum counts over runs before dividing. **Mean-of-runs** averages per-run ratios.
- Recomputed from the stored prediction JSONs by [`tools/consolidate_results.py`](tools/consolidate_results.py). They agree with the stored M8 `COMPLEMENTARITY_ANALYSIS.csv`.

### Class-level complementarity (pooled over 3 seeds)

<!-- BEGIN:CLASSCOMP_M8 -->
| K | Class | Global recall | VGAP recall | Combined recall | R_keep (pooled) | R_repair (pooled) |
|---|---|---:|---:|---:|---:|---:|
| 1 | glioma tumor | 73.11 | 73.99 | 74.49 | 0.943 | 0.207 |
| 1 | meningioma tumor | 18.04 | 20.78 | 22.35 | 0.884 | 0.078 |
| 1 | pituitary tumor | 63.56 | 78.05 | 64.94 | 0.975 | 0.082 |
| 1 | normal brain | 82.15 | 71.27 | 81.93 | 0.986 | 0.050 |
| 2 | glioma tumor | 40.78 | 50.38 | 40.15 | 0.703 | 0.194 |
| 2 | meningioma tumor | 48.63 | 40.65 | 54.77 | 0.820 | 0.290 |
| 2 | pituitary tumor | 82.53 | 66.44 | 81.38 | 0.962 | 0.112 |
| 2 | normal brain | 91.47 | 70.03 | 84.62 | 0.923 | 0.026 |
| 4 | glioma tumor | 61.74 | 75.88 | 80.18 | 0.990 | 0.498 |
| 4 | meningioma tumor | 42.09 | 23.01 | 24.97 | 0.531 | 0.045 |
| 4 | pituitary tumor | 78.16 | 56.55 | 82.18 | 0.960 | 0.326 |
| 4 | normal brain | 91.13 | 60.94 | 87.21 | 0.947 | 0.101 |
| 8 | glioma tumor | 61.49 | 72.35 | 77.53 | 0.901 | 0.574 |
| 8 | meningioma tumor | 53.46 | 49.54 | 50.85 | 0.787 | 0.188 |
| 8 | pituitary tumor | 84.37 | 85.40 | 89.08 | 0.974 | 0.441 |
| 8 | normal brain | 90.80 | 85.41 | 88.66 | 0.972 | 0.049 |
| 16 | glioma tumor | 57.58 | 80.18 | 79.92 | 0.941 | 0.607 |
| 16 | meningioma tumor | 64.05 | 74.51 | 76.73 | 0.878 | 0.571 |
| 16 | pituitary tumor | 74.94 | 71.95 | 79.54 | 0.885 | 0.527 |
| 16 | normal brain | 91.58 | 85.19 | 91.02 | 0.974 | 0.213 |
<!-- END:CLASSCOMP_M8 -->

### Logit margins and inter-class spread (VAL, mean over seeds)

<!-- BEGIN:MARGINS_M8 -->
| Model | K | Global median margin | Grounded / VGAP median margin | Combined median margin | Global inter-class SD | Grounded / VGAP inter-class SD | Combined inter-class SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| M8 | 1 | 1.46 | 0.47 | 0.96 | 3.13 | 0.82 | 1.95 |
| M8 | 2 | 1.56 | 1.10 | 1.11 | 2.61 | 1.88 | 2.15 |
| M8 | 4 | 1.67 | 0.92 | 1.51 | 2.95 | 1.57 | 2.06 |
| M8 | 8 | 1.65 | 2.11 | 2.12 | 2.81 | 2.67 | 2.62 |
| M8 | 16 | 1.17 | 3.58 | 2.55 | 2.26 | 4.83 | 3.42 |
<!-- END:MARGINS_M8 -->

### Failure flags (stored `FAILURE_FLAGS.csv`; thresholds fixed in protocol)

| Flag | Combined | Global | VGAP |
|---|---|---|---|
| High late-training CE (> 0.693) | K2 seed 1 (0.731), K4 seed 1 (0.707) | — (not trained in Stage 2) | — |
| Single-class collapse (≥ 80 %) | none (max share 0.55) | none | none (max 0.62, K4 seed 2) |
| Low class recall (< 0.30) | 5 runs: K1 seeds 2–3 (meningioma), K2 seeds 1, 3 (glioma), K4 seed 2 (meningioma) | 6 runs | 8 runs; meningioma recall 0.00 in K1 seed 2 and K4 seed 2 |
| Severe logit compression | **none** | — (reference) | K1 seeds 1–2, K2 seed 1, K4 seed 1 |

### Training behaviour, parameters and cost

| Item | Value |
|---|---:|
| Train − VAL gap, Combined (training accuracy over epochs 46–50, minus VAL accuracy) | +19.7 (K1), +20.4, +10.6, +6.6, +3.2 (K16) pp |
| Trainable parameters | 1,788,288: Stage 1 3,072, Stage 2 1,785,216; 0 added |
| Updates / presentations kept | 18,600 / 18,600 (18,640 executed) |
| Training (15 runs) | 25.7 min |
| Evaluation (15 checkpoints) | 999 s |
| Peak training GPU allocation | 1,521.7 MiB |

## F. Mechanism analysis

1. **The paths are genuinely complementary.**
   - At every K, a large share of the 1,106 images is correct on exactly one path. Per-K means per run are G✓V✗ 116–289 and G✗V✓ 125–174.
   - The oracle "either path correct" accuracy reaches 72.8 % (K1) to 88.5 % (K16), per the stored M8 summary.
   - Combined captures part of this headroom: net gain +1.63, −0.87, +0.45, +3.89 and +9.31 pp for K = 1, 2, 4, 8, 16.
2. **VGAP's value grows with K.**
   - At K ≤ 4, VGAP alone is weak (54.6–62.1 %) and spread-compressed, and Global carries the decision (R_keep 0.89–0.96).
   - At K16, VGAP alone (78.06 %) beats Global (72.75 %), and repair dominates: R_repair 0.544, 164 repaired against 61 lost per run.
3. **Fusion protects against grounded collapse.**
   - Four VGAP runs are severely compressed, including K1 seed 1 with median margin 0.06 and SD ratio 0.03.
   - No Combined run is compressed, and no Combined run collapses.
   - This is the predicted behaviour of the constant-logit property above, observed directly.
4. **Stability.**
   - Combined has an average per-K SD of 3.03, against 3.61 for M3. Its worst run is 60.22, against 57.87 for M3, and it is monotone in K.
   - The Global path is itself non-monotone: 73.51 → 72.75 from K8 to K16. Combined is monotone because VGAP compensates at K16.
5. **Why M8 does not beat M3 in mean accuracy.**
   - M8 − M3 = −0.85 pp (4 wins / 11 losses), and Macro-F1 is −1.98 pp (2 / 13).
   - M3's grounded classifier alone at K16 (84.30) exceeds M8 Combined (82.07). By construction, M8 spends half of its logit budget on a Global path whose accuracy plateaus around 73 % at K ≥ 8.
   - *Interpretation, not tested:* the fixed γ is too conservative at high K and too permissive at K2. At K2 the Combined result (66.27) is below Global alone (67.15).
6. **Glioma–meningioma remains the dominant error.**
   - At K1, meningioma is the weakest class on every path: Global 18.0 %, VGAP 20.8 %, Combined 22.4 %.
   - At K4, a weak VGAP (meningioma 23.0 %) pulls Combined meningioma recall to 25.0 %, well below Global's 42.1 %. The meningioma R_keep is only 0.53 there. This is a concrete case of fixed fusion destroying correct Global decisions for one class.
   - At K16, VGAP repairs Global errors across the tumour classes: R_repair 0.61 glioma, 0.57 meningioma, 0.53 pituitary ([`results/class_complementarity_comparison.csv`](results/class_complementarity_comparison.csv)).

## G. Limitations and unresolved questions

| Type | Statement |
|---|---|
| Verified | Complementarity counts; fusion protects Combined from compression in all observed runs; Global path deterministic (cached eval-mode `t_G`); context frozen; all metrics above |
| Plausible interpretation | VGAP learns a residual correction to Global; the effective path weighting is set by learned logit spread, not by γ |
| Unsupported hypothesis | That a learned or K-dependent γ, or a gate, would recover M3's high-K accuracy while keeping M8's stability. **Not tested; would be a new variant** |
| Missing evidence | No γ ablation (by design); no attention maps; no TEST result; Stage-2 RNG differs from M3, so M8 is not a bit-exact continuation of M3 |

## H. Final research decision

**Retain M8 as the preferred architecture reference**, despite its −0.85 pp mean accuracy against M3. Four reasons:

1. **Stability.** It has the lowest seed SD and the highest worst-run accuracy, and it is monotone in K.
2. **Graceful failure.** A collapsed grounded path degrades to the Global classifier instead of to chance.
3. **Diagnosability.** Every prediction decomposes into Global and local evidence. This makes it possible to measure *where* a new mechanism helps: preservation versus repair, per class.
4. **Zero added parameters**, with an explicit Global–Local decomposition on which future knowledge-guided grounding can build.

**Inherit:**
- the shared global embedding;
- the frozen, deterministic, eval-mode cached global anchor;
- training against the fused objective;
- storing all three logit sets per image.

**Do not assume** that γ = 0.5 is optimal, or that fusion alone is enough to close the high-K gap to M3.
