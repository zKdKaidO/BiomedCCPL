# M3 — Parameter-Efficient Two-Stage Adaptation

**Role in the milestone:** primary **accuracy reference**. M3 has the highest 15-run mean development-VAL accuracy of all M0–M9 variants evaluated on the full K × seed grid.

| | |
|---|---|
| Experiment directory | [`experiments/ccpl_parameter_efficient_v1`](../../experiments/ccpl_parameter_efficient_v1) |
| Model code | [`pe_model.py`](../../experiments/ccpl_parameter_efficient_v1/pe_model.py) (`SingleBranchCCPL`, variant `"M3"`) |
| Training code | [`pe_train.py`](../../experiments/ccpl_parameter_efficient_v1/pe_train.py), [`pe_common.py`](../../experiments/ccpl_parameter_efficient_v1/pe_common.py), [`runner.py`](../../experiments/ccpl_parameter_efficient_v1/runner.py) |
| Evaluation code | [`evaluation/code/eval_runs.py`](../../experiments/ccpl_parameter_efficient_v1/evaluation/code/eval_runs.py) |
| Stored results | [`evaluation/ALL_RUN_METRICS.csv`](../../experiments/ccpl_parameter_efficient_v1/evaluation/ALL_RUN_METRICS.csv), [`evaluation/SUMMARY.md`](../../experiments/ccpl_parameter_efficient_v1/evaluation/SUMMARY.md), [`evaluation/FINAL_EVALUATION_REPORT.md`](../../experiments/ccpl_parameter_efficient_v1/evaluation/FINAL_EVALUATION_REPORT.md) |
| Paired predictions | [`evaluation/predictions/BTMRI.K*.seed*.M3.json`](../../experiments/ccpl_parameter_efficient_v1/evaluation/predictions) |

All numbers below are read from these stored files. Nothing was retrained or re-evaluated for this milestone.

---

## A. Research motivation

Original BiomedCCPL (M0) adapts a frozen BiomedCLIP with two learned prompt branches: a *causal* branch and a *non-causal* branch. It also uses 12-head full-width (768-D) cross-attention, prototype learners, and four losses (CE, SAR, NEM, ORTHO). This gives **14,782,464** trainable parameters for a 4-class, 1–16-shot problem.

The M1→M3 line asked two questions:

1. How much of this capacity is necessary?
2. Is joint optimisation of prompts and grounding modules stable at very low shot counts?

The answers, measured one variant at a time on the same split, supports, seeds and budget, were:

- **M1** keeps only the causal branch, with CE + SAR. It loses 7.47 pp against matched M0 (1 win / 10 losses) and is highly seed-sensitive: K4 seed 2 collapsed to 28.75 %.
- **M2** replaces the full 768-D attention with a 768→128→768 bottleneck. Its accuracy is comparable to M1 at 4.3× fewer parameters (1,788,288), but it is still unstable: K4 SD 8.93 pp, and K16 seed 2 dropped to 65.55 %.
- **M3** keeps M2's parameter count and changes only the **optimisation schedule**. Context vectors are learned first, without grounding (Stage 1). They are then permanently frozen while the prototype learners and bottleneck attention are trained (Stage 2).

M3 was introduced because M2's instability looked like **interference between context learning and grounding learning** when both start from scratch with batch size 1. This was a hypothesis. The M2→M3 comparison changes the schedule, not the architecture, so it tests the schedule only.

## B. Complete architecture

```mermaid
flowchart LR
    subgraph Frozen["Frozen BiomedCLIP (ViT-B/16 + PubMedBERT, rev 9f341de)"]
        IMG["Image x<br/>3x224x224"] --> VIT["ViT blocks 0..11<br/>tokens B x 197 x 768"]
        TXT["Prompt tokens<br/>[CLS] ctx1..ctx4 classname"] --> BERT["BERT layers 0..11<br/>C x L x 768"]
    end
    CTX["Learnable context<br/>ctx_causal 4 x 768<br/>(Stage 1 only)"] --> TXT
    VIT -- "patch tokens at blocks 3,7,11<br/>B x 196 x 768" --> PL["Prototype learner l<br/>768-256-LN-ReLU-14<br/>softmax over patches"]
    PL -- "prototypes P_l<br/>B x 14 x 768" --> ATT["Bottleneck cross-attention l<br/>Q,K,V 768-128, 2 heads x 64<br/>O 128-768"]
    BERT -- "text CLS token at layer l<br/>B x C x 768" --> ATT
    ATT -- "a_l" --> MIX["h_l = alpha * h_l + (1 - alpha) * a_l<br/>(replaces text CLS token)"]
    MIX --> BERT
    VIT --> ZI["z(x): projected, L2-normalised<br/>global image embedding B x 512"]
    BERT --> TV["t_V(x,c): grounded class text<br/>B x C x 512"]
    ZI --> COS["s = beta * cos(z, t)<br/>B x C logits"]
    TV --> COS
```

| Component | Shape / size | Status in Stage 1 | Status in Stage 2 | Inherited from |
|---|---|---|---|---|
| Vision encoder (ViT-B/16) | 12 blocks, 197 tokens × 768 | frozen | frozen | BiomedCLIP |
| Text encoder (PubMedBERT) | 12 layers × 768; dropout p = 0.1 active in train mode | frozen weights | frozen weights | BiomedCLIP |
| Context vectors `ctx_causal` | 4 × 768 = **3,072** | **trainable** | frozen (bit-exact) | M0 causal branch, initialised from the template's word embeddings |
| Prototype learners (3) | Linear 768→256 (no bias), LayerNorm 256, ReLU, Linear 256→14 (no bias); **602,112** total | not used (grounding disabled) | **trainable** | M0 |
| Bottleneck cross-attention (3) | Q/K/V 768→128 with bias, 2 heads × 64, O 128→768; 394,368 each, **1,183,104** total | not used | **trainable** | **new in M2** (replaces M0's 768-D, 12-head MHA) |
| Grounding blocks | zero-based ViT/BERT blocks 3, 7, 11 | — | active | M0 |
| Internal grounding α | 0.2 / 0.4 / 0.1 / 0.2 / 0.3 for K = 1 / 2 / 4 / 8 / 16 | — | fixed | M0 per-K configs |
| SAR anchor `hand_feas` | C × 512, frozen BiomedCLIP text features of the hand-crafted template | buffer | buffer | M0 |
| Classifier | cosine similarity × β, β = exp(frozen BiomedCLIP logit scale) | — | — | M0 |
| Removed vs M0 | non-causal context branch, its cross-attention, NEM loss, ORTHO loss | | | |

**Global versus local visual features.** The image path is never modified. The prototypes are *read* from intermediate patch tokens, but they only enter the **text** stream. The final image embedding `z(x)` is therefore the frozen BiomedCLIP global embedding in both stages. Local evidence enters only through the grounded text representation `t_V(x, c)`, which becomes image-dependent.

**Inference.** M3 runs one grounded forward per image and predicts `argmax_c s(x, c)`. Only the grounded logits were stored. The ungrounded global logits that M3 Stage 1 optimised were **not** saved at evaluation, so M3 Global-path diagnostics are **NA** throughout this milestone.

## C. Mathematical formulation (as implemented)

**Prompts and text features.** Let `e_[CLS]`, `e_c` be fixed BiomedCLIP word embeddings and `V = [v_1..v_4] ∈ R^{4×768}` the context. For class c, the token sequence is `[e_[CLS], v_1, …, v_4, e_c, …]`.

**Stage 1: ungrounded, used for training only.**

$$t_G(c) = \mathrm{norm}\big(W_t\,\mathrm{BERT}(V, c)_{\text{pool}}\big),\qquad z(x)=\mathrm{norm}\big(W_v\,\mathrm{ViT}(x)_{\text{CLS}}\big)$$

$$s_G(x,c) = \beta\, z(x)^\top t_G(c),\qquad \beta = \exp(\text{logit\_scale}) \;(\text{frozen})$$

$$\mathcal L_1 = \mathrm{CE}(s_G, y) + \underbrace{\mathrm{MSE}\big(t_G,\; \text{hand\_feas}\big)}_{\text{SAR, coefficient }1.0}$$

**Stage 2: grounded.** At each grounding block `l ∈ {3, 7, 11}`, with patch tokens `X_l ∈ R^{196×768}`:

$$W_l = \mathrm{softmax}_{\text{patches}}\big(\mathrm{PL}_l(X_l)\big)\in\mathbb R^{196\times14},\qquad P_l = W_l^\top X_l \in \mathbb R^{14\times768}$$

$$Q = h_l W_Q + b_Q,\; K = P_l W_K + b_K,\; V = P_l W_V + b_V \quad(768\to128,\ \text{2 heads}\times 64)$$

$$a_l = \Big[\mathrm{softmax}\big(QK^\top/\sqrt{64}\big)V\Big] W_O + b_O \quad(128\to768)$$

$$h_l \leftarrow \alpha_K\, h_l + (1-\alpha_K)\, a_l$$

Here `h_l ∈ R^{C×768}` is the text CLS-position token after BERT layer `l`. It is replaced before layer `l+1`. The output is the grounded class text `t_V(x, c)`.

$$s_V(x,c) = \beta\,\langle z(x),\, t_V(x,c)\rangle,\qquad \mathcal L_2 = \mathrm{CE}(s_V,y) + \mathrm{MSE}(t_V,\ \text{hand\_feas})$$

**Gradient flow.**
- **Stage 1:** gradients reach only `V`, through the frozen BERT. The text-encoder dropout is active in train mode, so `t_G` is stochastic during training.
- **Stage 2:** `V` has `requires_grad = False` and SGD skips it. No momentum or weight decay is applied to it, and its hash is checked after every epoch.
  - Gradients flow from `s_V` through BERT layers `l+1..11` into `a_l`, then into the attention and prototype-learner weights.
  - No gradient reaches the vision encoder. `X_l` and `z` come from frozen weights; they are not detached but have no trainable ancestors.
- **Key-bias property:** the key bias `b_K` receives a mathematically zero gradient, because adding the same vector to all keys shifts every logit in a softmax row by the same constant. This was observed in the M9 preflight on the identical module, and it holds for M3 too.

## D. Training protocol

| Item | Value (verified in `EXPERIMENT_PROTOCOL.md`, `EXPERIMENT_MANIFEST.json`) |
|---|---|
| Dataset | BTMRI; classes 0 glioma tumor, 1 meningioma tumor, 2 pituitary tumor, 3 normal brain |
| Split | Gate5 exact-hash leakage-filtered split [`SPLIT.json`](../../knowledge/datasets/BTMRI/gate5_v1/SPLIT.json), sha `e08dbc2a…`; training eligibility excludes all hashes in original val/TEST |
| Validation | Development VAL, 1,106 images (264 / 255 / 290 / 297), manifest `f0ebfa81…`. **No TEST evaluation exists.** |
| K, seeds | K ∈ {1, 2, 4, 8, 16} × seeds {1, 2, 3} = 15 runs |
| Supports | Gate5 manifests (seed 1 all K; seeds 2–3 for K 1/2/4) plus [`supports/`](../../experiments/ccpl_parameter_efficient_v1/supports) for K 8/16 seeds 2–3. All use the same sampler `tools.gate5_data.support_rows`: class-wise `random.Random(seed).sample` after lexicographic de-duplication by file hash. Supports are **not nested** across K. |
| Initialisation | `set_random_seed(seed)` before construction and again before training. The original non-causal noise draw is reproduced and discarded, so prototype learners receive M0's exact initial tensors (verified). |
| Optimizer | SGD, lr 0.0025, momentum 0.9, weight decay 5e-4 (Dassl `build_optimizer`) |
| Schedule | 1 constant warm-up epoch at 1e-5, then cosine over 50 epochs, stepped per epoch. **One optimizer and one scheduler span both stages; no restart.** |
| Epochs | 50: Stage 1 = epochs 1–10 (40·K steps), Stage 2 = epochs 11–50 (160·K steps) |
| Batch | physical = effective = 1; one update per image |
| Budget | 200·K optimizer updates = image presentations per run; 18,600 total |
| Augmentation | Dassl `random_resized_crop` + `normalize`, online, 224 px, bicubic |
| Freezing | Stage 1: only `ctx_causal`. Stage 2: only prototype learners + attention; grounding modules start Stage 2 with empty momentum |
| Checkpoint policy | final epoch-50 checkpoint only; no selection on VAL |
| Text dropout | the frozen text encoder runs in train mode during training (p = 0.1) and eval mode at inference |
| Precision | fp32; no gradient clipping |

## E. Quantitative results (development VAL)

### Accuracy (%)

<!-- BEGIN:ACC_M3 -->
| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD | Worst seed |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 66.09 | 63.02 | 57.87 | **62.33** | 4.16 | 57.87 |
| 2 | 67.09 | 77.49 | 62.12 | **68.90** | 7.84 | 62.12 |
| 4 | 65.55 | 70.34 | 67.09 | **67.66** | 2.45 | 65.55 |
| 8 | 79.02 | 76.49 | 80.38 | **78.63** | 1.97 | 76.49 |
| 16 | 82.91 | 83.91 | 86.08 | **84.30** | 1.62 | 82.91 |
| All 15 | | | | **72.36** | avg per-K **3.61** | 57.87 |
<!-- END:ACC_M3 -->

### Macro-F1 (%)

<!-- BEGIN:F1_M3 -->
| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD | Worst seed |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 64.54 | 58.65 | 58.34 | **60.51** | 3.49 | 58.34 |
| 2 | 67.00 | 77.03 | 60.21 | **68.08** | 8.46 | 60.21 |
| 4 | 66.18 | 68.42 | 66.68 | **67.09** | 1.18 | 66.18 |
| 8 | 78.78 | 75.31 | 79.99 | **78.03** | 2.43 | 75.31 |
| 16 | 82.73 | 83.48 | 85.89 | **84.04** | 1.65 | 82.73 |
| All 15 | | | | **71.55** | avg per-K **3.44** | 58.34 |
<!-- END:F1_M3 -->

### Balanced accuracy (%)

<!-- BEGIN:BA_M3 -->
| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD | Worst seed |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 65.31 | 61.96 | 57.32 | **61.53** | 4.01 | 57.32 |
| 2 | 66.19 | 76.96 | 61.25 | **68.13** | 8.03 | 61.25 |
| 4 | 65.10 | 69.66 | 66.68 | **67.15** | 2.31 | 65.10 |
| 8 | 78.62 | 75.58 | 79.84 | **78.01** | 2.19 | 75.58 |
| 16 | 82.58 | 83.41 | 85.86 | **83.95** | 1.70 | 82.58 |
| All 15 | | | | **71.76** | avg per-K **3.65** | 57.32 |
<!-- END:BA_M3 -->

> Per-seed values come from [`results/accuracy_comparison.csv`](results/accuracy_comparison.csv), [`macro_f1_comparison.csv`](results/macro_f1_comparison.csv) and [`balanced_accuracy_comparison.csv`](results/balanced_accuracy_comparison.csv). Those files are generated from the stored M3 `ALL_RUN_METRICS.csv`.

### Per-class recall (%, mean of 3 seeds)

<!-- BEGIN:PCR_M3 -->
| K | Glioma | Meningioma | Pituitary | Normal |
|---|---:|---:|---:|---:|
| 1 | 79.92 | 25.23 | 66.67 | 74.30 |
| 2 | 55.30 | 57.12 | 74.25 | 85.86 |
| 4 | 73.11 | 50.59 | 57.24 | 87.65 |
| 8 | 80.68 | 58.69 | 83.68 | 89.00 |
| 16 | 79.04 | 78.30 | 86.44 | 92.03 |
<!-- END:PCR_M3 -->

### Failure indicators

| Indicator | Observation |
|---|---|
| Collapsed seeds | none. The M1–M3 evaluation report lists collapses only for M1 K4 seed 2 and M2 K16 seed 2 |
| Lowest-recall class | meningioma at K1 (25.2 %) and pituitary at K4 (57.2 %) |
| Grounded logit margin, median top1 − top2 | 0.64 (K1), 1.34, 1.36, 2.59, 2.24 (K16); no run below 0.5 except K1 seeds 1–3, which range 0.52–0.81 ([`results/logit_margin_comparison.csv`](results/logit_margin_comparison.csv)) |
| Train–VAL gap, final-epoch training accuracy − VAL accuracy | +12.7 (K1), +26.9, +21.9, +9.9, −2.0 (K16) pp. Descriptive only: training images are augmented supports |
| M8-style flags | not computed for M3. M3 predates the flag protocol, and Global logits are unavailable |

### Parameters and cost

| Item | Value |
|---|---:|
| Trainable parameters | 1,788,288 (12.1 % of M0's 14,782,464): Stage 1 3,072, Stage 2 1,785,216 |
| Optimizer updates / image presentations | 18,600 / 18,600 |
| Training time (15 runs) | 25.6 min |
| Evaluation time (15 checkpoints) | 950 s |
| Peak training GPU allocation | 1,521.7 MiB (RTX 5060 Ti) |

## F. Mechanism analysis

1. **Schedule effect.** M2→M3 is the cleanest controlled step in the series: same architecture, initial tensors, supports, augmentation stream and budget. It gave +3.45 pp accuracy (11 wins / 1 tie / 3 losses), lowered the average per-K SD from 6.70 to 3.61, and removed M2's K16 seed-2 collapse.
   - *Established:* decoupling context and grounding optimisation improved the mean and stability of this architecture on BTMRI.
   - *Not established:* **why**. Plausible explanations include less gradient interference, a better-conditioned context before grounding starts, and empty momentum for grounding modules at the transition. None was isolated.
2. **Bottleneck sufficiency.** M2 matched M1 within noise at 4.3× fewer parameters. This shows full-width 12-head attention is not needed *at this data scale*. It does not show that the bottleneck is optimal.
3. **Parity with M0, not superiority.** On the 11 conditions with a matched M0, M3 − M0 = −0.44 pp (6 wins / 5 losses) at 12.1 % of the parameters.
   - M3 is ahead at K8/K16, but only one matched M0 seed exists there.
   - It is behind at K2/K4.
   - The class trade-off against M0 is +7.2 pp glioma and −7.0 pp pituitary recall (stored M1–M3 evaluation report).
4. **Non-monotonic K2 → K4 (68.90 → 67.66).**
   - *Observed:* K2 seed 2 is an unusually good run (77.49), and K2's SD is 7.84. Without it, the K2 mean would be 64.61.
   - *Observed:* K4 pituitary recall falls to 57.2 % from 74.3 % at K2.
   - *Caveats:* supports are not nested across K, the optimizer budget differs per K (200·K), and α changes per K (0.4 at K2, 0.1 at K4).
   - *Interpretation:* the dip is not evidence that more shots hurt; it is within the seed-variance envelope. The cause (support composition, α = 0.1 at K4, or chance) is **unresolved**.
5. **Low-shot limitation.** At K1 the meningioma recall is 25.2 %, and the K1 median grounded margin is the lowest of all K (0.64). M3 has not solved the K ≤ 2 regime. It is merely no worse than the alternatives.

## G. Limitations and unresolved questions

| Type | Statement |
|---|---|
| Verified | All numbers above; Stage-1/Stage-2 parameter freezing; no LR restart; context bit-exact in Stage 2; identical data stream across M1/M2/M3 |
| Plausible interpretation | Two-stage training reduces optimisation interference between prompt and grounding learning |
| Unsupported hypothesis | That the gain transfers to other datasets, or that it comes from the context being "better conditioned" |
| Missing evidence | M3 Global-path logits (not stored); internal attention maps; any TEST result; M0 at K8/K16 seeds 2–3; patient-independent validation |

Additional limits:
- 3 seeds only.
- Shared VAL images across K, so the K conditions are not independent replicates.
- VAL was reused across the M-series for development decisions.

## H. Final research decision

**Retain M3 as the accuracy reference.** Future variants should report matched (K, seed) differences against M3.

**Inherit:**
- the bottleneck attention, 1.79 M parameters;
- two-stage context-then-grounding training;
- the single shared optimizer/scheduler with no restart.

**Do not inherit uncritically:**
- the absence of an explicit global anchor at inference. This makes M3's grounded predictions harder to diagnose; M8 addresses it.
- the M3-only grounded logits as the sole stored output. Future evaluations should store Global and grounded logits separately.
