# M9 — Class-Balanced Complementary Learning (CBCL)

**Role in the milestone:** an **informative negative result**. M9 keeps M8's architecture, inference and Stage 1. It changes only how Stage-2 gradients are aggregated.

- Mean accuracy is essentially unchanged: 71.63 % against M8's 71.51 %.
- Seed stability deteriorates: average per-K SD 5.27 against 3.03.
- K16 accuracy drops: 79.63 % against 82.07 %.

| | |
|---|---|
| Experiment directory | [`experiments/ccpl_class_balanced_learning_v1`](../../experiments/ccpl_class_balanced_learning_v1) |
| Code | [`m9_common.py`](../../experiments/ccpl_class_balanced_learning_v1/m9_common.py) (sampler, budget), [`m9_train.py`](../../experiments/ccpl_class_balanced_learning_v1/m9_train.py) (accumulation), [`m9_eval.py`](../../experiments/ccpl_class_balanced_learning_v1/m9_eval.py), [`runner.py`](../../experiments/ccpl_class_balanced_learning_v1/runner.py), [`preflight.py`](../../experiments/ccpl_class_balanced_learning_v1/preflight.py) |
| Model | imported read-only: [`m8_model.GAVGModel`](../../experiments/ccpl_global_anchored_grounding_v1/m8_model.py) |
| Protocol / audits | [`EXPERIMENT_PROTOCOL.md`](../../experiments/ccpl_class_balanced_learning_v1/EXPERIMENT_PROTOCOL.md), [`SAMPLER_AUDIT.json`](../../experiments/ccpl_class_balanced_learning_v1/SAMPLER_AUDIT.json), [`STAGE1_REUSE_AUDIT.json`](../../experiments/ccpl_class_balanced_learning_v1/STAGE1_REUSE_AUDIT.json), [`PREFLIGHT_REPORT.json`](../../experiments/ccpl_class_balanced_learning_v1/PREFLIGHT_REPORT.json), [`VALIDATION_REPORT.json`](../../experiments/ccpl_class_balanced_learning_v1/VALIDATION_REPORT.json) |
| Summary / workbook | [`SUMMARY.md`](../../experiments/ccpl_class_balanced_learning_v1/SUMMARY.md), [`CCPL_CLASS_BALANCED_LEARNING_RESULTS.xlsx`](../../experiments/ccpl_class_balanced_learning_v1/CCPL_CLASS_BALANCED_LEARNING_RESULTS.xlsx) |
| Optimisation log | [`OPTIMIZATION_STATISTICS.csv`](../../experiments/ccpl_class_balanced_learning_v1/OPTIMIZATION_STATISTICS.csv) |
| Paired predictions | [`predictions/`](../../experiments/ccpl_class_balanced_learning_v1/predictions) |

---

## A. Research motivation

In M8 Stage 2, each optimizer update uses one augmented image. With batch size 1:
- consecutive updates may be dominated by a single class;
- momentum accumulates class-specific directions;
- at K = 1 the 4 images per epoch arrive in a random order.

M9 asked: *if each Stage-2 update instead averages the fused objective over exactly one image of every class, does the VGAP path learn a less biased complement to the Global path?* The expected effects were better per-class balance at low K and lower seed variance.

## B. Architecture: identical to M8

M9 does **not** define a model. It constructs `m8_model.GAVGModel` with the same constructor, parameters, α per K, γ = 0.5, cached eval-mode global text, SAR and inference. See [M8_ANALYSIS.md §B](M8_ANALYSIS.md#b-complete-architecture) for the full diagram, shapes and trainable/frozen components.

| Property | M8 | M9 |
|---|---|---|
| Architecture, parameters | GAVG, 1,788,288 | **identical** |
| Inference | one forward, `s_F = 0.5 s_G + 0.5 s_V` | **identical** |
| Stage 1 (epochs 1–10) | Dassl RandomSampler, batch 1, `CE(s_G) + SAR` | **identical** (first-epoch stream hash and Stage-1 context endpoint verified equal to M8 records) |
| Stage-2 objective per image | `CE(s_F, y) + SAR(t_V)` | **identical** |
| Stage-2 sampling | Dassl RandomSampler (global RNG) | **class-balanced groups** (private RNG) |
| Stage-2 update | 1 image → 1 update | **C = 4 images → 1 update** (gradient accumulation) |

```mermaid
flowchart LR
    subgraph M8S2["M8 Stage 2: per image"]
        a1["image i"] --> b1["CE(s_F)+SAR"] --> c1["backward"] --> d1["SGD step<br/>(momentum, wd)"]
    end
    subgraph M9S2["M9 Stage 2: per balanced group g"]
        z0["zero_grad"] --> g1["glioma img: (ell/C).backward()"]
        g1 --> g2["meningioma img: (ell/C).backward()"]
        g2 --> g3["pituitary img: (ell/C).backward()"]
        g3 --> g4["normal img: (ell/C).backward()"]
        g4 --> nrm["log grad norm; abort if non-finite"]
        nrm --> st["one SGD step<br/>(momentum, wd once)"]
    end
```

## C. Mathematical formulation (as implemented)

**Balanced groups.** For seed s and Stage-2 epoch e, a private CPU `torch.Generator` is seeded with:

$$\text{seed}_{s,e}=\mathrm{int}\big(\mathrm{sha256}(\texttt{"M9-CBCL|seed=}s\texttt{|epoch=}e\texttt{"})[{:}16],\,16\big)\ \&\ (2^{63}-1)$$

The support set is partitioned by class (C = 4, not hard-coded). Each class's K images are shuffled, and K groups are formed with one image per class. Group order and within-group order are then shuffled.
- Every image appears exactly once per epoch.
- There is no over- or under-sampling, replacement, dropping, mining or class weighting.
- The global RNG is not touched. This was verified in [`SAMPLER_AUDIT.json`](../../experiments/ccpl_class_balanced_learning_v1/SAMPLER_AUDIT.json).

**Group objective and accumulation.** For a group `g = {(x_c, c)}_{c=1..C}`:

$$\ell(x,y)=\mathrm{CE}\big(s_F(x),y\big)+\mathrm{SAR}\big(t_V(x)\big),\qquad \mathcal L_{\text{group}}=\frac1C\sum_{c=1}^{C}\ell(x_c,c)$$

$$\nabla\mathcal L_{\text{group}}=\sum_{c=1}^{C}\nabla\Big[\tfrac{\ell(x_c,c)}{C}\Big]\quad(\text{C backward passes, physical batch }1,\ \text{all at the same parameters})$$

$$\theta\leftarrow\mathrm{SGD}\big(\theta,\ \nabla\mathcal L_{\text{group}};\ \eta_e,\ \mu{=}0.9,\ \lambda{=}5\cdot10^{-4}\big)\quad\text{once per group}$$

There is no LR scaling, no gradient multiplication and no clipping (none exists in the original protocol). fp32 is used. Text-encoder dropout stays in train mode for each forward, so the C forwards use independent dropout masks.

**What changes together.** Relative to M8 Stage 2, M9 changes all of the following at once:
1. gradient aggregation, from 1 image to the mean of 4;
2. presentation order, from random to class-balanced;
3. the number of optimizer updates, from 160·K to 40·K per run;
4. how often momentum and weight decay are applied, which drops 4× in Stage 2;
5. the per-image augmentation realisations. The distribution is the same, but the global-RNG consumption differs.

**No observed effect can be attributed to class balancing alone.**

## D. Training protocol and executed budget

All settings not listed are identical to M8 / M3: split, supports, seeds, SGD 0.0025 / 0.9 / 5e-4, warm-up plus cosine stepped per epoch with one scheduler and no restart, 50 epochs, α per K, and final-checkpoint evaluation.

| Per condition | Stage 1 | Stage 2 | Total |
|---|---:|---:|---:|
| Image presentations | 40·K | 160·K | 200·K |
| Optimizer updates | 40·K | 40·K | 80·K |
| Effective batch | 1 | C = 4 | |

**Executed totals over 15 runs**, verified from the stored `PARAMETER_RUNTIME.csv` of M8 and M9:

| | M8 | M9 |
|---|---:|---:|
| Stage-1 presentations / updates | 3,720 / 3,720 | 3,720 / 3,720 |
| Stage-2 presentations | 14,880 | 14,880 |
| Stage-2 optimizer updates | **14,880** | **3,720** (−75 %) |
| Total presentations / updates | 18,600 / 18,600 | 18,600 / 7,440 |
| Epochs | 50 | 50 |
| Trainable parameters | 1,788,288 | 1,788,288 |
| Discarded computation | 40 Stage-1 steps (amendment A1, file lock) | under 8 presentations of K2 seed 2 epoch 26 (amendment A1, user-requested GPU pause) |

**Resume behaviour.**
- `BTMRI.K2.seed2.M9` was paused by the operator after its epoch-25 resume state was saved. This was not a failure and not accuracy-driven.
- The runner resumed from `resume.pt` at epoch 26.
- Per-presentation and per-update logs are truncated to the restart counters on resume, so no record is duplicated.
- The run's stored training time (19.4 s) covers only the resumed segment. The roughly 57 s pre-pause segment is not included in the 29.7 min total.
- 15/15 runs completed and 15/15 were evaluated once; there were 0 failed attempts.

**Stage-1 reuse.** M8 deleted its resume states, so the exact epoch-11 state is unavailable. All 15 runs trained Stage 1 independently. The Stage-1 context is bit-identical to M8's in 15/15 runs.

## E. Quantitative results (development VAL; primary = Combined)

### Accuracy (%)

<!-- BEGIN:ACC_M9 -->
| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD | Worst seed |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 65.10 | 61.30 | 60.22 | **62.21** | 2.56 | 60.22 |
| 2 | 63.11 | 75.32 | 63.47 | **67.30** | 6.95 | 63.11 |
| 4 | 72.78 | 65.10 | 79.39 | **72.42** | 7.15 | 65.10 |
| 8 | 79.48 | 71.52 | 78.75 | **76.58** | 4.40 | 71.52 |
| 16 | 73.60 | 81.92 | 83.36 | **79.63** | 5.27 | 73.60 |
| All 15 | | | | **71.63** | avg per-K **5.27** | 60.22 |
<!-- END:ACC_M9 -->

### Macro-F1 (%)

<!-- BEGIN:F1_M9 -->
| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD | Worst seed |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 64.04 | 57.94 | 57.17 | **59.72** | 3.77 | 57.17 |
| 2 | 57.65 | 74.13 | 60.66 | **64.15** | 8.77 | 57.65 |
| 4 | 70.81 | 60.47 | 78.47 | **69.92** | 9.03 | 60.47 |
| 8 | 79.20 | 69.55 | 77.64 | **75.46** | 5.18 | 69.55 |
| 16 | 73.21 | 80.95 | 83.05 | **79.07** | 5.18 | 73.21 |
| All 15 | | | | **69.66** | avg per-K **6.39** | 57.17 |
<!-- END:F1_M9 -->

### Balanced accuracy (%)

<!-- BEGIN:BA_M9 -->
| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD | Worst seed |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 64.07 | 60.19 | 58.93 | **61.06** | 2.68 | 58.93 |
| 2 | 61.85 | 74.39 | 61.91 | **66.05** | 7.22 | 61.85 |
| 4 | 71.63 | 63.58 | 78.61 | **71.27** | 7.52 | 63.58 |
| 8 | 79.08 | 70.11 | 77.92 | **75.70** | 4.88 | 70.11 |
| 16 | 73.57 | 81.14 | 82.95 | **79.22** | 4.98 | 73.57 |
| All 15 | | | | **70.66** | avg per-K **5.46** | 58.93 |
<!-- END:BA_M9 -->

### Global versus VGAP versus Combined (mean ± sample SD)

<!-- BEGIN:GL_M9 -->
| Model | K | Global | VGAP | Combined (primary) |
|---|---:|---:|---:|---:|
| M9 | 1 | 60.34 ± 2.92 | 61.75 ± 4.39 | 62.21 ± 2.56 |
| M9 | 2 | 67.15 ± 5.99 | 58.98 ± 14.25 | 67.30 ± 6.95 |
| M9 | 4 | 69.41 ± 3.98 | 65.13 ± 4.43 | 72.42 ± 7.15 |
| M9 | 8 | 73.51 ± 3.13 | 73.42 ± 4.19 | 76.58 ± 4.40 |
| M9 | 16 | 72.75 ± 6.25 | 71.94 ± 9.57 | 79.63 ± 5.27 |
| M9 | all | 68.63 | 66.24 | 71.63 |
<!-- END:GL_M9 -->

### Matched comparison with M8 (identical architecture, Stage 1 and Global path)

<!-- BEGIN:MATCHED_M9M8 -->
| Contrast | Metric | n | Mean Δ (pp) | Median Δ | Win / tie / loss | ΔK1 | ΔK2 | ΔK4 | ΔK8 | ΔK16 |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| M9-M8 | accuracy | 15 | 0.12 | 0.63 | 9/0/6 | 0.24 | 1.02 | 2.56 | -0.81 | -2.44 |
| M9-M8 | macro_f1 | 15 | 0.09 | 0.45 | 9/0/6 | -0.15 | 0.34 | 3.47 | -0.39 | -2.81 |
| M9-M8 | balanced_accuracy | 15 | 0.04 | 0.49 | 9/0/6 | 0.13 | 0.82 | 2.64 | -0.83 | -2.59 |
<!-- END:MATCHED_M9M8 -->

### Same Global path: exact verification

The Global logits of M8 and M9 were compared run by run from the stored prediction JSONs, matched by K and seed:
- each image's `file_sha256` order;
- `image_tensor_sha256`;
- exact equality of every stored float in `global_logits`, in Python, without tolerance.

<!-- BEGIN:IDENT -->
| K | Seed | Same image order | Same image tensor hash | Global logits exactly equal | Max abs diff | Global preds equal | VGAP pred differences | Combined pred differences |
|---:|---:|---|---|---|---:|---|---:|---:|
| 1 | 1 | True | True | True | 0.0 | True | 281 | 42 |
| 1 | 2 | True | True | True | 0.0 | True | 387 | 95 |
| 1 | 3 | True | True | True | 0.0 | True | 257 | 135 |
| 2 | 1 | True | True | True | 0.0 | True | 310 | 73 |
| 2 | 2 | True | True | True | 0.0 | True | 242 | 108 |
| 2 | 3 | True | True | True | 0.0 | True | 292 | 235 |
| 4 | 1 | True | True | True | 0.0 | True | 458 | 59 |
| 4 | 2 | True | True | True | 0.0 | True | 197 | 101 |
| 4 | 3 | True | True | True | 0.0 | True | 476 | 265 |
| 8 | 1 | True | True | True | 0.0 | True | 303 | 188 |
| 8 | 2 | True | True | True | 0.0 | True | 155 | 164 |
| 8 | 3 | True | True | True | 0.0 | True | 379 | 145 |
| 16 | 1 | True | True | True | 0.0 | True | 338 | 200 |
| 16 | 2 | True | True | True | 0.0 | True | 224 | 204 |
| 16 | 3 | True | True | True | 0.0 | True | 111 | 91 |
<!-- END:IDENT -->

All 15 pairs have **bit-identical Global logits and identical Global predictions**. The differences between M8 and M9 lie entirely in VGAP, and through it in Combined.

### Per-class recall, Combined (%, mean of 3 seeds)

<!-- BEGIN:PCR_M9 -->
| K | Glioma | Meningioma | Pituitary | Normal |
|---|---:|---:|---:|---:|
| 1 | 74.12 | 19.48 | 68.62 | 82.04 |
| 2 | 39.27 | 50.98 | 85.86 | 88.10 |
| 4 | 73.48 | 37.39 | 82.76 | 91.47 |
| 8 | 72.85 | 52.94 | 86.55 | 90.46 |
| 16 | 84.72 | 64.44 | 77.47 | 90.24 |
<!-- END:PCR_M9 -->

### Complementarity (counts per run, mean of 3 seeds)

<!-- BEGIN:COMP_M9 -->
| Model | K | G✓V✓ | G✓V✗ | G✗V✓ | G✗V✗ | G✓F✓ | G✓F✗ | G✗F✓ | G✗F✗ | G✗V✗F✓ | R_keep pooled | R_keep mean-of-runs | R_repair pooled | R_repair mean-of-runs | Net gain G (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M9 | 1 | 561.3 | 106.0 | 121.7 | 317.0 | 655.3 | 12.0 | 32.7 | 406.0 | 4.0 | 0.982 | 0.982 | 0.074 | 0.074 | 1.87 |
| M9 | 2 | 549.7 | 193.0 | 102.7 | 260.7 | 701.3 | 41.3 | 43.0 | 320.3 | 5.3 | 0.944 | 0.944 | 0.118 | 0.123 | 0.15 |
| M9 | 4 | 564.0 | 203.7 | 156.3 | 182.0 | 730.7 | 37.0 | 70.3 | 268.0 | 6.0 | 0.952 | 0.951 | 0.208 | 0.216 | 3.01 |
| M9 | 8 | 689.3 | 123.7 | 122.7 | 170.3 | 777.3 | 35.7 | 69.7 | 223.3 | 1.3 | 0.956 | 0.956 | 0.238 | 0.240 | 3.07 |
| M9 | 16 | 621.7 | 183.0 | 174.0 | 127.3 | 728.7 | 76.0 | 152.0 | 149.3 | 3.7 | 0.906 | 0.906 | 0.504 | 0.486 | 6.87 |
| M9 | all | 597.2 | 161.9 | 135.5 | 211.5 | 718.7 | 40.4 | 73.5 | 273.4 | 4.1 | 0.947 | 0.948 | 0.212 | 0.228 | 3.00 |
<!-- END:COMP_M9 -->

### Class-level complementarity (pooled over 3 seeds)

<!-- BEGIN:CLASSCOMP_M9 -->
| K | Class | Global recall | VGAP recall | Combined recall | R_keep (pooled) | R_repair (pooled) |
|---|---|---:|---:|---:|---:|---:|
| 1 | glioma tumor | 73.11 | 60.73 | 74.12 | 0.967 | 0.127 |
| 1 | meningioma tumor | 18.04 | 19.08 | 19.48 | 0.913 | 0.037 |
| 1 | pituitary tumor | 63.56 | 85.06 | 68.62 | 0.998 | 0.142 |
| 1 | normal brain | 82.15 | 76.54 | 82.04 | 0.995 | 0.019 |
| 2 | glioma tumor | 40.78 | 33.33 | 39.27 | 0.836 | 0.087 |
| 2 | meningioma tumor | 48.63 | 46.14 | 50.98 | 0.909 | 0.132 |
| 2 | pituitary tumor | 82.53 | 86.67 | 85.86 | 0.996 | 0.210 |
| 2 | normal brain | 91.47 | 65.77 | 88.10 | 0.958 | 0.053 |
| 4 | glioma tumor | 61.74 | 57.95 | 73.48 | 0.947 | 0.393 |
| 4 | meningioma tumor | 42.09 | 29.41 | 37.39 | 0.773 | 0.084 |
| 4 | pituitary tumor | 78.16 | 86.21 | 82.76 | 0.990 | 0.247 |
| 4 | normal brain | 91.13 | 81.59 | 91.47 | 0.994 | 0.101 |
| 8 | glioma tumor | 61.49 | 81.94 | 72.85 | 0.969 | 0.344 |
| 8 | meningioma tumor | 53.46 | 47.97 | 52.94 | 0.853 | 0.157 |
| 8 | pituitary tumor | 84.37 | 72.99 | 86.55 | 0.966 | 0.324 |
| 8 | normal brain | 90.80 | 88.10 | 90.46 | 0.991 | 0.049 |
| 16 | glioma tumor | 57.58 | 85.73 | 84.72 | 0.961 | 0.694 |
| 16 | meningioma tumor | 64.05 | 63.79 | 64.44 | 0.798 | 0.371 |
| 16 | pituitary tumor | 74.94 | 59.43 | 77.47 | 0.870 | 0.491 |
| 16 | normal brain | 91.58 | 78.90 | 90.24 | 0.968 | 0.187 |
<!-- END:CLASSCOMP_M9 -->

### Logit margins and inter-class spread (VAL, mean over seeds)

<!-- BEGIN:MARGINS_M9 -->
| Model | K | Global median margin | Grounded / VGAP median margin | Combined median margin | Global inter-class SD | Grounded / VGAP inter-class SD | Combined inter-class SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| M9 | 1 | 1.46 | 0.34 | 0.89 | 3.13 | 0.64 | 1.87 |
| M9 | 2 | 1.56 | 0.64 | 1.01 | 2.61 | 1.20 | 1.83 |
| M9 | 4 | 1.67 | 0.57 | 1.21 | 2.95 | 0.67 | 1.73 |
| M9 | 8 | 1.65 | 1.30 | 1.42 | 2.81 | 1.60 | 2.12 |
| M9 | 16 | 1.17 | 2.01 | 1.73 | 2.26 | 3.15 | 2.58 |
<!-- END:MARGINS_M9 -->

### Failure flags (M8 definitions, stored `FAILURE_FLAGS.csv`)

| Flag | Combined | VGAP |
|---|---|---|
| High late-training CE (> 0.693) | K1 seed 2 (0.760), K2 seed 1 (0.754), K4 seed 1 (0.745) | — |
| Single-class collapse (≥ 80 %) | none (max share 0.46) | none (max share 0.55) |
| Severe logit compression | **none** | **6 runs**: K1 seeds 1–3, K2 seed 1, K4 seeds 1–2 (M8 had 4) |
| Low recall (< 0.30) | 5 runs: K1 seeds 1–3 and K4 seed 2 (meningioma), K2 seed 1 (glioma) | 8 runs, including glioma/normal 0.00 in K2 seed 3 and meningioma 0.00 in K4 seed 2 |

### Training–validation gap and optimisation statistics

| K | Final-5 train CE (Combined) | Train − VAL gap, Combined (pp) | Mean accumulated grad norm | Median | Max | Non-finite / zero updates |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.550 | 22.79 | 0.93 | 0.82 | 2.11 | 0 / 0 |
| 2 | 0.487 | 21.03 | 1.16 | 1.01 | 4.90 | 0 / 0 |
| 4 | 0.635 | 7.58 | 2.30 | 1.38 | 43.71 | 0 / 0 |
| 8 | 0.471 | 6.54 | 2.69 | 1.92 | 31.44 | 0 / 0 |
| 16 | 0.432 | 2.46 | 4.00 | 2.97 | **111.63** | 0 / 0 |

Gradient norms are taken over the prototype-learner and attention parameters before each Stage-2 step. The largest single spikes per run are 111.6 (K16 seed 2), 43.7 (K4 seed 1) and 37.9 (K16 seed 1).

### Parameters and cost

| Item | Value |
|---|---:|
| Trainable parameters | 1,788,288; 0 added |
| Presentations / updates | 18,600 / 7,440 |
| Training (15 runs, shared GPU before the pause) | 29.7 min (excludes the ~57 s pre-pause segment of K2 seed 2) |
| Evaluation | 948 s |
| Peak training GPU allocation | 1,521.7 MiB |

## F. Mechanism analysis

1. **Same Global, different VGAP.** Because the Global logits are bit-identical, every Combined difference from M8 is caused by the Stage-2 VGAP training change.
2. **Preservation–repair trade-off.**
   - M9 preserves more correct Global decisions: pooled R_keep 0.947 against M8's 0.920. It loses 40.4 rather than 60.8 per run.
   - It repairs fewer Global errors: R_repair 0.212 against 0.267, so 73.5 rather than 92.7 per run.
   - The net gains are almost equal (+3.00 against +2.88 pp).
   - VGAP's inter-class spread is smaller at every K (for example K4: 0.67 against 1.57), so it moves Combined away from Global less often, in both directions.
   - *Interpretation:* the 4× fewer and averaged Stage-2 updates gave a **weaker, more compressed VGAP**. It is more conservative at low K and less corrective at high K.
3. **Low-shot improvement, high-shot degradation.**
   - M9 − M8 accuracy is +0.24 (K1), +1.03 (K2), +2.56 (K4), −0.81 (K8) and −2.44 (K16) pp.
   - The K4 gain comes mostly from seed 3 (79.39 against 68.54).
   - At K16, M9 runs 40·K = 640 Stage-2 updates instead of 2,560, and VGAP accuracy is 71.94 against 78.06.
   - *Plausible, untested:* at high K the reduced number of updates under-trains VGAP. An equal-update control was out of scope.
4. **Stability deterioration.**
   - Average per-K SD is 5.27 against 3.03, Macro-F1 SD 6.39 against 4.21, and VGAP K2 SD 14.25.
   - Averaged gradients do not reduce run-to-run variance here. With only 40·K updates, each update carries more weight, and the outcome depends more on the few group compositions and augmentations seen.
5. **K16 seed 1 deterioration**, the clearest class-level failure.
   - Combined is 73.60 % against M8's 80.92 %, with the same Global (75.95 %).
   - VGAP falls to 61.03 % from 76.76 %. Its pituitary recall is 39.3 % (131 of 290 pituitary images → meningioma), and its normal-brain recall is 56.2 % (119 → glioma).
   - Combined pituitary recall falls to 55.5 % from 77.2 %.
   - The run's largest gradient spike is 37.9. No mechanism linking the spike to the failure is established.
6. **Gradient spikes.** Maximum accumulated norms grow with K, reaching 111.6 at K16 seed 2. No clipping is used, by protocol. Spikes did not prevent convergence: final-5 train CE ≤ 0.50 at K16. **Their effect on the VAL outcome is unknown.**

## G. Limitations and unresolved questions

| Type | Statement |
|---|---|
| Verified | Architectural equivalence to M8; identical Stage 1 and Global logits (exact); balanced-group sampler properties; budget counts; no non-finite updates; all metrics above |
| Plausible interpretation | The reduced update count (−75 %), not the class balance itself, explains the weaker high-K VGAP |
| Unsupported hypothesis | That class balancing would help with an equal number of updates, or with LR scaling. **Not tested; would require new variants** |
| Missing evidence | No equal-update or LR-scaled control; no isolation of momentum or weight-decay frequency; no TEST result |

## H. Final research decision

**Do not adopt class-balanced gradient accumulation as the default** optimisation for future methods:
- it does not raise mean accuracy (+0.12 pp against M8, 9 wins / 6 losses, SD of differences 4.2 pp);
- it degrades stability, which was M8's main advantage;
- it hurts K16;
- it compresses VGAP.

**Keep M9 in the milestone** as evidence of three points:
1. The Global path is exactly reproducible across experiments when Stage 1 is identical. This is a useful control for future Stage-2 interventions.
2. The preservation-versus-repair trade-off can be shifted by optimisation alone.
3. Optimizer-update count is a confound that any future "batching" intervention must hold fixed.
