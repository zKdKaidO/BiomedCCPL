# M7 — Teacher-Free Knowledge-Augmented Context Learning (TKAC) — Experiment Protocol

Experiment directory: `F:\BiomedCCPL\experiments\ccpl_teacher_free_knowledge_v1`
Dataset: BTMRI only. K ∈ {1, 2, 4, 8, 16}, seeds ∈ {1, 2, 3}: exactly 15 training runs and 15 final-checkpoint evaluations.
No historical model (M0–M6) is constructed, trained or evaluated. No LLM calls. No TEST access. VAL is used only for the final evaluation of the 15 final checkpoints.

## Principles
- The LLM-authored bank provides medical knowledge (prompt text), not classification decisions. No teacher model, no teacher embeddings, no pseudo-labels, no KL distillation, no MAD filtering, no SCCM, no KDSP.
- Image evidence comes from the frozen BiomedCLIP vision encoder; classification supervision only from ground-truth labels.
- Medical knowledge enriches the learnable text prompt; a classification-priority gradient rule bounds its contribution to the context update.
- Context vectors are frozen during Stage 2 (VGAP learning).

## Architecture (M3, unchanged)
`pe_model.SingleBranchCCPL(..., 'M3')`, constructed through the identical initialisation RNG path: frozen BiomedCLIP vision and text encoders, single causal branch, shared context `ctx_causal` [4, 768], three prototype learners (14 prototypes each), grounding at zero-based blocks 3/7/11, bottleneck cross-attention 768→128 (2 heads × 64)→768, original grounding formulation, cosine classifier with the frozen BiomedCLIP logit scale, original SAR (MSE to the hand-crafted prompt features, coefficient 1).
Trainable: context 3,072 + prototype learners 602,112 + cross-attention 1,183,104 = 1,788,288. No added parameters. The knowledge prompts are non-persistent buffers (token IDs + fixed token embeddings); they are not in the checkpoint and do not exist at inference.

## Prompts
- Main (M3 exact): BiomedCLIP template `a photo of a {class}.` tokenized; tokens 1–4 (`a photo of a`) replaced by the shared context → `[CLS] [CTX1..4] <class> . [SEP]`.
- Knowledge-augmented: `a photo of a {class}. Possible MRI appearance: {description}` with the same tokens 1–4 replaced by the same context tensor → `[CLS] [CTX1..4] <class> . possible mri appearance : <description> . [SEP]`.
- Source: the 24 M6 descriptions (`research/discriminative_medical_bank_v1/SELECTED_KNOWLEDGE.json`, SHA256 `085a8ab9efaf42b118aeef42a0081141b956a9bbe845b3102e578de0443d6342`, unmodified), M6 selection rule, six per class, `description` field only (verbatim; its trailing period is supplied by the template). Metadata, citations and rationales are not encoded. Max 45 tokens of 256 — no truncation (verified per prompt). Exact strings and concept IDs: `KNOWLEDGE_PROMPTS.json`.
- Class map: 0 glioma tumor, 1 meningioma tumor, 2 pituitary tumor, 3 normal brain.

## Stage 1 (epochs 1–10, 40·K steps) — context only, VGAP disabled
For the support image x, label y, frozen global image embedding z:
- Main path (same op sequence as M3 Stage 1, verified bit-identical in preflight): `t_base[c] = N(Text([P, class_c]))`, `logits_base = β·cos(z, t_base)`, `L_CE = CE(logits_base, y)`, `L_SAR` = original M3 SAR.
- Knowledge path: per class c one description `j_c = (q + c) mod 6` (q = zero-based Stage-1 optimizer step; deterministic, no RNG, no confidence/similarity/VAL input). `t_k[c] = N(Text([P, class_c, description_{c,j_c}]))`, `logits_k = β·cos(z, t_k)`, `L_K = CE(logits_k, y)` — supervised classification with medically informed prompts for all four classes.
- Gradients w.r.t. the single context tensor P via `torch.autograd.grad`: `g_CE`, `g_SAR`, `g_K` (each [4, 768]; text features not detached).
- Classification-priority integration (FP32, all four vectors flattened jointly, ε = 1e-12):
  - `dot = <g_CE, g_K>`, `cos = dot / (|g_CE||g_K|)` (undefined → recorded empty when a norm is < ε);
  - if `|g_CE| < ε`: `g_K' = 0`; elif `dot ≥ 0`: `g_K' = g_K`; else `g_K' = g_K − dot/|g_CE|² · g_CE`;
  - `scale = min(1, ρ·|g_CE| / (|g_K'| + ε))`, ρ = 0.25 (fixed norm cap, not a loss weight, not tuned); `g_K^safe = scale · g_K'`;
  - `g_final = g_CE + g_SAR + g_K^safe` assigned to `P.grad`, then exactly one original SGD step (momentum 0.9, weight decay 5e-4, warm-up + continuous cosine schedule unchanged). No second backward, no separate optimizer steps. g_CE and g_SAR are never modified.
- The projection is a local first-order safeguard on the auxiliary gradient only; no claim is made about the full SGD update (momentum, weight decay), convergence, or validation improvement.

## Stage 2 (epochs 11–50, 160·K steps) — original M3 VGAP learning
Context frozen permanently (requires_grad=False; `P.grad` is None at every Stage-2 step, so SGD momentum / weight decay cannot move it; hash checked every epoch and at the final checkpoint). Prototype learners + cross-attention trainable (1,785,216). `L = L_CE + L_SAR`, grounded forward, fixed α (K1 0.2, K2 0.4, K4 0.1, K8 0.2, K16 0.3) from epoch 11, no progressive grounding, scheduler not restarted. No knowledge prompt, auxiliary path, projection, cap or bank computation (call counter asserted).

## Protocol preserved from M3
50 epochs, batch size 1, SGD lr 0.0025, constant warm-up 1 epoch, cosine; 200·K steps per run (18,600 total); identical support manifests, audited clean training split, preprocessing/augmentation, seeding (`set_random_seed(seed)` before construction and again before training), class mapping, final-only checkpoint, 5-epoch resume states. Initial adaptable tensors and the augmentation data stream are verified equal to M3's sealed record hashes (record comparison only).

## Evaluation
Audited BTMRI clean VAL manifest (1,106 images, manifest SHA256 `f0ebfa81…55be6`), unchanged preprocessing, order, class mapping and metrics.
- Primary (official M7 result): M3-style grounded inference with the M3-architecture model loaded from the M7 final checkpoint: Accuracy, Macro-F1, Balanced Accuracy, per-class precision/recall/F1, confusion matrix, predictions and logits.
- M7 internal diagnostic (not a variant, not the primary result): ungrounded logits from the final frozen context. The four ungrounded text embeddings are computed once per checkpoint; the global image embeddings are captured by a forward hook on `visual.head.proj` during the primary grounded pass (one visual pass, no second checkpoint, no fusion or calibration).
- No checkpoint selection on VAL; all completed conditions are kept.

## Training-behaviour flags (kept distinct)
- High late-training CE: mean train CE over epochs 46–50 ≥ 1.0.
- Single-class prediction collapse: ≥ 90 % of validation predictions in one class.
- Low recall for individual classes: any class validation recall < 50 %.

## Execution
`start_runner.ps1` (detached sequential GPU runner), `status.ps1`, `resume_runner.ps1`. `preflight.py` must PASS and code hashes must match `EXPERIMENT_MANIFEST.json` before the runner starts. Then `evaluate.py`, `analyze.py`, `build_xlsx.py`, `package.py`.
