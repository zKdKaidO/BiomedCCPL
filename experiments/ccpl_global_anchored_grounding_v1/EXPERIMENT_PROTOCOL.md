# ccpl_global_anchored_grounding_v1 — M8 Global-Anchored Visual Grounding (GAVG), BTMRI

Exactly one new variant (M8). 15 training jobs (K ∈ {1,2,4,8,16} × seed ∈ {1,2,3}) and 15 single-pass
evaluation jobs on the audited clean BTMRI VAL. No historical model (M0–M7) is constructed, trained,
evaluated or parity-checked. No TEST access, no LLM calls, no sweeps, no extra variants.

## Architecture (M3, unchanged; code imported read-only from `ccpl_parameter_efficient_v1`)
Frozen BiomedCLIP ViT-B/16 + PubMedBERT (pinned revision 9f341de…); single causal branch; 4 shared context
vectors [4,768]; 3 prototype learners (14 prototypes each); grounding at zero-based blocks 3/7/11;
bottleneck cross-attention 768→128 (2 heads × 64)→768; original cosine classifier; original SAR
(`MSE(text_features, hand_feas)`, coefficient 1.0); original internal grounding `alpha·t + (1−alpha)·att`.

| Component | Parameters |
|---|---:|
| Context | 3,072 |
| Prototype learners (3) | 602,112 |
| Bottleneck cross-attention (3) | 1,183,104 |
| **Total unique adapted** | **1,788,288** |
| Stage 1 trainable | 3,072 |
| Stage 2 trainable | 1,785,216 |
| Additional M8 parameters | 0 |

## Stage 1 (epochs 1–10) — identical to M3 stage 1
Grounding disabled; context only; `L = CE(s_G, y) + SAR`, `s_G = β · z(x) · t_G(c)ᵀ`, β = frozen BiomedCLIP logit scale.

## Stage 2 (epochs 11–50) — GAVG
Context frozen (bit-exact hash checked after every stage-2 epoch). One grounded forward per image (M3 code,
verified identical to `SingleBranchCCPL._forward_grounded`) gives `t_V(x,c)` and `z(x)`.

* `t_G(c)` is computed once at the stage transition from the frozen context and cached: eval mode (text-encoder
  dropout off), `no_grad`, computed twice and required to be bit-identical; recomputed and bit-checked at evaluation.
  *Decision:* the frozen text encoder has active dropout (p = 0.1) in train mode; an eval-mode cache makes the global
  anchor deterministic and identical between training and inference. The grounded path keeps the original
  train-mode behaviour.
* `s_G = β · z tᵀ_G` (detached), `s_V = β · ⟨z, t_V⟩`, same `z` and same β for both paths.
* `s_F = s_G + γ (s_V − s_G)`, **γ = 0.5** fixed (raw logits, before softmax; no probability averaging, no
  standardisation, no temperature, no routing, no learned/K/class/schedule dependence). Same formula at inference.
* `L_stage2 = CE(s_F, y) + SAR(t_V, hand_feas)`. No other loss term. Standalone global / grounded CE are logged
  detached only. No CE or LR compensation for γ.

## Training protocol (unchanged)
50 epochs, batch 1, SGD lr 0.0025, momentum 0.9, wd 5e-4, one constant warm-up epoch at 1e-5, cosine over 50
epochs, epoch-level scheduler, one optimizer + scheduler for both stages (no restart). Alpha 0.2/0.4/0.1/0.2/0.3
for K 1/2/4/8/16. Gate5 split (`e08dbc2a…`) and support manifests (same as M3, verified). `set_random_seed(seed)`
before construction and before training. Budget 200·K steps (stage 1 40·K, stage 2 160·K): 3,720 + 14,880 = 18,600.

## Stage-1 reuse decision
See `STAGE1_REUSE_AUDIT.json`. The saved M3 records match K/seed/support/initialisation and show the context frozen
from transition to final checkpoint, but M3 deleted its transient `resume.pt` states, so the exact epoch-11 RNG
state (sampler/augmentation CPU stream and the CUDA stream consumed by train-mode text dropout) is not available.
Simulating a resume is forbidden, so **all 15 conditions train independently through both stages** from the
original initialisation (route `INDEPENDENT_TWO_STAGE_TRAINING`). Reused steps: 0.

## Evaluation
Clean VAL manifest `f0ebfa81…` (1,106 images), deterministic test-time preprocessing (resize + center crop 224 +
normalize). Each final checkpoint evaluated exactly once; Global, VGAP and Combined logits come from the same
forward on the same image tensor. Metrics: accuracy, macro-F1, balanced accuracy, per-class P/R/F1, confusion
matrix, VAL CE, margin statistics (`top1 − top2`), inter-class logit SD (population SD over the 4 classes).

## Failure-flag thresholds (fixed before any result was inspected)
* High late-training CE: mean objective CE over epochs 46–50 > 0.5 · ln 4 ≈ 0.693.
* Single-class prediction collapse: one class receives ≥ 80 % of VAL predictions.
* Low class recall: any class recall < 0.30.
* Severe inter-class logit compression: VAL median margin < 0.5 logits, or mean inter-class SD < 0.25 × the
  global path's SD of the same checkpoint.

## Files
`m8_common.py`, `m8_model.py`, `m8_train.py`, `m8_eval.py`, `runner.py`, `preflight.py`, `prepare.py`,
`analyze.py`, `build_xlsx.py`, `package.py`; `start_runner.ps1`, `resume_runner.ps1`, `status.ps1`.
Per run: `runs/<id>/COMPLETE.json`, `train_metrics.jsonl`; `checkpoints/<id>.final.pt` (not uploaded);
`eval_runs/<id>.EVAL.json`; `predictions/<id>.json` + `predictions/EVALUATION_MANIFEST.json`.

## Amendment A1 (during execution)
`BTMRI.K8.seed2.M8` attempt 1 failed after 40 Stage-1 steps with `PermissionError(WinError 5)` in `os.replace` of
`STATUS.json` (a concurrent status reader held the file). This was bookkeeping, not model or training behaviour. Fixes:
status writes retry and never fail a job; `train_metrics.jsonl` is truncated to the restart step. Attempt 2 (the
allowed second attempt) retrained the condition from its original initialisation. Science unchanged; the manifest
records the previous code hashes.
