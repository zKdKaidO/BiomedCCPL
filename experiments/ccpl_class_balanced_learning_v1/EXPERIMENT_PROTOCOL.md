# ccpl_class_balanced_learning_v1 — M9 Class-Balanced Complementary Learning (CBCL), BTMRI

Exactly one new variant (M9). 15 training conditions (K ∈ {1,2,4,8,16} × seed ∈ {1,2,3}) and 15 single-pass
evaluations on the audited clean BTMRI VAL. No historical model (M0–M8) is trained, evaluated or parity-checked;
historical directories are only read. No TEST access, no LLM calls, no sweeps, no extra variants.

## Architecture and inference — M8, unchanged
`m8_model.GAVGModel` imported read-only from `ccpl_global_anchored_grounding_v1` (itself the M3
`SingleBranchCCPL` architecture): frozen BiomedCLIP vision/text encoders, single causal branch, 4 context vectors
[4,768], 3 prototype learners (14 prototypes), grounding at blocks 3/7/11, bottleneck cross-attention 768→128
(2×64)→768, original internal grounding (alpha 0.2/0.4/0.1/0.2/0.3 for K 1/2/4/8/16), cosine classifier, original
SAR (coefficient 1.0), M8 eval-mode cached global text. Fusion `s_F = s_G + 0.5 (s_V − s_G)`; inference identical
to M8 (single forward, three paths). Parameters: context 3,072; PL 602,112; attention 1,183,104; total 1,788,288;
Stage 1 trainable 3,072; Stage 2 trainable 1,785,216; added 0.

## Stage 1 (epochs 1–10) — identical to M8
Dassl loader with its RandomSampler (global torch RNG), physical = effective batch 1, one SGD update per image,
`CE(s_G, y) + SAR`, train-mode text encoder. Verified in preflight: the first-epoch image/label stream hash equals
the saved M8 record for K1 seed 1, and (post-hoc) the Stage-1 context endpoint equals the saved M8 hash for all 15.

## Stage 2 (epochs 11–50) — class-balanced complementary learning
Context frozen (bit-exact after every Stage-2 epoch). Per image: `ell = CE(s_F, y) + SAR(t_V)` (M8 objective).

**Sampler** (`m9_common.balanced_groups`, generic in C): partition the support manifest by class (C = 4 for BTMRI,
not hard-coded), shuffle each class's K images, form K groups with exactly one image per class, shuffle group order
and within-group class order. Every image exactly once per epoch; no oversampling, undersampling, replacement,
dropping, mining or class weights. RNG: a private CPU `torch.Generator` seeded with
`int(sha256("M9-CBCL|seed=<s>|epoch=<e>")[:16], 16) & (2^63−1)`; the global RNG is never used by the sampler
(verified). Images are loaded through the same Dassl `DatasetWrapper` and train transform
(random_resized_crop + normalize, global torch RNG), so the augmentation distribution is unchanged. Because the
presentation order differs and the Dassl RandomSampler no longer consumes global RNG in Stage 2, the per-image
Stage-2 augmentation realisations differ from M8; no bit-identity with M8 is claimed.

**Accumulation** (physical batch 1): per group `zero_grad(set_to_none=True)` once; for each of the C images a
forward, `(ell / C).backward()` (whole per-image objective divided by C exactly once; each graph freed after its
backward); then a single `optimizer.step()`. All C gradients are taken at the same parameter state; momentum and
weight decay are applied once per group. No gradient clipping exists in the original protocol (Dassl trainer and
`trainers/biomedccpl.py` checked); fp32, no scaler. Accumulated gradient norm (PL + attention) is logged before each
step; non-finite accumulated gradients abort the run.

## Optimizer / schedule / budget
Dassl `build_optimizer`/`build_lr_scheduler` as M8: SGD lr 0.0025, momentum 0.9, wd 5e-4, dampening 0, no
nesterov; one constant warm-up epoch at 1e-5; cosine over 50 epochs; stepped once per epoch; one optimizer and one
scheduler for both stages (no restart); no LR scaling, no gradient multiplication, no extra epochs.

| per condition | Stage 1 | Stage 2 | total |
|---|---:|---:|---:|
| image presentations | 40·K | 160·K | 200·K |
| optimizer updates | 40·K | 40·K | 80·K |

Across 15 conditions: presentations 3,720 + 14,880 = 18,600; updates 3,720 + 3,720 = 7,440. M9 reduces Stage-2
optimizer updates by 75% while preserving image presentations. The intervention changes gradient aggregation,
sample ordering and the application frequency of momentum and weight decay together; no observed effect can be
attributed exclusively to class balancing.

## Stage-1 reuse
`STAGE1_REUSE_AUDIT.json`: M8 records match K/seed/support/initialisation and show a frozen context endpoint, but
M8 deleted its resume states, so the exact epoch-11 RNG/training state is unavailable. All 15 conditions therefore
train both stages independently from the original initialisation. Reused computation: 0.

## Evaluation
Clean VAL manifest `f0ebfa81…` (1,106 images), established deterministic preprocessing; each final checkpoint
evaluated exactly once; Global, VGAP and Combined from the same forward. No checkpoint selection, calibration or
fusion sweep.

## Analysis definitions
`R_keep = #(G✓ ∧ F✓) / #G✓`, `R_repair = #(G✗ ∧ F✓) / #G✗` (empty when the denominator is 0),
`G = Acc_F − Acc_G`. Train–validation gap: final-five-epoch (epochs 46–50) augmented training accuracy minus VAL
accuracy, per path; descriptive only. Failure flags identical to M8: late-training CE > 0.5·ln 4; collapse if one
class gets ≥ 80% of predictions; low recall if any class < 0.30; compression if VAL median margin < 0.5 or mean
inter-class SD < 0.25 × global path.

## Reliability
M8 status-write retry reused; `status.ps1` opens STATUS.json with FileShare ReadWrite|Delete; progress is monitored
through `logs/runner.log`. Per-presentation and per-update logs are truncated to the restart counters on resume, so
interrupted attempts cannot duplicate records. Low accuracy is never a reason to retry.

## Files
`m9_common.py`, `m9_train.py`, `m9_eval.py` (derived from `m8_eval.py`), `runner.py`, `preflight.py`, `prepare.py`,
`analyze.py`, `build_xlsx.py`, `package.py`; `start_runner.ps1`, `resume_runner.ps1`, `status.ps1`.
