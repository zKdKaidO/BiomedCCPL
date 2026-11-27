# ccpl_parameter_efficient_v1 — Parameter-efficient BiomedCCPL pilot (BTMRI)

Training only. No VAL/TEST evaluation, model selection or scientific interpretation is performed here.

## Matrix
BTMRI × K ∈ {1,2,4,8,16} × seed ∈ {1,2,3} × {M1, M2, M3} = **45 runs**, executed sequentially
(K ascending → seed ascending → M1/M2/M3). **M0 is never trained**; it is referenced from
historical Gate5 E0 runs (`BASELINE_REFERENCE.json`).

## Variants (code: `pe_model.py`; original `trainers/biomedccpl.py` untouched)
| Variant | Trainable | Notes |
|---|---:|---|
| M0 (historical) | 14,782,464 | original dual-branch, CE+SAR+NEM+ORTHO |
| M1 | 7,692,288 | causal branch only; 768D/12-head MHA ×3; CE + SAR |
| M2 | 1,788,288 | M1 with 768→128 (2×64 heads)→768 bottleneck attention ×3 (394,368 each) |
| M3 stage 1 | 3,072 | context only, grounding disabled (frozen global image embedding vs ctx+classname text) |
| M3 stage 2 | 1,785,216 | context frozen; prototype learners + bottleneck attention |
| M3 total unique | 1,788,288 | |

SAR: `MSE(text_features, hand_feas)` with coefficient 1.0 (original; it does not depend on the removed branch).
For M3 stage 1 the same SAR is applied to the ungrounded text features (C×512) against the same fixed anchor.

**Necessary adjustments (documented):**
* The original constructor draws `randn_like` noise for `ctx_non_causal`. M1–M3 reproduce and discard that
  draw so the prototype learners (and M1's causal attention) receive M0's exact initial tensors.
  Verified: M1 initial tensors == historical Gate5 M0 seed-1 initial tensors (`PREFLIGHT_REPORT.json`).
* Bottleneck attention init follows `nn.MultiheadAttention`'s policy (xavier-uniform Q/K/V, zero biases,
  default Linear weight for O with zero bias); one module is deep-copied per stage as in the original.

## Protocol (identical for M1/M2/M3 at each K, seed)
* Split: audited leakage-filtered Gate5 split `knowledge/datasets/BTMRI/gate5_v1/SPLIT.json`
  (sha `e08dbc2a…`). Train eligibility excludes all hashes in original val/TEST.
* Supports: Gate5 manifests (seed 1 all K; seeds 2/3 for K1/2/4). K8/K16 seeds 2/3 were derived in
  `supports/` with the identical sampler `tools.gate5_data.support_rows`; that sampler was verified to
  reproduce all 11 existing manifests exactly.
* Config: historical resolved M0 config `docs/btmri_gate5_v1/configs/K{K}.E0.yaml`, cross-checked against
  `configs/trainers/BiomedCCPL/few_shot/{K}/BTMRI.yaml`. Alpha 0.2/0.4/0.1/0.2/0.3 for K 1/2/4/8/16.
* Budget: 50 epochs, batch 1 → **200·K optimizer steps** (200/400/800/1600/3200 for K=1/2/4/8/16). SGD lr 0.0025, momentum 0.9, wd 5e-4; cosine over 50 epochs with one constant
  warm-up epoch at 1e-5; scheduler stepped once per epoch. Augmentation: online random-resized-crop (no feature cache).
* RNG: `set_random_seed(seed)` before model construction and again before training (Gate5 convention).
  M2 and M3 start from identical initial tensors. The CPU data/augmentation stream is identical across
  variants (verified in preflight; each run records `data_stream_sha256`).
* Backbone: pinned BiomedCLIP (revision 9f341de…, weights sha 52cc993c…), frozen; fingerprint checked after every run.

## M3 optimizer / scheduler transition
One SGD optimizer and one scheduler, built exactly as for M2, span all 50 epochs. Stage 1 = epochs 1–10
(first 20% = 40·K steps); stage 2 = epochs 11–50 (160·K steps). Total steps equal M2's. Stage switching only
toggles `requires_grad` and the grounding flag; parameters without gradients are skipped by SGD (no momentum or
weight decay applied). The LR schedule is **not restarted**: stage 2 continues the original cosine schedule from
epoch 11 (no second warm-up, no extra schedule). Grounding modules start stage 2 with fresh (empty) momentum.
Context is not reset at the transition; its hash at transition is logged.

## Leakage / baseline
11 of 15 (K, seed) pairs have a historical M0 on the identical split/support/config/budget/seed
(`HISTORICAL_MATCHED_PROTOCOL`); K8/K16 × seeds 2/3 have none (`HISTORICAL_NOT_MATCHED`; M0 not retrained).
Existing M0 checkpoints are listed with sha256 for later evaluation without retraining. No VAL/TEST loader is
constructed during training. Patient independence remains unverified (as in Gate5).

## Artifacts
`runs/<id>/` (train.log, train_metrics.jsonl, COMPLETE.json, transient resume.pt), `checkpoints/<id>.final.pt`
(trainable-only tensors + reconstruction metadata), `STATUS.json`, `logs/runner.log`.
Resume: rerun `start_runner.ps1`; completed runs are validated and skipped, interrupted runs resume from the
last 5-epoch state, a run failing twice is not retried.
