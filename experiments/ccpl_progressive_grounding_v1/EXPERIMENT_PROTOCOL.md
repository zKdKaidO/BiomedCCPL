# M4 — Progressive Visual Grounding (BTMRI)

**Scope:** BTMRI only; K ∈ {1,2,4,8,16} × seeds {1,2,3} = 15 training runs + 15 final-checkpoint evaluations on the Gate5 clean validation split. No TEST access. No M0–M3 execution.

**Model:** M4 is the unmodified M3 architecture (`pe_model.SingleBranchCCPL`, constructed as M3): frozen BiomedCLIP encoders, single causal branch, 4 shared context tokens, 3 prototype learners (14 prototypes), grounding at blocks 3/7/11, 768→128 (2×64) bottleneck cross-attention, cosine classifier, CE + SAR (coefficient 1.0). Adapted parameters: 1,788,288 (Stage 1: 3,072; Stage 2: 1,785,216).

**Only intentional change — grounding coefficient during training.** h_new = α_t·h + (1−α_t)·u at all three grounding stages, with S = 4K steps/epoch:
- Stage 1 (epochs 1–10): identical to M3 (grounding off, context only).
- Stage 2A (epochs 11–15): context frozen; j = 1…N_ramp, N_ramp = 5S; α_t = 1 − (j/N_ramp)(1 − α_target), evaluated per optimizer step as α_target + (1 − j/N_ramp)(1 − α_target) so that α_t = α_target exactly at j = N_ramp. α_t is a Python float, never a parameter.
- Stage 2B (epochs 16–50): α_t = α_target.
- Inference: α_target (K1 0.2, K2 0.4, K4 0.1, K8 0.2, K16 0.3; historical values, untuned).

**Unchanged from M3:** support manifests, clean split, class map, seeding (`set_random_seed(seed)` before construction and again before training → identical initial tensors and augmentation stream), SGD lr 0.0025, continuous cosine schedule with 1-epoch constant warm-up stepped per epoch (never restarted), batch 1, 50 epochs / 200·K steps, 5-epoch resume states, final-checkpoint-only saving.

**Code:** `pg_common.py` (constants, α_t schedule), `pg_model.py` (subclass that only sets `alpha`), `pg_train.py` (M3 loop + per-step α_t), `runner.py` / `start_runner.ps1` / `status.ps1`, `preflight.py`, `evaluate.py`, `analyze.py`, `build_xlsx.py`. Data binding, model and helpers are imported unchanged from `../ccpl_parameter_efficient_v1`.

**Evaluation:** reuses `evaluation/code/eval_runs.py` helpers (validation manifest, Dassl test-time transform, batch 16, `metrics_from_predictions`). Each final checkpoint is evaluated once. All runs are kept in statistics; no checkpoint selection.
