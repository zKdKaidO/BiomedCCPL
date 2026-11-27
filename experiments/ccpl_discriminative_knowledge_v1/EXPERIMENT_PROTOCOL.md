# M6: M5 with the Discriminative Medical Knowledge Bank (BTMRI)

## Research question

Does a more discriminative medical knowledge bank improve few-shot classification? The architecture, losses, parameter count and training strategy all stay the same.

## The only intentional difference from M5

M6 uses a different medical bank.

| | M5 | M6 |
|---|---|---|
| Source | `research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json` (sha `c254234c…`) | `research/discriminative_medical_bank_v1/SELECTED_KNOWLEDGE.json` (sha `085a8ab9…`) |
| Descriptions | 24, 6 per class | 24, 6 per class |
| Organisation | built per disease | built from pairwise differential diagnosis |

The selection rule, encoding (frozen BiomedCLIP `encode_text`, fp32, L2), bank shape `[4, 6, 512]` and bank cache convention are unchanged. Details are in `MEDICAL_BANK_MANIFEST.json`.

The new bank was frozen before training. No training accuracy, historical prediction errors, VAL or TEST data were used to build it.

## Code

The code is copied from `experiments/ccpl_knowledge_guided_v1`. The M5 directory itself is not modified.

The only changes:
- labels renamed from M5 to M6;
- the bank source path, with a SHA check, in `kg_common.py` and `prepare_bank.py`;
- `prepare_bank.py` drops M5's agreement check against an existing cache, because the new bank has no prior cache;
- extra read-only identity checks against M5's sealed `COMPLETE.json` records: initial tensors, augmentation stream and support hashes. No M5 metrics are read.

The loss code (`kg_model.py`) and the training loop (`kg_train.py`) are byte-for-byte M5 apart from the M5→M6 label strings.

## Model

This is unchanged from M5:
- frozen BiomedCLIP;
- 4 shared context vectors;
- one causal branch;
- the original Prototype Learners, with 14 visual prototypes in each of 3 grounding stages;
- Bottleneck Cross-Attention with dimension 128 and 2 heads;
- the original α values (0.2/0.4/0.1/0.2/0.3).

There are 1,788,288 adapted parameters: 3,072 in Stage 1 and 1,785,216 in Stage 2.

## Stage 1 (epochs 1–10, 40·K steps)

VGAP is off and only the context is trained. The loss is L = CE + SAR + 1.0·SCCM + 0.5·KDSP, using M5's exact implementations:
- MAD filter of 3 × 1.4826;
- teacher computed per image and per class, with no labels and detached;
- T = 1.

## Stage 2 (epochs 11–50, 160·K steps)

The context is frozen. The Prototype Learners and Bottleneck Cross-Attention are trained with L = CE + SAR. There is no medical path and no scheduler restart.

## Inference

Inference uses the plain M3-architecture model. The bank is never loaded.

## Scope

- BTMRI only: K ∈ {1, 2, 4, 8, 16} × seeds {1, 2, 3}.
- 15 training runs and 15 final-checkpoint evaluations on the Gate5 clean VAL manifest (`f0ebfa81…`).
- No TEST evaluation and no M0–M5 executions.
- The supports, initialisation, augmentation stream, SGD settings (LR 0.0025, momentum 0.9, WD 5e-4), cosine schedule, batch size 1 and 200·K step budget are all as in M5.
