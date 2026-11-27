# M5: Knowledge-Guided Two-Stage Learning (BTMRI)

## Scope

- BTMRI only: K ∈ {1,2,4,8,16} × seeds {1,2,3}.
- 15 training runs and 15 final-checkpoint evaluations on the Gate5 clean validation set.
- No TEST access, no M0–M4 execution and no LLM calls.

## Model

M5 is the unmodified M3 architecture: `pe_model.SingleBranchCCPL` constructed as `'M3'`. It has 1,788,288 adapted parameters: 3,072 in Stage 1 and 1,785,216 in Stage 2. It adds no trainable parameters.

The medical bank is a fixed, non-persistent buffer. It is never saved in checkpoints and never used at inference. Evaluation builds the plain M3-architecture model.

## Medical bank

Details are in `MEDICAL_BANK_MANIFEST.json`.

**Source.** The bank is recovered from `research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json` (the accepted v2 bank).

**Selection rule.** I used the `diagnostic` pool, keeping descriptions that meet all of these:
- `accepted = True`;
- `primary_eligible = True`;
- `S_specific`, with exactly one applicable class.

This gives 6 descriptions per class and 24 in total, with no exact duplicates. The text is used verbatim.

**Excluded.** The shared pools were not mixed into the class teachers:
- modality 10;
- anatomy 16;
- shared diagnostic context 12;
- tumor-group 7.

**Encoding.** Descriptions are encoded with the frozen BiomedCLIP `encode_text` and L2-normalized, the same convention as M3's SAR anchor. Agreement with the existing 512D cache: minimum cosine 0.99999988.

## Stage 1 (epochs 1–10, 40·K steps)

This is M3 Stage 1 (context only, grounding off, frozen global image features) plus two medical terms:

- **SCCM:** L_SCCM = mean_c ½‖t_c − m_c‖², where m_c = normalize(mean_j m_cj).
- **KDSP:** L_KDSP = KL(p_teacher ‖ p_student) with T = 1 and `batchmean` reduction.
  - Teacher selection is per image and per class: keep descriptions with |s − median| ≤ 3 · 1.4826 · MAD.
  - Fall back to all descriptions if J < 3, MAD = 0, or the filtered set is empty.
  - The teacher logits use the original logit scale. The teacher path is detached and uses no labels.
- **Total loss:** L = CE + SAR + 1.0·SCCM + 0.5·KDSP. The coefficients are fixed and untuned.

## Stage 2 (epochs 11–50, 160·K steps)

This is exactly M3 Stage 2:
- loss CE + SAR;
- context frozen;
- fixed α (0.2/0.4/0.1/0.2/0.3) from epoch 11;
- no medical path.

## Unchanged from M3

- supports, split and class map;
- seeding, giving identical initial tensors and augmentation stream;
- SGD with LR 0.0025, momentum 0.9 and weight decay 5e-4;
- 1-epoch constant warm-up, then a continuous per-epoch cosine schedule that is never restarted;
- batch size 1, 50 epochs, 200·K steps;
- 5-epoch resume states and final-checkpoint-only saving.
