# BiomedCCPL research consolidation (M1–M17)

A compact, verified summary of the BiomedCCPL research from M1 to M17, including the mechanistic studies
(Phase I / I-B, P1, P2/GDP) and the latest M3 + Shared experiments on BTMRI and Kvasir. It replaces the need to
read every historical report; every quantitative claim links back to its source artifact.

## Start here

| If you want to know… | Read |
|---|---|
| What to work on next, the exact M3 architecture, and what not to repeat | [CURRENT_DIRECTION_AND_AI_CONTEXT.md](CURRENT_DIRECTION_AND_AI_CONTEXT.md) |
| What has been learned, with mechanisms and evidence | [ESTABLISHED_FINDINGS.md](ESTABLISHED_FINDINGS.md) |
| What each model is and what it scored | [M1_M17_ARCHITECTURE_AND_RESULTS.md](M1_M17_ARCHITECTURE_AND_RESULTS.md) |
| Why a direction was kept, paused or dropped | [FAILURES_AND_RESEARCH_DECISIONS.md](FAILURES_AND_RESEARCH_DECISIONS.md) |

## Summary in five points

1. **M3 is the preferred backbone.** A 1.79 M-parameter model trained in two stages (context first, then
   grounding). It beats identically sized joint training by +3.45 pp and has the best native BTMRI K16
   (84.30%) and Kvasir K16 (82.42%) accuracy in the archive.
2. **Useful visual evidence exists, and most of it is shared across candidate classes.** The shared part
   varies across images and discriminates diseases; the class-specific residual is tiny and unhelpful.
3. **Improving grounding geometry did not improve accuracy.** Coverage, sharpness, separation and
   outlier-channel fixes (M13-B, GDP, M15, M16) each changed their target without a reliable gain.
4. **The classifier matters as much as the representation.** A support-fitted Global ridge gains +8.89 pp at
   BTMRI K16; grounded or shared evidence adds ~2–2.7 pp more, and shared readouts match full grounded readouts.
5. **Every added source both repairs and harms.** Global-anchored M3 + Shared helps BTMRI K4 (+5.21 pp) but
   loses correct native decisions on Kvasir K4/K16 (−2.46 / −2.42 pp). The proposed next step, native-anchored
   shared-evidence classification, is **not yet run**.

## Scope and protocol

- Datasets: BTMRI (4 classes, clean development VAL n = 1,106) and Kvasir (8 classes, official VAL n = 800).
  Phase I-B also probes BUSI, CTKidney and OCTMNIST.
- K ∈ {1, 2, 4, 8, 16} images per class; three support seeds. No TEST access in M1–M17.
- All results are development evidence; patient-level independence was not verified and Kvasir has 61
  unresolved near-duplicate candidates.
- This consolidation was produced from existing reports and aggregated tables. No model was trained,
  evaluated or run forward, and no GPU was used; a few means and SDs were recomputed on CPU from saved CSVs
  (marked where they appear).

## Provenance and Git status

Links are repository-relative. Many source directories (`docs/ccpl_*`, most `experiments/ccpl_*`) exist in the
local workspace at `F:\BiomedCCPL` but are **not yet committed**, so some links resolve locally but not on
GitHub. Committed sources include `experiments/ccpl_parameter_efficient_v1/` and
`docs/research_milestone_m3_m9/`. An earlier untracked draft knowledge base exists at
`docs/research_knowledge_base/`; it was used only as a pointer, and every number reused here was re-checked
against the original artifacts.
