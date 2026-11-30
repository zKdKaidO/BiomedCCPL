# Failures and research decisions

What each direction tested, why it did not become the final architecture, and what to do with it now.
Historical implementations and results are **kept**; "discontinued" means "do not extend", not "delete".
Numbers are BTMRI clean VAL unless marked; full tables in
[M1_M17_ARCHITECTURE_AND_RESULTS.md](M1_M17_ARCHITECTURE_AND_RESULTS.md), mechanisms in
[ESTABLISHED_FINDINGS.md](ESTABLISHED_FINDINGS.md).

## Decision vocabulary

| Decision | Meaning |
|---|---|
| **RETAINED** | Part of the current architecture or protocol. |
| **ACTIVE** | Open research question on the current roadmap. |
| **PAUSED** | Kept as knowledge or control; do not extend unless a controlled comparison identifies a specific deficit. |
| **DISCONTINUED** | Tested form failed its objective; do not pursue in this form. |

## Decision table

| Direction | What was tested | Evidence | What failed | What we learned | Decision |
|---|---|---|---|---|---|
| M1 causal-only | Remove non-causal branch, NEM, orthogonality | 66.07 mean; K4 seed 2 = 28.75% | Fragile at K4 (SD 21.12) | Removing components alone is unstable; capacity alone is not the issue | DISCONTINUED (history) |
| M2 bottleneck attention | 128-D two-head attention, 1.79 M params | 68.92 mean; K16 SD 10.27 | Joint training unstable | Small attention suffices if trained well | Superseded by M3 |
| **M3 staged training** | Context first, then grounding | 72.36 mean; +3.45 pp vs M2; K16 84.30 ± 1.62 | Low-K variance remains (K2 SD 7.84) | Schedule matters more than size | **RETAINED – preferred backbone** |
| M4 visual-share ramp | Gradual α in Stage 2 | 69.71; K1 51.36 ± 11.77 | Low-K collapse (38.25% worst) | Ramp does not stabilize low K | DISCONTINUED |
| M5–M7 description supervision | Medical-description SCCM/KDSP, differential bank, gradient-conflict control | M5 72.07 (−0.29 vs M3, −1.95 macro-F1); M6 70.07; M7 70.11 | No stable gain; M5 won 8/15 pairs | Text knowledge changes errors but not reliably accuracy | PAUSED (M5 as knowledge reference) |
| M8 Global-anchored fusion | Fixed 0.5 Global + 0.5 VGAP | 71.51; preservation 92.0%, repair 26.7% | Below M3 (−0.85 pp, 4/15 wins) | Global anchor makes preservation/repair measurable | PAUSED (fusion family) |
| M9 gradient accumulation | Class-grouped updates | 71.63; preservation 94.7%, repair 21.2%; K16 79.63 ± 5.27 | Trades repair for preservation; K16 worse | Optimizer grouping shifts the trade-off, not the frontier | DISCONTINUED |
| M10 support-conditioned router | 8-parameter routed fusion | 71.35 vs fixed 71.51 | Router ≈ abstains; no gain | Disagreement cases lack a learnable routing signal at this budget | DISCONTINUED |
| M11 parallel correction | `s_G + ρ·(e − mean_c e)` | 70.13; local-only argmax 32.64% | Class-centred evidence near chance; K16 77.58 | Centring away shared evidence removes the useful part | DISCONTINUED |
| M12 fixed area pooling | 14 deterministic tokens, no prototype learner (1.19 M) | 71.51 = M8 with −602 K params | No accuracy gain; parameter reduction confounded | Learned prototypes are not required | PAUSED (efficient variant) |
| M13-A depth routing | Support-selected layer triple | 1 accepted route of 15 | Selector almost never fires (proxy margins < 0.03) | Support proxy too compressed with 1 image/class | PAUSED (unresolved) |
| M13-B coverage-constrained attention | Bound aggregation, mix to coverage | 70.80; 919 repairs vs 1,037 harms vs M12; K16 +2.56 | Shrinks class-dependent evidence by λ² = 0.25 | Broader coverage ≠ better evidence | DISCONTINUED |
| M14 GDP preservation hinge | One-sided margin keep on Global-correct | Harms 69.4 → 37.2, repairs 111.9 → 80.0; K4 −2.20 pp; outcome "E (inconsistent)" | Makes VGAP less decisive; repairs lost | Preservation pressure removes repairs with harms | PAUSED (no stronger penalties) |
| P1 sequential masks | 8 masks × 9 GDP checkpoints | K16 G011 +9.20 vs +2.81 / +3.68 alone; r(retrieval, native) = 0.04 | — (diagnostic) | Stage effects are conditional; retrieval ≠ native utility | RETAINED as method |
| Phase I / I-B probes | Fixed readouts of saved evidence | BTMRI K16 Global + S +4.2 pp; CTKidney −5.7 to −11.5 | — (diagnostic) | Evidence availability is dataset- and K-dependent | RETAINED as method |
| Removing shared evidence / forcing class-specific messages | D-only, centred evidence, distinctive-only interventions | D adds −0.3 / −3.9 / −0.1 pp; M11 32.64% local | Class-dependent part is tiny and unhelpful | Shared S carries the signal | DISCONTINUED |
| M15-A multiplicative conditioning | `h ⊙ (1+a)` | 61.15 / 72.78 / 81.89; +1.29 pp vs M15-B; ≈ GDP/M12 | No gain over GDP/M12; 98–99.9% early update on outlier channels; L3 inactive | Multiplication lets a shared gain reshape class geometry | PAUSED (mechanism knowledge) |
| M15-B additive conditioning | `h + RMS(h)·a` | 60.43 / 70.86 / 80.68 | Below GDP and M12 | Addition cannot reweight classes with a shared signal | DISCONTINUED |
| M16 SLIG | Support-centred latent multiplicative grounding | 60.61 / 72.60 / 81.92; −0.23 pp vs M15-A; outlier energy ~1–4% | No consistent accuracy gain; extra Stage-2 cost | Fixing channel concentration does not fix accuracy; K16 image dependence is real | **PAUSED** (no further expansion) |
| M16 + Full M17 on Kvasir | C8 readout on M16 | K1–K4 66.65 vs M3 + Shared 67.50; stopped after K8 s1 | Not better than cheaper M3 + Shared | Full multi-layer CLS readout offers no advantage over shared | **DISCONTINUED by user decision (2026-11-30)** |
| M17 multi-layer CLS readout as final classifier | C8 on M16/M15/M3 | M3 C8 84.18 vs Shared 84.33 at K16; M16 shared beats C8 3/3 K16 seeds | No advantage over shared-only | Candidate-specific CLS adds little beyond S | PAUSED |
| M17 Global-anchored Shared readout replacing native M3 | D4 on M3 | BTMRI K4 +5.21; Kvasir K4 −2.46, K16 −2.42 pp | Overturns correct native decisions | Anchor choice matters; gains over M0 hid the loss | Superseded by proposed NASEC (ACTIVE) |
| Final-projection redesign | Pre/post projection, normalization controls | −0.93 / +0.21 / −0.24 pp (raw proj.) | No consistent bottleneck found | Normalization matters more than projection | PAUSED |
| SAR ×16 (released-code loss pilot) | Scale-only loss fix | −2.26 pp over 9 pairs | Failed continuation gate | Gradient-scale imbalance is not fixed by scaling | DISCONTINUED (pre-M1, `experiments/biomedccpl_sar_scale16_pilot_v1`, not re-verified) |
| Fusion-weight tuning / joint retraining of M17 | — | Not run | — | No controlled deficit identified | Not on roadmap |

## Directions that should no longer be pursued, and why

1. **Geometry-targeted grounding fixes** (coverage, attention sharpness, separation, channel spreading) —
   M13-B, GDP mechanisms and M16 changed the targeted property and did not change accuracy reliably
   ([findings D](ESTABLISHED_FINDINGS.md#d-grounding-geometry-is-not-accuracy)).
2. **Removing or down-weighting shared evidence** to force class-specific messages — the shared component is the
   discriminative part ([findings C](ESTABLISHED_FINDINGS.md#c-shared-visual-evidence)).
3. **Stronger preservation penalties** — GDP showed they remove repairs together with harms
   ([findings H](ESTABLISHED_FINDINGS.md#h-preservationrepair-trade-off)).
4. **New routing stages / learned selectors** (M10, M13-A) — no measurable routing signal at current support
   sizes.
5. **M16 expansion and M16 + Full M17** — no consistent gain, higher cost; stopped by user decision. Do not
   complete the descoped Kvasir K8 s2–3 / K16 conditions.
6. **Additive conditioning (M15-B)** — dominated by multiplicative.

## What to preserve when designing anything new

- The **identity-compatible residual form** with zero-initialized output (M15/M16 trained stably).
- **Controls**: identity bypass, static-only, donor-image, support-mean, shared-only, adapted-Global ridge.
- **Paired repair/harm accounting** against the method's own native decision and against M3 Native.
- **Separate attribution** of classifier adaptation (E5 − E0) from evidence increments (E6/E9 − E5).
