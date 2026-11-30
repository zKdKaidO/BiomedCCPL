# Established findings, M1–M17

Each finding follows **Research question → Mechanism → Evidence → Interpretation → Limitation**, and carries
one evidence label:

| Label | Meaning |
|---|---|
| **VERIFIED OBSERVATION** | A measured number in a saved artifact, re-read for this document. |
| **SUPPORTED CONCLUSION** | Consistent across seeds/K or across several studies; interpretation still bounded. |
| **MIXED EVIDENCE** | Sign or size depends on K, dataset, seed or protocol. |
| **WORKING HYPOTHESIS** | Plausible explanation that no experiment has isolated. |

Scope that applies everywhere: BTMRI clean development VAL (n = 1,106) and Kvasir official VAL (n = 800),
three support seeds, no TEST, no patient-level independence check. **Probe accuracy measures how accessible
information is to a specific readout; it is not a measurement of information content or mutual
information.** Triplets are K1 / K4 / K16. Model definitions:
[M1_M17_ARCHITECTURE_AND_RESULTS.md](M1_M17_ARCHITECTURE_AND_RESULTS.md).

---

## A. Architecture efficiency: M1–M3

**Question.** Can the released BiomedCCPL (M0, 14.8 M adapted parameters) be simplified without losing
accuracy?

**Mechanism.** M1 removed the non-causal branch, NEM and orthogonality (7.7 M). M2 replaced three 768-D
attention modules by two-head 128-D bottlenecks (1.79 M, −88% vs M0). M3 kept M2's network and changed only
the **schedule**: 10 epochs learning the context alone (ungrounded Global cosine, 3,072 parameters), then 40
epochs learning prototype learners and cross-attention with the context frozen.

**Evidence.**
- VERIFIED: 15-run means M1 66.07, M2 68.92, **M3 72.36**, M0 69.41 (11 matched runs). M1 K4 seed 2 collapsed to
  28.75%; M2 K16 SD 10.27 pp; M3 avg per-K SD 3.61 pp and K16 84.30 ± 1.62.
  [stability_comparison.csv](../research_milestone_m3_m9/results/stability_comparison.csv)
- VERIFIED: M3 − M2 = **+3.45 pp** over 15 matched pairs (11 wins / 1 tie / 3 losses).
  [evaluation SUMMARY.md](../../experiments/ccpl_parameter_efficient_v1/evaluation/SUMMARY.md) ·
  [MATCHED_COMPARISONS.csv](../../experiments/ccpl_parameter_efficient_v1/evaluation/MATCHED_COMPARISONS.csv)
- VERIFIED: M3 K16 (84.30) remains the highest **native** BTMRI K16 mean of all matched models M0–M16
  (M8 82.07, GDP 82.01, M16 81.92). [M16 SUMMARY](../ccpl_support_centered_latent_grounding_m16_v1/SUMMARY.md)
- VERIFIED: on Kvasir, M3 Native is 74.75 at K4 and 82.42 at K16, above Native Global (69.08 / 74.96), M16
  Native K4 (70.54) and M0 K16 (81.46).

**Interpretation.** SUPPORTED: the auxiliary branch, NEM, orthogonality and full-width attention are not
needed for this level of accuracy, and **learning class names before learning how images modify them**
stabilizes training with the same parameters. M3 is a strong, cheap backbone.

**Limitation.** Branch removal and losses were removed together in M1, so their individual necessity is not
isolated. Why staging helps (optimization stability, prompt quality, or reduced co-adaptation) is untested.
M3 still has large low-K variance (K2 SD 7.84). All numbers are below the paper's TEST figures under a
different protocol.

---

## B. Visual evidence availability

**Question.** Do frozen patch features, pooled prototypes and retrieved messages contain predictive
structure that the native classifier does not already use?

**Mechanism.** Phase I-B builds fixed, parameter-light readouts (cosine nearest-centroid over support
centroids) on saved tensors: `z` (Global), `X` (mean patch), `P` (mean prototype), `S` (candidate-mean
retrieved message). Global + local features are block-normalized so Global carries half the energy.

**Evidence.**
- VERIFIED: BTMRI M0 seed 1, Global + S(L3+L7+L11) vs Global centroid: +0.5 (CI −1.3, +2.4) / **+2.3 (+1.1,
  +3.6)** / **+4.2 (+2.9, +5.6)** pp; K16 repairs/harms 52 / 5. At K16 **S alone (83.2%) beats the Global
  centroid (79.7%)** and the native M0 (75.5%).
  [INCREMENTAL_GLOBAL_UTILITY.csv](../ccpl_incremental_evidence_utility_v1/INCREMENTAL_GLOBAL_UTILITY.csv) ·
  [Phase I-B README](../ccpl_incremental_evidence_utility_v1/README.md)
- VERIFIED: across 119 BTMRI readouts, Global + local beats Global in 110 (69 with CI > 0).
- VERIFIED (counter-evidence): CTKidney K1–K8 loses 5.7–11.5 pp (all CIs < 0); OCTMNIST K1/K2/K8 also loses.
- VERIFIED: GDP checkpoints, P2: S centroid 53.9 / 65.6 / 79.3%; Global + S adds +1.7 / +2.0 / +3.25 pp over
  the Global centroid, positive in 9/9 runs but CI > 0 in only 6/9.
  [GDP SUMMARY](../ccpl_global_decision_preservation_p2_v1/SUMMARY.md)

**Interpretation.** SUPPORTED on BTMRI at K ≥ 4: intermediate visual evidence carries **incremental
predictive utility** beyond Global under fixed readouts, and sometimes more than the native classifier
realizes. MIXED across datasets: when shallow features are weakly class-aligned (CTKidney), adding them harms.

**Limitation.** Phase I-B S exists only for M0 seed 1. Readouts use the same supports that adapted the
checkpoint. Nearest-centroid accuracy is a lower bound on accessibility, not an information measure.

---

## C. Shared visual evidence

**Question.** If the retrieved message is almost identical for all candidate classes, can it still help
discriminate diseases?

**Mechanism.** Decompose the retrieved message for image x and candidate c as
`U(x,c) = S(x) + D(x,c)`, with `S(x) = mean_c U(x,c)` and `Σ_c D(x,c) = 0`. Three different axes must be kept
apart:

| Axis | Question | Measured by |
|---|---|---|
| Across-candidate variation | Does evidence differ between classes **for one image**? | energy of D |
| Across-image variation | Does S differ between **images of different diseases**? | S centroid / ridge accuracy |
| Predictive utility | Does adding S to a classifier change correct decisions? | paired gain, repairs/harms |

S can be nearly constant across candidates yet vary strongly across images. A classifier with **class-specific
weights** on S (centroids or per-class ridge columns) can then separate diseases even though the native
cosine `t(x,c)·z` cannot exploit a candidate-constant shift.

**Evidence.**
- VERIFIED: in GDP, S carries 95–100% of U energy; median class-dependent energy fraction 0.00–0.05; D at L11 is
  exactly zero for 241/1,106 images at K1 seed 3. [GDP SUMMARY](../ccpl_global_decision_preservation_p2_v1/SUMMARY.md)
- VERIFIED: D added to Global **lowers** accuracy (−0.3 / −3.9 / −0.1 pp, down to −21 pp for single layers);
  S beats a shuffled-support control in all 6 K4/K16 runs (p ≤ 0.01).
- VERIFIED: M13 found inter-class cosine of U ≈ 0.98–1.00 at every slot.
  [M13 SUMMARY](../ccpl_m13_research_comparison_v1/SUMMARY.md)
- VERIFIED: M16 class-residual energy at L11 is 0.16 / 0.70 / 0.23%; shared-only native intervention changes
  accuracy by ≤ 0.1 pp. [M16 decision](../ccpl_support_centered_latent_grounding_m16_v1/NEW_KNOWLEDGE_AND_RESEARCH_DECISION.md)
- VERIFIED: M17 retrieved-shared readout reaches 61.97 / 72.30 / **84.03%** and beats Full M17 (83.79) in all
  three K16 seeds. [M17 REPORT §G](../ccpl_final_classification_m17_v1/REPORT.md)

**Interpretation.** SUPPORTED: shared evidence is **image-discriminative even when it is candidate-shared**.
Removing it because "it is the same for every class" removes the component that actually carries the signal
(GDP, M15, M16, M17 all agree). MIXED: an earlier T2 residual study showed that retraining without S can hurt
strongly on Kvasir K16 (A2 53.75% vs A0 81.46%) but not uniformly (BTMRI K8 A3 > A0) — see
`experiments/cep_t2_grounding_v1/T2_RUN_METRICS.csv` (not re-verified here).

**Limitation.** The usefulness of S depends on a readout with class-specific weights; native cosine scoring
cannot use a candidate-constant shift except through multiplicative or propagated effects (§F).

---

## D. Grounding geometry is not accuracy

**Question.** Do homogenization, magnitude imbalance, separation, coverage and channel concentration explain
classification quality?

**Evidence (all VERIFIED unless marked).**

| Property | Observation | Accuracy consequence | Source |
|---|---|---|---|
| Homogenization | Grounding lowers text class separation in 99–100% of images; median L11 retention 0.15–0.20 (M12/M13) | M12 still matches M8 (71.51) | [M13 SUMMARY](../ccpl_m13_research_comparison_v1/SUMMARY.md) |
| Coverage | M13-B raised L11 effective coverage from ~50–70 to ~140–170 patches | −0.71 pp vs M12; 919 repairs vs 1,037 harms | same |
| Attention sharpness | GDP sharpened L11 attention (entropy 0.42/0.08/0.09 vs 0.54/0.30/0.26) and halved VGAP logit spread | Harms −46% but repairs −29%; net unchanged | [GDP SUMMARY](../ccpl_global_decision_preservation_p2_v1/SUMMARY.md) |
| Inter-class separation | M15-A raised separation at 11_11 by +22.7% (K16) | +1.29 pp over M15-B; ≈ GDP/M12 | [M15 decision](../ccpl_conditional_grounding_interaction_m15_v1/NEW_KNOWLEDGE_AND_RESEARCH_DECISION.md) |
| Channel concentration | M16 cut L3 update energy on top-10 channels from ~99% (M15-A) to 1.4–1.8% | M16 − M15-A = −0.54 / −0.18 / +0.03 pp | [M16 SUMMARY](../ccpl_support_centered_latent_grounding_m16_v1/SUMMARY.md) |

**Interpretation.** SUPPORTED: each geometric property was **successfully changed** by the targeted
mechanism, and none produced a reliable accuracy gain. Accuracy depends on which side of the decision
boundary specific images move to (repairs vs harms), not on aggregate geometry. Geometry is a diagnostic, not
an objective.

**Limitation.** Every intervention also changed parameters, training dynamics or scoring; no study varied a
single geometric property in isolation.

---

## E. Sequential grounding: roles of L3, L7, L11

**Question.** Does each grounding stage help on its own, together, or only through later stages?

**Mechanism.** P1 masks grounding stages on fixed GDP checkpoints (`G` + bits for L3/L7/L11). Because the
grounded CLS propagates, disabling L3 changes the query used at L7 and L11 (a total downstream effect, not a
direct head ablation). M15/M16 repeat the factorial on their own checkpoints.

**Evidence.**
- VERIFIED (P1, Combined accuracy, from
  [AGGREGATED_CONFIGURATION_METRICS.csv](../ccpl_sequential_grounding_interaction_p1_v1/AGGREGATED_CONFIGURATION_METRICS.csv)):

  | Mask | K1 | K4 | K16 |
  |---|---:|---:|---:|
  | G000 (Global only) | 60.34 | 69.41 | 72.75 |
  | G100 (L3) | 59.34 | 68.99 | 72.85 |
  | G010 (L7) | 62.09 | 68.93 | 75.56 |
  | G001 (L11) | 60.82 | 70.64 | 76.43 |
  | G011 (L7+L11) | 61.33 | 71.01 | **81.95** |
  | G111 (all) | 61.03 | 71.07 | 82.01 |

  At K16, L7 alone +2.81 pp and L11 alone +3.68 pp, but together **+9.20 pp** (interaction ≈ +2.7 pp).
- VERIFIED: GDP K16 Shapley L11 +5.1, L7 +3.9, L3 +0.3 pp. Under M15-A: L11 +8.0, L7 +0.9, L3 +0.2. Under
  M16: L11 8.23, L7 0.85, L3 0.08. The positive L7×L11 interaction **disappears** under M15/M16 (−0.30 to −0.90
  pp). [M15 decision](../ccpl_conditional_grounding_interaction_m15_v1/NEW_KNOWLEDGE_AND_RESEARCH_DECISION.md)
- VERIFIED: P1 retrieval quality vs native accuracy: Global+S centroid improved in 19/45 downstream contrasts;
  signs disagreed in 20; Pearson r = +0.04 (GDP), −0.55 (M15-A), −0.24 (M15-B).
  [P1 README](../ccpl_sequential_grounding_interaction_p1_v1/README.md)
- VERIFIED: M15 final-stage mediation: earlier grounding acts through the **propagated text state**
  (mean |margin| share ΔH 0.0174 vs ΔU 0.0031).
- VERIFIED: Phase I-B on BTMRI: L3 is the **weakest standalone** layer but the **best Global complement** (K4 S:
  Global + L3 75.8% vs Global + L11 70.4%); in GDP P2, L3 is the strongest single complement in 5/9 runs. On
  CTKidney/OCTMNIST L3 is the most harmful addition.
- VERIFIED: M17 direct-readout Shapley L3 0.83 / 0.66 / 0.51, L7 0.05 / −0.79 / 0.51, L11 −0.49 / 1.19 / 1.13 pp —
  a very different ranking from native-intervention Shapley.

**Interpretation.** SUPPORTED: four quantities must not be conflated:

| Quantity | What it measures | Typical BTMRI result |
|---|---|---|
| Standalone utility | layer alone vs Global | L11 strongest, L3 weakest |
| Complementary utility | Global + layer in a fixed readout | L3 often strongest (dataset-specific) |
| Native grounding intervention | mask a stage in a trained checkpoint | L11 dominant; L7×L11 synergy only under scalar interpolation |
| Direct classifier readout | layer block in a refitted ridge | small, K-dependent, different ranking |

L11 is the decisive native stage; L3 grounding is almost inactive natively; L7's role depends on the operator.
**Better downstream evidence does not imply better native classification**, because native scoring,
class competition and propagation sit between retrieval and the decision.

**Limitation.** Checkpoints were trained with all stages on; masks measure checkpoint-specific total effects.
Oracle-best layer subsets differ across seeds (Kendall τ 0.02–0.33); there is no validated inference-time
selector.

---

## F. Static and dynamic conditioning (M15, M16)

**Question.** Is grounding's benefit image-specific evidence, or a learned task-level transformation of the
text?

**Evidence.**
- VERIFIED (M15): 82–99.6% of conditioning energy is **image-constant**; across-class variance ≤ 0.7%.
- VERIFIED (M15): at K ≤ 4, replacing the image's evidence with a support-mean constant (C3) or another image's
  evidence (C4) changes accuracy by ≤ 0.4 pp, while the identity bypass costs up to 3.4 pp. At K16 donor
  evidence costs 4.1 pp (A) and 6.5 pp (B).
- VERIFIED (M15): multiplicative A beats additive B in 7/9 pairs (+1.29 pp) because `h ⊙ (1+a)` with a shared
  `a` reweights each class's own text state differently; addition shifts all classes equally.
- VERIFIED (M15): A's updates at L3/L7 put 98–99.9% of energy on H's ten largest-magnitude (outlier) channels.
- VERIFIED (M16): support-centring and bounded latent projection reduce that to 1.4–3.7%; full − static-only =
  0.09 / 0.69 / **3.41** pp; native − donor = 0.12 / 0.75 / **9.34** pp (M15-A: −0.24 / 0.06 / 4.10).
  Static and dynamic Shapley: 0.18 / 1.84 / 3.69 and 0.09 / 1.36 / 5.47 pp with a negative interaction
  (−4.13 pp at K16). [M16 decision](../ccpl_support_centered_latent_grounding_m16_v1/NEW_KNOWLEDGE_AND_RESEARCH_DECISION.md)
- VERIFIED: M16 − M15-A Native = −0.54 / −0.18 / +0.03 pp (M16 ahead in 3/9).

**Interpretation.** SUPPORTED: at K ≤ 4 most native grounding benefit is an **image-independent text
adaptation**; genuine image-dependent use appears at K16. M16 fixed the specific pathologies it targeted
(outlier channels, absence of image dependence at K16) **without** improving accuracy, because the benefits
of static and dynamic paths overlap and early layers stay nearly inactive.

**Limitation.** One hyper-parameter setting, final checkpoints only, BTMRI only. Whether image-constant
conditioning at low K is an optimization outcome or a capacity limit is unresolved.

---

## G. Final classification (M17)

**Question.** Is the remaining error caused by the representation or by the classifier that reads it?

**Evidence.**
- VERIFIED: fitting an anchored Global ridge alone (E5 − native Global) gives **+1.63 / +2.41 / +8.89 pp** on
  BTMRI (3/3 seeds positive at every K). The native Global classifier is far from what a support-fitted
  linear readout of the same `z` achieves at K16.
- VERIFIED: grounded increment beyond that adapted Global: M16 E9 − E5 = 0.39 / 1.05 / 2.14 pp; shared
  increment M3 E6 − E5 = 0.21 / 1.05 / 2.68 pp.
  [ATTRIBUTION_SUMMARY.csv](../ccpl_final_classification_m17_e1_m3_v1/recovery_v2/ATTRIBUTION_SUMMARY.csv)
- VERIFIED: shared readout competes with the full grounded CLS readout (M16 K16 84.03 vs 83.79; M3 K16 84.33 vs
  84.18).
- VERIFIED: support-centring of grounded blocks adds 0.63 / 1.54 / 3.16 pp; candidate-specific rows add only
  0.30 / 1.02 / 0.36 pp over class-mean CLS.
- VERIFIED: post-grounding vs pre-grounding CLS under the same ridge: L3 +18.75 / +26.49 / +45.63 pp, L11
  −9.04 / +7.02 / +8.86 pp; but post-grounding CLS is **below** shared retrieved evidence at every layer and K.
- VERIFIED (projection): M3 raw projection vs pre-projection under magnitude-preserving ridge −0.93 / +0.21 /
  −0.24 pp; normalization +0.78 / +0.78 / +0.27 pp; M16 pre-projection vs normalized final +0.15 / −0.06 /
  −0.39 pp. [PROJECTION.csv](../ccpl_final_classification_m17_e1_m3_v1/recovery_v2/PROJECTION.csv)
- VERIFIED (low shot): anchored − unanchored full readout +19.74 / +10.52 / +2.26 pp; K1 seed SD 4.40 → 1.09.
  Effective support Gram rank 3.48 / 7.11 / 8.80.
- VERIFIED: backbone ranking depends on scoring: M3 Native leads M16 Native by 2.38 pp at K16, but the gap
  shrinks to 0.30 (Shared) and 0.39 pp (Full) under identical readouts.

**Interpretation.**
1. SUPPORTED: **native Global classification has an adaptation limitation**; most K16 readout gain is
   classifier adaptation, not grounding.
2. SUPPORTED: grounded representations contain **accessible** predictive structure beyond adapted Global,
   growing with K.
3. SUPPORTED: **shared evidence is competitive with full grounded CLS** readouts.
4. MIXED / unresolved: the final projection has **not** been shown to be the dominant bottleneck.
5. SUPPORTED (methodological): classifier adaptation and grounding contributions must be measured
   separately — always against an adapted-Global control, not only against native or M0.
6. WORKING HYPOTHESIS: **low-shot support reliability** (narrow support span, unrepresentative draws such as
   Kvasir K1 seed 3) drives low-K variance; the anchor supplies class structure when the span is narrow.
   Representativeness has not been separated from optimization history or anchor quality.

**Limitation.** Fixed coefficient 0.1 chosen on BTMRI; supports reused; three seeds; no independent test.

---

## H. Preservation–repair trade-off

**Question.** Why can adding a useful information source fail to improve accuracy?

**Mechanism.** For a base decision rule B and an augmented rule A on the same images:

```text
Δacc = (repairs − harms) / N
repairs = #{B wrong → A right},   harms = #{B right → A wrong}
```

A new source changes the winner only where its contribution exceeds the base margin. A source that favours
the true class on many base errors also, unless perfectly calibrated, favours a rival on some base-correct
images with small margins. Phase I-B showed the mechanism directly: a Global error is repaired **only** when the
local readout itself prefers the true class (repair rate 0.00 otherwise), and harms occur almost only when the
local readout prefers the rival (BTMRI K16 S: harm rate 0.1% vs 19%).
[MARGIN_CORRECTION_ANALYSIS.csv](../ccpl_incremental_evidence_utility_v1/MARGIN_CORRECTION_ANALYSIS.csv)

**Evidence.**
- VERIFIED: M8 → M9: Global preservation 92.0 → 94.7% but repair 26.7 → 21.2%; net +2.88 → +3.00 pp.
  [complementarity_comparison.csv](../research_milestone_m3_m9/results/complementarity_comparison.csv)
- VERIFIED: GDP vs M12: harms 69.4 → 37.2, repairs 111.9 → 80.0 per run, net 3.84 → 3.87 pp; K4 −2.20 pp, K16
  +1.33 pp.
- VERIFIED: P1: 108 Combined stage additions repaired 4,899 and overturned 3,294 decisions (pooled, not
  independent); the added stage's own shared probe was right on 39.3% of the overturned cases.
- VERIFIED: Kvasir M3 + Shared vs M3 Native: K4 62 repairs / 82 harms, K16 35 / 55 per seed.

**Interpretation.** SUPPORTED: a useful source can repair and harm simultaneously; **preservation pressure
removes repairs together with harms** (GDP), and **unrestricted replacement removes useful native decisions**
(Kvasir). Accuracy alone hides this; always report both counts and both conditional rates.

**Limitation.** Pooled counts repeat the same images across seeds and conditions; they are descriptive.

---

## I. Current architecture selection

**Question.** Which backbone and classifier should future work start from?

**Evidence.**
- BTMRI: M3 Native 62.33 / 67.66 / 84.30; M3 + Shared 62.18 / 72.88 / 84.33; M16 Native 60.61 / 72.60 / 81.92;
  M16 + Full M17 62.36 / 72.88 / 83.79.
- Kvasir: M3 Native 74.75 (K4) / 82.42 (K16); M3 + Shared 72.29 / 80.00; M16 + Full 70.42 (K4), K16 not run.
- Over Kvasir K1–K4, M3 + Shared (67.50) ≥ M16 + Full (66.65); M3 wins all seeds at K1 and K4.
- M16 requires an extra Stage-2 (229–1,473 GPU-s per condition) and 14-token pooling; M3 + Shared requires
  only a CPU ridge fit on M3 activations.

**Interpretation.** SUPPORTED, with explicit bounds:
- **M3 is the preferred backbone**: equal-or-better accuracy than M16 under matched readouts, simpler, cheaper,
  and best native K16 on both datasets.
- **M3 Native and M3 + Shared are different classifiers.** M3 + Shared helps on BTMRI K4 (+5.21 pp) and Kvasir
  K1/K2/K8, but is **worse than M3 Native on Kvasir K4 (−2.46 pp) and K16 (−2.42 pp)** and essentially equal on
  BTMRI K1/K16. Its 5-K Kvasir mean (71.93) only matches M3 Native (71.83). A gain over historical M0 does **not**
  establish a classifier improvement over native M3.
- This is a **classifier limitation**: the Global-anchored residual is fitted against a weaker anchor than the
  native M3 decision, so it can overturn correct native decisions. This motivates the proposed
  Native-Anchored Shared Evidence Classification ([CURRENT_DIRECTION_AND_AI_CONTEXT.md §6](CURRENT_DIRECTION_AND_AI_CONTEXT.md#6-proposed-next-experiment-native-anchored-shared-evidence-classification)).

**Limitation.** M3 vs M16 differ in backbone, readout features and training together; no claim that M3 is
intrinsically better. Two datasets, three seeds, development VAL only; no universal superiority is claimed.

---

## Claim index

| # | Claim | Label | Section |
|---|---|---|---|
| 1 | Staged training (M3) beats joint training (M2) with identical parameters | VERIFIED (+3.45 pp, 11/15) | A |
| 2 | Intermediate visual evidence adds predictive utility beyond Global on BTMRI K ≥ 4 | SUPPORTED | B |
| 3 | Shallow-layer evidence harms on CTKidney/OCTMNIST low K | VERIFIED | B |
| 4 | Candidate-shared evidence is image-discriminative; removing it is not beneficial | SUPPORTED | C |
| 5 | Class-dependent residual D has negative incremental utility in GDP | VERIFIED | C |
| 6 | Improving geometry (coverage, sharpness, separation, channel spread) did not improve accuracy | SUPPORTED | D |
| 7 | L11 dominates native grounding; L3 is natively inactive | SUPPORTED | E |
| 8 | L7×L11 synergy depends on scalar interpolation | VERIFIED | E |
| 9 | Retrieval-quality gains do not predict native gains | VERIFIED (r = 0.04) | E |
| 10 | Low-K grounding benefit is mostly image-independent | SUPPORTED | F |
| 11 | Classifier adaptation explains most of the K16 readout gain | SUPPORTED | G |
| 12 | Shared readout ≈ full grounded readout | SUPPORTED | G |
| 13 | Projection is the dominant bottleneck | NOT ESTABLISHED | G |
| 14 | Low-shot variance is driven by support reliability | WORKING HYPOTHESIS | G |
| 15 | Preservation and repair trade off | SUPPORTED | H |
| 16 | M3 + Shared replacing M3 Native loses decisions on Kvasir K4/K16 | VERIFIED | I |
| 17 | Native anchoring will preserve those decisions | WORKING HYPOTHESIS (untested) | I |
