# Failure Analysis (organised by mechanism)

This document collects the failures observed across M0–M9 and groups them by the mechanism that appears to be involved, not by experiment. Each finding has six parts:

1. observed evidence;
2. affected conditions;
3. supporting source files;
4. what is established;
5. what remains hypothetical;
6. the research implication.

The evidence consists of stored metrics, stored training logs and stored prediction logits. **No attention maps, activations or internal measurements beyond these exist, and none were created for this milestone.**

Definitions:
- **Compression** follows M8's pre-registered thresholds: median top-1 − top-2 margin < 0.5, or mean inter-class logit SD < 0.25 × the Global path's SD.
- **Collapse** means at least 80 % of the VAL predictions fall in one class. M4–M6 used a stricter 90 % rule.

---

## A. Optimisation instability

### A1. Seed sensitivity and low-shot instability

1. **Evidence.**
   - Average per-K accuracy SD across seeds: M1 7.00, M6 6.93, M2 6.70, M4 5.45, M9 5.27, M7 4.58, M5 4.20, M3 3.61, M8 3.03.
   - K1 SD: M4 11.77, M6 8.91, M5 8.14, M3 4.16, M8 1.74.
   - Single runs differ by up to 13 pp from their K mean. Examples: M5 K1 seed 3 at 70.89 against a 62.90 mean; M4 K1 seed 3 at 38.25 against 51.36.
2. **Affected.** Every variant; the effect is largest at K ≤ 4.
3. **Sources.** [`results/stability_comparison.csv`](results/stability_comparison.csv), [`results/raw_results_all_models.csv`](results/raw_results_all_models.csv).
4. **Established.** With 3 seeds, seed-to-seed variation at K ≤ 4 is of the same order as, or larger than, the mean differences between variants (0.1–3 pp). For example, M9 − M8 has a mean of +0.12 pp and an SD of the differences of 4.2 pp.
5. **Hypothetical.**
   - The seed effect bundles three sources: the support sample (seed-dependent), the initialisation and the augmentation stream. Which dominates is unknown.
   - Support-set composition is a plausible major contributor, because the supports differ by seed.
6. **Implication.** Report matched differences, worst seed and per-K SD for every new method. Treat sub-2-pp mean changes as unresolved without more seeds or another dataset.

### A2. Joint versus staged optimisation

1. **Evidence.**
   - Joint optimisation produced near-collapse runs: M1 K4 seed 2 at 28.75 %, and M2 K16 seed 2 at 65.55 %, where K16 SD was 10.27.
   - With the identical architecture, data stream and budget, the staged schedule of M3 gave +3.45 pp over M2 (11 / 1 / 3), and the average SD fell from 6.70 to 3.61. No M3 run collapsed.
2. **Affected.** M1 and M2 (joint); M3, M5 and M8 (staged).
3. **Sources.** [`experiments/ccpl_parameter_efficient_v1/evaluation/SUMMARY.md`](../../experiments/ccpl_parameter_efficient_v1/evaluation/SUMMARY.md), [`FINAL_EVALUATION_REPORT.md`](../../experiments/ccpl_parameter_efficient_v1/evaluation/FINAL_EVALUATION_REPORT.md).
4. **Established.** Staged training is more stable than joint training for this architecture on BTMRI.
5. **Hypothetical.** That the cause is gradient interference between the context and the grounding modules. Grounding modules also start Stage 2 with empty momentum and a decayed LR; neither factor was isolated.
6. **Implication.** Keep staged training as the default. Any return to joint training needs a mechanism-based justification.

### A3. Limits of class-balanced accumulation (M9)

1. **Evidence.**
   - Average SD rose from 3.03 (M8) to 5.27, and VGAP SD at K2 reached 14.25.
   - Stage-2 updates fell from 14,880 to 3,720.
   - Accumulated gradient norms reached 111.6 (K16 seed 2), 43.7 (K4 seed 1) and 37.9 (K16 seed 1).
   - K16 dropped to 79.63 from 82.07.
2. **Affected.** All M9 runs; most visibly K4 (seed spread 65.1–79.4) and K16 seed 1.
3. **Sources.** [`experiments/ccpl_class_balanced_learning_v1/OPTIMIZATION_STATISTICS.csv`](../../experiments/ccpl_class_balanced_learning_v1/OPTIMIZATION_STATISTICS.csv), [M9_ANALYSIS.md](M9_ANALYSIS.md).
4. **Established.** M9's combined change (aggregation, ordering, 4× fewer updates, 4× less frequent momentum and weight decay) degraded stability and high-K accuracy.
5. **Hypothetical.**
   - That the reduced update count is the main cause.
   - That class balancing itself is neutral or helpful.
   - Neither is tested.
6. **Implication.** Any future batching or balancing intervention must hold the optimizer-update count, or the effective learning rate, fixed.

## B. Logit compression

### B1. Compression is not collapse

1. **Evidence.**
   - In M5 K1 seed 3, every VAL margin is < 0.5 (median 0.08, inter-class SD 0.09), yet accuracy is 70.89 % and the largest predicted-class share is 38.6 %.
   - In M5 K1 seed 1 (median margin 0.04), the largest share is 53.9 %.
   - No run of any variant meets the 80 % single-class collapse rule. The highest observed share is 0.62 (M8 VGAP, K4 seed 2).
2. **Affected.** M5 K1 seeds 1 and 3; M7 K8 seed 2; M8 VGAP (4 runs); M9 VGAP (6 runs).
3. **Sources.** [`results/logit_margin_comparison.csv`](results/logit_margin_comparison.csv), computed from stored prediction logits; `FAILURE_FLAGS.csv` of M8 and M9.
4. **Established.**
   - Compression, meaning near-equal class logits, and collapse, meaning one class dominates predictions, are distinct failure modes.
   - The compressed runs still carry an informative argmax. Their decisions are fragile, because tiny logit changes flip them.
5. **Hypothetical.** That compression reflects the grounded text features converging toward a class-independent representation. Text features were not stored, so this cannot be checked.
6. **Implication.** Report margin and inter-class SD alongside accuracy. A run with good accuracy and compressed logits is not a healthy run.

### B2. The historical M7 K8 seed 2 failure

1. **Evidence.**
   - Accuracy 62.03 %, against 76.04 % (seed 1) and 80.02 % (seed 3) at the same K. Late training CE 1.33, against ln 4 = 1.386.
   - The stored grounded logits are severely compressed: median margin 0.05, inter-class SD 0.07, every margin < 0.5.
   - The **ungrounded** diagnostic logits from the same checkpoint, which use the same frozen context and the same image embeddings, are healthy: median margin 1.90, SD 2.99.
2. **Affected.** BTMRI.K8.seed2.M7.
3. **Sources.** [`experiments/ccpl_teacher_free_knowledge_v1/SUMMARY.md`](../../experiments/ccpl_teacher_free_knowledge_v1/SUMMARY.md), stored predictions `BTMRI.K8.seed2.M7.json` and `BTMRI.K8.seed2.M7.ungrounded_diagnostic.json`.
4. **Established.** The failure is located in the **grounded path**; the global (context-only) classifier of that checkpoint is intact. M3-style inference, which uses only the grounded logits, has no fallback.
5. **Hypothetical.** Why the grounded path failed in this run: Stage-2 optimisation, an α = 0.2 interaction, or the M7 knowledge-gradient context. This is unknown.
6. **Implication.** This case motivated M8's frozen Global anchor.

### B3. How M8/M9 fusion protects against grounded collapse

1. **Evidence.**
   - Compressed VGAP runs: M8 K1 seeds 1–2, K2 seed 1, K4 seed 1; M9 K1 seeds 1–3, K2 seed 1, K4 seeds 1–2.
   - **No Combined run is compressed in either model.** For M8 K1 seed 1, VGAP has median margin 0.06 and SD ratio 0.03, while Combined accuracy is 63.92 % against Global 63.65 %.
2. **Affected.** M8 and M9 at K ≤ 4.
3. **Sources.** `FAILURE_FLAGS.csv` and `LOGIT_MARGIN_STATISTICS.csv` of M8 and M9; [`results/complementarity_comparison.csv`](results/complementarity_comparison.csv).
4. **Established.**
   - Mathematically, a class-constant `s_V` leaves `argmax s_F = argmax s_G`.
   - Empirically, compressed VGAP runs show R_keep near 1 at K1 (M9 0.982; M8 0.964) and Combined accuracy close to Global.
5. **Hypothetical.** That fusion is the best fallback mechanism. A gate or a learned γ might preserve more; this was not tested.
6. **Implication.** Keep an explicit, frozen Global path in future architectures. Monitor how often VGAP is compressed.

### B4. Remaining compressed VGAP runs

M9 has 6 compressed VGAP runs and M8 has 4. All are at K ≤ 4. The VGAP path is still not reliably trained at low K. This is now harmless for the Combined prediction, but it means VGAP contributes little there (net gain +1.6 pp or less at K1 for both models).

## C. Incorrect discrimination

### C1. Strong logits do not imply correct discrimination

1. **Evidence.**
   - M8 K2 seed 3 VGAP is *not* compressed: median margin 1.82, SD ratio 0.99. Yet it has 44.58 % accuracy, and its glioma and normal recall are near zero (minimum 0.03).
   - The reverse also occurs: M5 K1 seed 3 has compressed logits with 70.89 % accuracy.
2. **Sources.** [`experiments/ccpl_global_anchored_grounding_v1/FAILURE_FLAGS.csv`](../../experiments/ccpl_global_anchored_grounding_v1/FAILURE_FLAGS.csv).
3. **Established.** Margin and spread measure confidence, not correctness. Confidently wrong class mappings exist.
4. **Implication.** Diagnostics need per-class recall and confusion matrices as well as margins.

### C2. Glioma–meningioma confusion

1. **Evidence.**
   - Meningioma has the lowest recall at K1 for every selected model: M3 25.2 %, M5 40.8 %, M8 22.4 %, M9 19.5 %.
   - It is also low at K4 for M5 (24.6 %) and M8 (25.0 %).
   - In M8 K4, VGAP's meningioma recall of 23.0 % drags Combined (25.0 %) below Global (42.1 %); the meningioma R_keep is 0.53.
   - The dominant meningioma error in the stored confusion matrices is a prediction of glioma. For example, M6 meningioma recall was lowest at most K, and M6's errors went mostly to glioma, per its stored summary.
2. **Affected.** All variants at K ≤ 4.
3. **Sources.** [`results/per_class_recall_comparison.csv`](results/per_class_recall_comparison.csv), [`results/class_complementarity_comparison.csv`](results/class_complementarity_comparison.csv), per-experiment `PER_CLASS_METRICS.csv`.
4. **Established.** Glioma versus meningioma is the hardest pair in this setting, and none of the M3–M9 interventions solved it at K ≤ 4.
5. **Hypothetical.** That the frozen BiomedCLIP global embedding does not separate these two tumour types well at the slice level. This is plausible, because both appear as intracranial masses, but it is not measured here.
6. **Implication.** A future mechanism should target **class-specific local evidence** for this pair, for example extra- versus intra-axial location and dural attachment. This is the motivation for knowledge-guided queries ([NEXT_RESEARCH_DIRECTION.md](NEXT_RESEARCH_DIRECTION.md)).

### C3. Pituitary errors

1. **Evidence.**
   - M3 K4 pituitary recall is 57.2 %, against 74.3 % at K2 and 83.7 % at K8.
   - M6 K8 seed 2 sent most pituitary images to normal brain.
   - M9 K16 seed 1 has VGAP pituitary recall 39.3 %, with 131 of 290 predicted meningioma, and Combined pituitary recall 55.5 % against M8's 77.2 %.
2. **Established.** Pituitary recall is unstable across K and seeds, and it fails in different directions: to meningioma in M9, to normal in M6.
3. **Hypothetical.** Sellar findings may be invisible on many axial slices, which would make the class depend on the slice plane. Slice plane and sequence are unknown for BTMRI, so this is unverified.

### C4. M9 K16 seed 1 deterioration

1. **Evidence.**
   - Combined 73.60 % against M8's 80.92 %, with the same Global (75.95 %).
   - VGAP 61.03 % against 76.76 %. VGAP normal recall 56.2 % (119 of 297 predicted glioma) and pituitary 39.3 %.
   - The run's largest accumulated gradient norm is 37.9.
2. **Established.** A VGAP-only degradation produced the largest single-run M9 − M8 drop (−7.32 pp).
3. **Hypothetical.** That the gradient spike, or the reduced update count, caused it. This is not tested.

## D. Knowledge-transfer limitations

1. **Evidence.**
   - The label-free teachers are weaker than the students: M5 54.9 % against a student Stage-1 train accuracy of 61.0 %, and M6 44.3 %. Both fall as K grows.
   - The better-sourced M6 bank gave a *lower* mean than M5: 70.07 against 72.07.
   - M7's knowledge gradient hit its 25 % norm cap in 80 % of steps, with a raw gradient cosine of 0.12 to CE. Its ungrounded diagnostic showed that most classification ability comes from the context alone.
   - In M5–M7, knowledge never reaches the grounding modules or inference.
2. **Affected.** M5, M6, M7.
3. **Sources.** `KNOWLEDGE_SUPERVISION.csv` of M5 and M6; [`experiments/ccpl_teacher_free_knowledge_v1/GRADIENT_SUMMARY.csv`](../../experiments/ccpl_teacher_free_knowledge_v1/GRADIENT_SUMMARY.csv); [M5_ANALYSIS.md](M5_ANALYSIS.md).
4. **Established.**
   - *Knowledge supervision of the shared Stage-1 context* did not reliably improve accuracy over M3 in any of three designs.
   - Bank quality alone (M5 → M6) did not fix this.
5. **Hypothetical.**
   - **Representation compatibility:** frozen BiomedCLIP text embeddings of long radiological descriptions may not align with slice-level image embeddings. Teacher accuracy near 45–55 % is consistent with this.
   - **Shared-context capacity:** a 4-token context shared by all classes may be unable to absorb class-specific knowledge. **This is an unverified hypothesis**; no capacity measurement exists.
   - **Supervision versus retrieval:** knowledge used as a *target* constrains the representation. Knowledge used as a *query* could instead select image evidence. Only the former was tested.
6. **Implication.** Stop tuning teacher losses. Test knowledge as a source of **queries for visual grounding**.

## E. Generalisation

1. **Evidence.**
   - **Train–VAL gaps.** Augmented-support training accuracy minus VAL accuracy:
     - M3: +12.7, +26.9, +21.9, +9.9 and −2.0 pp for K = 1…16 (final epoch).
     - M8: +19.7, +20.4, +10.6, +6.6 and +3.2 pp (epochs 46–50).
     - M9: +22.8, +21.0, +7.6, +6.5 and +2.5 pp (epochs 46–50).
   - **Supports and budgets.**
     - Supports are not nested across K, so each K is a different sample.
     - The optimizer budget scales as 200·K, from 200 to 3,200 updates.
     - α changes per K.
   - **Evaluation population.**
     - The same 1,106 VAL images serve every K and every variant, and VAL was used for development decisions across M1–M9.
     - The VAL set has 1,106 records but 1,096 unique hashes.
     - Patient independence is **unverified**: no patient identifiers exist ([`docs/BTMRI_GATE5_DATA_PROVENANCE.md`](../BTMRI_GATE5_DATA_PROVENANCE.md)).
2. **Established.**
   - Large train–VAL gaps at K ≤ 4 are compatible with overfitting to a few augmented supports.
   - Differences across K mix data quantity, support identity, budget and α.
3. **Hypothetical.**
   - That the gaps indicate overfitting rather than a train/VAL distribution difference. The training images are augmented supports, which is not the VAL distribution.
   - That patient overlap inflates VAL accuracy. Exact-hash disjointness is not proof of patient independence.
4. **Implication.**
   - Treat all reported numbers as **development-VAL estimates**, not unbiased performance.
   - Avoid further VAL-driven selection.
   - Before any claim of improvement, confirm on an independent split or held-out dataset under a pre-registered protocol.
