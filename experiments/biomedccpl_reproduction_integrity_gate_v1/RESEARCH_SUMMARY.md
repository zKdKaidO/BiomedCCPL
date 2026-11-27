# Reproduction integrity gate v1

**Scientific gate: BLOCKED for further GPU mechanism work and published-method generalization. Record integrity: PASS.** The archived results are real and reconstructible, but the three published-method reproductions are not established. BTMRI also fails a clean independent-holdout interpretation because of inherited byte-identical support/TEST samples.

All work here is CPU analysis of archived records, file hashes, source and TRAIN image metadata/channel values. Training, optimizer updates, model construction, GPU calls and new TEST inference: zero. Previous artifacts, source and splits were not edited. Historical TEST predictions were read only to reconstruct already reported metrics; they were not used to select a new model, seed or hyperparameter.

## Published versus archived K4 TEST

| Dataset | Published Accuracy | Recomputed Accuracy, sample SD | Gap (pp) | Macro-F1 | Balanced Accuracy |
|---|---:|---:|---:|---:|---:|
| BTMRI | 84.45 ± 1.67 | 75.73 ± 5.43 | -8.72 | 75.75 ± 4.82 | 75.39 ± 5.32 |
| BUSI | 62.29 ± 11.90 | 53.39 ± 10.35 | -8.90 | 50.41 ± 8.17 | 57.54 ± 4.08 |
| DermaMNIST | 62.39 ± 4.48 | 42.08 ± 24.67 | -20.31 | 16.78 ± 0.53 | 27.35 ± 10.04 |


Units are percent, gaps are reproduced minus published, and all reconstructed uncertainty is sample SD over seeds 1, 2, 3 (n=3, denominator n−1). Supplement Tables 7/8 give the published K4 entries; supplement §12 and main §4.1 specify three runs. The paper does **not** specify the SD denominator; identical sample-SD convention cannot be verified without author run values. This is a descriptive comparison, not a significance test and not proof of a software bug.

| Dataset | Seed | Accuracy | Macro-F1 | Balanced Accuracy | Largest prediction share |
|---|---:|---:|---:|---:|---:|
| BTMRI | 1 | 79.91 | 79.55 | 79.50 | 25.80% |
| BTMRI | 2 | 77.69 | 77.37 | 77.29 | 29.30% |
| BTMRI | 3 | 69.60 | 70.33 | 69.38 | 37.22% |
| BUSI | 1 | 58.05 | 56.63 | 62.22 | 38.14% |
| BUSI | 2 | 60.59 | 53.44 | 54.72 | 48.31% |
| BUSI | 3 | 41.53 | 41.15 | 55.69 | 49.58% |
| DermaMNIST | 1 | 65.74 | 17.26 | 20.98 | 91.82% |
| DermaMNIST | 2 | 16.51 | 16.86 | 38.92 | 63.44% |
| DermaMNIST | 3 | 43.99 | 16.21 | 22.15 | 61.15% |


`PER_CLASS_RECALL.csv`, `CONFUSION_MATRICES.csv` and `CLASS_DISTRIBUTION_AUDIT.csv` contain all per-class data. `SEED_TEST_METRICS.csv` records concentration and majority baselines. No TRAIN-derived diagnostic validation score was substituted for TEST.

The root `REPRODUCTION_RESULTS.csv` has only three early BTMRI K1 entries and the corresponding root aggregate marks K4 incomplete. These are stale summaries. Actual K4 `test_predictions.json` and `COMPLETE.json` agree with the later `UNIFIED_RESULTS.csv`. All nine completed checkpoint file SHA256 values verify now; all 11,874 archived prediction records match exact published TEST path/label order.

## Configuration equivalence

| Dataset | Paper Table 5 (λ1=NEM, λ2=Orth, α) | Pinned K4 YAML | Actual K4, all three seeds |
|---|---|---|---|
| BTMRI | (20, 1, 0.30) | (5, 0.25, 0.10) | (5, 0.25, 0.10) |
| BUSI | (10, 0.25, 0.10) | (1, 1, 0.10) | (1, 1, 0.10) |
| DermaMNIST | (20, 20, 0.20) | (1, 5, 0.10) | (1, 5, 0.10) |


Main Eq.14 independently establishes λ1→NEM and λ2→Orth; there is no justified coefficient swap. **Table 5 has no K column.** Independent comparison of all 55 pinned YAML files shows all 11 K16 tuples match it and all 44 K1/2/4/8 tuples differ. This suggests a K16 scope but does not prove it. The table cannot currently be called the exact published K4 configuration. The three identities PAPER-CONFIG, RELEASED-YAML and ACTUAL EXECUTED remain explicitly separate.

Paper and source also differ in NEM KL direction, orthogonality class pairs and SAR scale. YAML substitution alone cannot establish paper fidelity. See `RUNTIME_REPRODUCIBILITY_AUDIT.md` for equations and runtime qualifications. Fusion uses α·text+(1−α)·visual message at source indices 3,7,11. Compared with Table 5, K4 BTMRI changes text retention .30→.10 and Derma .20→.10 at all three stages; this matters to interpretation but has not been shown to cause lower Accuracy. BUSI α agrees.

## Dataset and interpretation

All 10,249 current TRAIN file hashes match historical manifests. Stored TRAIN dimensions are BTMRI 256×256 RGB, Derma 224×224 RGB and variable-size BUSI RGB. Released preprocessing is shared by original and adapted execution: RGB decode, bicubic random resized crop to 224 for training, bicubic short-edge resize plus center crop for evaluation, then the released CLIP normalization. The original pre-archive image resolution is not established merely by these headers.

Derma TEST contains 1341/2005 melanocytic-nevus images (66.88%). Seed 1 predicts that class for 91.82% of images, with 96.27% recall for it but zero recall in three other classes. Seed 2 instead concentrates 63.44% of predictions on melanoma. All three Macro-F1 values are 16.21–17.26%, despite Accuracy 16.51–65.74%. Majority-class Accuracy is a label-distribution baseline, not a new inference result or a model-selection criterion.

| Dataset | Classification | Scope and evidence |
|---|---|---|
| BTMRI | **PIPELINE BLOCKED** for an independent-holdout claim | Inherited split contamination: one training-support file has identical bytes in TEST in each of seeds 1 and 2. The three-seed TEST aggregate is not a clean independent-holdout estimate. Numeric checkpoint observations remain valid; implementation/configuration is released-code only. |
| BUSI | **RELEASED-CODE ONLY** | Ordered split, labels, supports, predictions and checkpoint identities verify; no identified class/path/evaluation error. Published protocol equivalence fails on configuration and objective definitions. |
| DermaMNIST | **RELEASED-CODE ONLY** | Released archive/split and executed mapping verify; original pre-archive resolution and preparation are UNVERIFIED. The inherited 7006 versus 7007 TRAIN count and objective/configuration differences prevent a published-protocol claim. No demonstrated local preprocessing or label error. |


These classifications are scoped deliberately: inherited BTMRI split contamination is a concrete independence defect, not evidence that the local loader introduced it or that it explains the gap. There is no demonstrated BUSI/Derma label inversion, wrong checkpoint or corrupted prediction export. Unknown Derma upstream preparation is uncertainty, not a proved upscaling error.

Previous fusion interventions, SAR scaling, near-collapse, common-gradient dominance and stage-11 response measurements remain observations about the audited released-code checkpoints and their explicitly frozen diagnostic sets. They do not establish a universal limitation of published BiomedCCPL, historical training causality or clinical failure.

## Decision

The six-run Derma support×initialization plan is document-only and **BLOCKED**. Its candidate reference is explicitly the released K4 architecture/loss/YAML with independent RNG streams, not a paper-faithful reproduction. Its scheduler remains 50 epochs, with intentional stop at epoch 12. No Stage-11 Component Sensitivity or Discriminative SAR Phase B was launched.

**One recommended next action:** resolve and freeze one authoritative K4 reference protocol, using author clarification of shot-specific coefficients, executable loss definitions and the Derma image-preparation chain, while recording the inherited split defects. No author contact was sent. Do not choose a reference by historical TEST performance.

Audit scripts and a standalone reconstruction/hash verifier are packaged. Source PDFs and raw images/weights/checkpoints are excluded; original locations, hashes, table/page references and lightweight metadata are indexed.
