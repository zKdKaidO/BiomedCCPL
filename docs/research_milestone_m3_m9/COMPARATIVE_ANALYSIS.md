# Comparative Analysis: M3, M5, M8, M9

All comparisons use the 15 matched runs per model: the same BTMRI split, supports, seeds, initial tensors and development-VAL set (1,106 images). Every table is generated from stored records by [`tools/consolidate_results.py`](tools/consolidate_results.py) and [`tools/render_tables.py`](tools/render_tables.py).
- Means are over the 15 runs.
- "Avg per-K SD" is the mean, over the 5 K values, of the sample SD across the 3 seeds.
- Differences are in percentage points (pp).
- **No TEST data are involved.**

## 1. Verification of the reference values

The milestone brief supplied expected values. Each was recomputed from the stored `ALL_RUN_METRICS.csv` of the corresponding experiment and compared at two decimals:

<!-- BEGIN:REF -->
| Model | K1 | K2 | K4 | K8 | K16 | Mean | Avg seed SD | All match? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| M3 | 62.33 (ref 62.33) | 68.90 (ref 68.90) | 67.66 (ref 67.66) | 78.63 (ref 78.63) | 84.30 (ref 84.30) | 72.36 (ref 72.36) | 3.61 (ref 3.61) | yes |
| M5 | 62.90 (ref 62.90) | 68.23 (ref 68.23) | 66.52 (ref 66.52) | 79.51 (ref 79.51) | 83.21 (ref 83.21) | 72.07 (ref 72.07) | 4.20 (ref 4.20) | yes |
| M8 | 61.97 (ref 61.97) | 66.27 (ref 66.27) | 69.86 (ref 69.86) | 77.40 (ref 77.40) | 82.07 (ref 82.07) | 71.51 (ref 71.51) | 3.03 (ref 3.03) | yes |
| M9 | 62.21 (ref 62.21) | 67.30 (ref 67.30) | 72.42 (ref 72.42) | 76.58 (ref 76.58) | 79.63 (ref 79.63) | 71.63 (ref 71.63) | 5.27 (ref 5.27) | yes |
<!-- END:REF -->

**Discrepancies: none.** All 28 reference values match the stored records.

## 2. Architecture and training comparison

| | M3 | M5 | M8 | M9 |
|---|---|---|---|---|
| Backbone | frozen BiomedCLIP | same | same | same |
| Trainable parameters | 1,788,288 | 1,788,288 | 1,788,288 | 1,788,288 |
| Stage 1 objective (epochs 1–10) | CE(s_G) + SAR | CE + SAR + 1.0·SCCM + 0.5·KDSP | CE(s_G) + SAR | CE(s_G) + SAR |
| Stage 2 objective (epochs 11–50) | CE(s_V) + SAR | CE(s_V) + SAR | CE(0.5 s_G + 0.5 s_V) + SAR | same as M8, averaged over balanced groups of 4 |
| Medical knowledge | none | Stage 1 only (24 descriptions) | none | none |
| Inference logits | grounded s_V | grounded s_V | fused s_F (Global, VGAP, Combined stored) | fused s_F (all three stored) |
| Stage-2 updates / presentations (15 runs) | 14,880 / 14,880 | 14,880 / 14,880 | 14,880 / 14,880 | **3,720** / 14,880 |
| Total updates / presentations | 18,600 / 18,600 | 18,600 / 18,600 | 18,600 / 18,600 (18,640 executed) | 7,440 / 18,600 |
| Global logits stored | **no (NA)** | **no (NA)** | yes | yes (bit-identical to M8) |

## 3. Accuracy, Macro-F1 and Balanced Accuracy (mean ± sample SD per K)

### Accuracy (%)

<!-- BEGIN:CMP_ACC -->
| Model | K=1 | K=2 | K=4 | K=8 | K=16 | Mean (15 runs) | Avg per-K SD | Worst run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3 | 62.33 ± 4.16 | 68.90 ± 7.84 | 67.66 ± 2.45 | 78.63 ± 1.97 | 84.30 ± 1.62 | **72.36** | 3.61 | 57.87 |
| M5 | 62.90 ± 8.14 | 68.23 ± 4.20 | 66.52 ± 3.72 | 79.51 ± 1.77 | 83.21 ± 3.16 | **72.07** | 4.20 | 54.61 |
| M8 | 61.97 ± 1.74 | 66.27 ± 7.51 | 69.86 ± 2.30 | 77.40 ± 0.89 | 82.07 ± 2.72 | **71.51** | 3.03 | 60.22 |
| M9 | 62.21 ± 2.56 | 67.30 ± 6.95 | 72.42 ± 7.15 | 76.58 ± 4.40 | 79.63 ± 5.27 | **71.63** | 5.27 | 60.22 |
<!-- END:CMP_ACC -->

![Accuracy versus K](figures/accuracy_vs_k.png)

![Accuracy with sample-SD error bars](figures/accuracy_sd_errorbars.png)

### Macro-F1 (%)

<!-- BEGIN:CMP_F1 -->
| Model | K=1 | K=2 | K=4 | K=8 | K=16 | Mean (15 runs) | Avg per-K SD | Worst run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3 | 60.51 ± 3.49 | 68.08 ± 8.46 | 67.09 ± 1.18 | 78.03 ± 2.43 | 84.04 ± 1.65 | **71.55** | 3.44 | 58.34 |
| M5 | 57.39 ± 8.57 | 65.66 ± 5.33 | 63.81 ± 1.44 | 78.24 ± 2.42 | 82.88 ± 3.08 | **69.60** | 4.17 | 49.04 |
| M8 | 59.87 ± 4.07 | 63.80 ± 8.62 | 66.45 ± 3.85 | 75.84 ± 1.72 | 81.89 ± 2.78 | **69.57** | 4.21 | 55.42 |
| M9 | 59.72 ± 3.77 | 64.15 ± 8.77 | 69.92 ± 9.03 | 75.46 ± 5.18 | 79.07 ± 5.18 | **69.66** | 6.39 | 57.17 |
<!-- END:CMP_F1 -->

![Macro-F1 versus K](figures/macro_f1_vs_k.png)

### Balanced accuracy (%)

<!-- BEGIN:CMP_BA -->
| Model | K=1 | K=2 | K=4 | K=8 | K=16 | Mean (15 runs) | Avg per-K SD | Worst run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3 | 61.53 ± 4.01 | 68.13 ± 8.03 | 67.15 ± 2.31 | 78.01 ± 2.19 | 83.95 ± 1.70 | **71.76** | 3.65 | 57.32 |
| M5 | 61.97 ± 7.64 | 67.18 ± 4.25 | 65.42 ± 3.29 | 78.68 ± 1.95 | 82.79 ± 3.20 | **71.21** | 4.07 | 54.03 |
| M8 | 60.93 ± 1.75 | 65.23 ± 7.70 | 68.63 ± 2.42 | 76.53 ± 1.28 | 81.80 ± 2.83 | **70.63** | 3.20 | 59.18 |
| M9 | 61.06 ± 2.68 | 66.05 ± 7.22 | 71.27 ± 7.52 | 75.70 ± 4.88 | 79.22 ± 4.98 | **70.66** | 5.46 | 58.93 |
<!-- END:CMP_BA -->

Per-seed values for every model are in [`results/accuracy_comparison.csv`](results/accuracy_comparison.csv), [`macro_f1_comparison.csv`](results/macro_f1_comparison.csv) and [`balanced_accuracy_comparison.csv`](results/balanced_accuracy_comparison.csv). They are also in each model report.

## 4. Matched-run differences

Each difference is computed per (K, seed): first model minus second. A win means a strictly positive difference. Per-pair values are in [`results/matched_run_comparison.csv`](results/matched_run_comparison.csv).

<!-- BEGIN:MATCHED -->
| Contrast | Metric | n | Mean Δ (pp) | Median Δ | Win / tie / loss | ΔK1 | ΔK2 | ΔK4 | ΔK8 | ΔK16 |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| M5-M3 | accuracy | 15 | -0.29 | 0.27 | 8/0/7 | 0.57 | -0.66 | -1.15 | 0.87 | -1.08 |
| M5-M3 | macro_f1 | 15 | -1.95 | -1.11 | 6/0/9 | -3.12 | -2.42 | -3.28 | 0.21 | -1.16 |
| M5-M3 | balanced_accuracy | 15 | -0.55 | -0.41 | 7/0/8 | 0.44 | -0.96 | -1.73 | 0.67 | -1.17 |
| M8-M3 | accuracy | 15 | -0.85 | -1.90 | 4/0/11 | -0.36 | -2.62 | 2.20 | -1.24 | -2.23 |
| M8-M3 | macro_f1 | 15 | -1.98 | -2.07 | 2/0/13 | -0.64 | -4.28 | -0.64 | -2.18 | -2.15 |
| M8-M3 | balanced_accuracy | 15 | -1.13 | -2.07 | 4/0/11 | -0.60 | -2.90 | 1.49 | -1.48 | -2.15 |
| M9-M3 | accuracy | 15 | -0.73 | -1.72 | 5/0/10 | -0.12 | -1.60 | 4.76 | -2.05 | -4.67 |
| M9-M3 | macro_f1 | 15 | -1.89 | -2.36 | 4/0/11 | -0.79 | -3.94 | 2.83 | -2.57 | -4.96 |
| M9-M3 | balanced_accuracy | 15 | -1.09 | -1.91 | 5/0/10 | -0.47 | -2.08 | 4.13 | -2.31 | -4.73 |
| M8-M5 | accuracy | 15 | -0.56 | -0.18 | 7/0/8 | -0.93 | -1.96 | 3.35 | -2.11 | -1.15 |
| M8-M5 | macro_f1 | 15 | -0.03 | -0.49 | 7/0/8 | 2.48 | -1.86 | 2.64 | -2.39 | -0.99 |
| M8-M5 | balanced_accuracy | 15 | -0.58 | -0.12 | 7/0/8 | -1.04 | -1.95 | 3.21 | -2.15 | -0.98 |
| M9-M5 | accuracy | 15 | -0.45 | -1.54 | 6/0/9 | -0.69 | -0.93 | 5.91 | -2.92 | -3.59 |
| M9-M5 | macro_f1 | 15 | 0.07 | -1.73 | 6/0/9 | 2.33 | -1.52 | 6.11 | -2.78 | -3.81 |
| M9-M5 | balanced_accuracy | 15 | -0.55 | -1.77 | 6/0/9 | -0.91 | -1.12 | 5.85 | -2.98 | -3.57 |
| M9-M8 | accuracy | 15 | 0.12 | 0.63 | 9/0/6 | 0.24 | 1.02 | 2.56 | -0.81 | -2.44 |
| M9-M8 | macro_f1 | 15 | 0.09 | 0.45 | 9/0/6 | -0.15 | 0.34 | 3.47 | -0.39 | -2.81 |
| M9-M8 | balanced_accuracy | 15 | 0.04 | 0.49 | 9/0/6 | 0.13 | 0.82 | 2.64 | -0.83 | -2.59 |
<!-- END:MATCHED -->

Reading the table:
- **No model beats M3 on average** on any metric. The best is M5 at −0.29 pp accuracy (8 wins / 7 losses), but −1.95 pp Macro-F1.
- **M8 − M3** is negative at 4 of 5 K. It is positive only at K4 (+2.20 pp), where M3 has its non-monotone dip.
- **M9 − M8** is close to zero on average (+0.12 pp, 9/6). It is positive at low K (up to +2.56 at K4) and negative at high K (−2.44 at K16).
- The SD of matched differences is 3.0–6.7 pp. With n = 15 dependent pairs, a single seed, the shared VAL images across K and repeated use of VAL, none of these mean differences should be read as a reliable ranking.

## 5. Stability, worst seed and monotonicity

<!-- BEGIN:STAB_FOUR -->
| Model | Runs | Mean Acc | Mean Macro-F1 | Mean Bal. Acc | Avg per-K SD (Acc) | Worst run (Acc) | ΔK1→2 | ΔK2→4 | ΔK4→8 | ΔK8→16 | Monotone |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| M3 | 15 | 72.36 | 71.55 | 71.76 | 3.61 | BTMRI.K1.seed3.M3 (57.87) | 6.57 | -1.24 | 10.97 | 5.67 | False |
| M5 | 15 | 72.07 | 69.60 | 71.21 | 4.20 | BTMRI.K1.seed2.M5 (54.61) | 5.33 | -1.72 | 12.99 | 3.71 | False |
| M8 | 15 | 71.51 | 69.57 | 70.63 | 3.03 | BTMRI.K2.seed3.M8 (60.22) | 4.31 | 3.59 | 7.53 | 4.67 | True |
| M9 | 15 | 71.63 | 69.66 | 70.66 | 5.27 | BTMRI.K1.seed3.M9 (60.22) | 5.09 | 5.12 | 4.16 | 3.04 | True |
<!-- END:STAB_FOUR -->

![Per-K seed SD](figures/per_k_seed_sd.png)

**Accuracy–stability trade-off.**
- M3 has the best mean (72.36) with moderate SD (3.61), but the worst run of the four (57.87) and a non-monotone K2 → K4.
- M8 gives up 0.85 pp of mean for the lowest SD (3.03), the best worst run (60.22, tied with M9) and monotone behaviour.
- M5 buys a similar mean to M3 with higher SD and the lowest worst run (54.61).
- M9 matches M8's mean with the highest SD (5.27).

The full table for all ten variants is in [`results/stability_comparison.csv`](results/stability_comparison.csv) and [RESEARCH_HISTORY.md](RESEARCH_HISTORY.md).

## 6. Per-class recall (%, mean of 3 seeds, primary classifier)

<!-- BEGIN:PCR_ALL -->
| K | Class | M3 | M5 | M8 | M9 |
|---|---|---:|---:|---:|---:|
| 1 | glioma | 79.92 | 57.95 | 74.49 | 74.12 |
| 1 | meningioma | 25.23 | 40.78 | 22.35 | 19.48 |
| 1 | pituitary | 66.67 | 61.38 | 64.94 | 68.62 |
| 1 | normal | 74.30 | 87.77 | 81.93 | 82.04 |
| 2 | glioma | 55.30 | 51.52 | 40.15 | 39.27 |
| 2 | meningioma | 57.12 | 49.67 | 54.77 | 50.98 |
| 2 | pituitary | 74.25 | 79.08 | 81.38 | 85.86 |
| 2 | normal | 85.86 | 88.44 | 84.62 | 88.10 |
| 4 | glioma | 73.11 | 80.56 | 80.18 | 73.48 |
| 4 | meningioma | 50.59 | 24.58 | 24.97 | 37.39 |
| 4 | pituitary | 57.24 | 66.32 | 82.18 | 82.76 |
| 4 | normal | 87.65 | 90.24 | 87.21 | 91.47 |
| 8 | glioma | 80.68 | 79.42 | 77.53 | 72.85 |
| 8 | meningioma | 58.69 | 54.64 | 50.85 | 52.94 |
| 8 | pituitary | 83.68 | 88.97 | 89.08 | 86.55 |
| 8 | normal | 89.00 | 91.69 | 88.66 | 90.46 |
| 16 | glioma | 79.04 | 79.55 | 79.92 | 84.72 |
| 16 | meningioma | 78.30 | 73.73 | 76.73 | 64.44 |
| 16 | pituitary | 86.44 | 85.06 | 79.54 | 77.47 |
| 16 | normal | 92.03 | 92.82 | 91.02 | 90.24 |
<!-- END:PCR_ALL -->

![Per-class recall](figures/per_class_recall.png)

Observations:
- **Meningioma** is the hardest class for every model at K1 (19.5–40.8 %) and for M5 and M8 at K4 (about 25 %).
- **Pituitary** is weakest for M3 at K4 (57.2 %), where M8 and M9 reach about 82–83 %. This is the main source of M8's and M9's K4 advantage.
- At **K16**, M3 has the most balanced profile (78–92 %). M9 has the least balanced: meningioma 64.4 %, pituitary 77.5 %.

## 7. Global versus VGAP versus Combined (M8 and M9)

<!-- BEGIN:GL -->
| Model | K | Global | VGAP | Combined (primary) |
|---|---:|---:|---:|---:|
| M8 | 1 | 60.34 ± 2.92 | 62.06 ± 3.58 | 61.97 ± 1.74 |
| M8 | 2 | 67.15 ± 5.99 | 57.63 ± 11.63 | 66.27 ± 7.51 |
| M8 | 4 | 69.41 ± 3.98 | 54.61 ± 5.48 | 69.86 ± 2.30 |
| M8 | 8 | 73.51 ± 3.13 | 74.02 ± 1.91 | 77.40 ± 0.89 |
| M8 | 16 | 72.75 ± 6.25 | 78.06 ± 1.27 | 82.07 ± 2.72 |
| M8 | all | 68.63 | 65.28 | 71.51 |
| M9 | 1 | 60.34 ± 2.92 | 61.75 ± 4.39 | 62.21 ± 2.56 |
| M9 | 2 | 67.15 ± 5.99 | 58.98 ± 14.25 | 67.30 ± 6.95 |
| M9 | 4 | 69.41 ± 3.98 | 65.13 ± 4.43 | 72.42 ± 7.15 |
| M9 | 8 | 73.51 ± 3.13 | 73.42 ± 4.19 | 76.58 ± 4.40 |
| M9 | 16 | 72.75 ± 6.25 | 71.94 ± 9.57 | 79.63 ± 5.27 |
| M9 | all | 68.63 | 66.24 | 71.63 |
<!-- END:GL -->

![Global, VGAP and Combined accuracy](figures/global_vgap_combined.png)

**Exact identity of the Global path.** The Global logits of M8 and M9 were compared from the stored prediction JSONs:
- the image order, by each image's `file_sha256`;
- the evaluation image tensor hash;
- **exact equality** (Python `==`) of every stored float in `global_logits`.

All 15 (K, seed) pairs are bit-identical, and the maximum absolute difference is 0.0 ([`results/m8_m9_global_logit_identity.csv`](results/m8_m9_global_logit_identity.csv)). Every M8/M9 difference therefore lies in VGAP and Combined.

**M3 and M5 Global logits are unavailable.** Their evaluations stored only grounded logits, so no Global/VGAP decomposition can be made for them. Generating one would require new inference, which is outside this milestone.

## 8. Complementarity: preservation, repair and net gain (M8, M9)

<!-- BEGIN:COMP -->
| Model | K | G✓V✓ | G✓V✗ | G✗V✓ | G✗V✗ | G✓F✓ | G✓F✗ | G✗F✓ | G✗F✗ | G✗V✗F✓ | R_keep pooled | R_keep mean-of-runs | R_repair pooled | R_repair mean-of-runs | Net gain G (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M8 | 1 | 548.7 | 118.7 | 137.7 | 301.0 | 643.0 | 24.3 | 42.3 | 396.3 | 2.7 | 0.964 | 0.963 | 0.097 | 0.093 | 1.63 |
| M8 | 2 | 499.0 | 243.7 | 138.3 | 225.0 | 658.3 | 84.3 | 74.7 | 288.7 | 9.0 | 0.886 | 0.884 | 0.205 | 0.206 | -0.87 |
| M8 | 4 | 479.0 | 288.7 | 125.0 | 213.3 | 692.3 | 75.3 | 80.3 | 258.0 | 3.7 | 0.902 | 0.902 | 0.237 | 0.235 | 0.45 |
| M8 | 8 | 677.3 | 135.7 | 141.3 | 151.7 | 754.0 | 59.0 | 102.0 | 191.0 | 1.7 | 0.927 | 0.927 | 0.348 | 0.344 | 3.89 |
| M8 | 16 | 689.0 | 115.7 | 174.3 | 127.0 | 743.7 | 61.0 | 164.0 | 137.3 | 3.7 | 0.924 | 0.923 | 0.544 | 0.533 | 9.31 |
| M8 | all | 578.6 | 180.5 | 143.3 | 203.6 | 698.3 | 60.8 | 92.7 | 254.3 | 4.1 | 0.920 | 0.920 | 0.267 | 0.282 | 2.88 |
| M9 | 1 | 561.3 | 106.0 | 121.7 | 317.0 | 655.3 | 12.0 | 32.7 | 406.0 | 4.0 | 0.982 | 0.982 | 0.074 | 0.074 | 1.87 |
| M9 | 2 | 549.7 | 193.0 | 102.7 | 260.7 | 701.3 | 41.3 | 43.0 | 320.3 | 5.3 | 0.944 | 0.944 | 0.118 | 0.123 | 0.15 |
| M9 | 4 | 564.0 | 203.7 | 156.3 | 182.0 | 730.7 | 37.0 | 70.3 | 268.0 | 6.0 | 0.952 | 0.951 | 0.208 | 0.216 | 3.01 |
| M9 | 8 | 689.3 | 123.7 | 122.7 | 170.3 | 777.3 | 35.7 | 69.7 | 223.3 | 1.3 | 0.956 | 0.956 | 0.238 | 0.240 | 3.07 |
| M9 | 16 | 621.7 | 183.0 | 174.0 | 127.3 | 728.7 | 76.0 | 152.0 | 149.3 | 3.7 | 0.906 | 0.906 | 0.504 | 0.486 | 6.87 |
| M9 | all | 597.2 | 161.9 | 135.5 | 211.5 | 718.7 | 40.4 | 73.5 | 273.4 | 4.1 | 0.947 | 0.948 | 0.212 | 0.228 | 3.00 |
<!-- END:COMP -->

![Preservation and repair](figures/preservation_repair.png)

**Pooled versus mean-of-runs rates.**
- *Pooled:* `R_keep = Σ_runs #(G✓∧F✓) / Σ_runs #G✓`. This weights runs by their number of correct Global images.
- *Mean-of-runs:* the arithmetic mean of the 3 or 15 per-run ratios.
- The two differ when runs differ in Global accuracy. Over all 15 runs, M8's R_repair is 0.267 pooled and 0.282 as a mean of runs. M9's is 0.212 pooled and 0.228 as a mean of runs.

Both forms are in [`results/complementarity_comparison.csv`](results/complementarity_comparison.csv).

**Interpretation.**
- M9 preserves more correct Global decisions: R_keep 0.947 against 0.920.
- It repairs fewer Global errors: R_repair 0.212 against 0.267.
- The net gains are nearly equal: +3.00 against +2.88 pp.
- Optimisation changed *which* images the fused classifier changes, not how much it improves on Global overall.

## 9. Logit margins and inter-class spread

<!-- BEGIN:MARGINS_ALL -->
| Model | K | Global median margin | Grounded / VGAP median margin | Combined median margin | Global inter-class SD | Grounded / VGAP inter-class SD | Combined inter-class SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| M3 | 1 | NA | 0.64 | — | NA | 1.44 | — |
| M3 | 2 | NA | 1.34 | — | NA | 2.27 | — |
| M3 | 4 | NA | 1.36 | — | NA | 3.15 | — |
| M3 | 8 | NA | 2.59 | — | NA | 2.86 | — |
| M3 | 16 | NA | 2.24 | — | NA | 2.89 | — |
| M5 | 1 | NA | 0.65 | — | NA | 0.72 | — |
| M5 | 2 | NA | 2.47 | — | NA | 3.05 | — |
| M5 | 4 | NA | 1.20 | — | NA | 2.04 | — |
| M5 | 8 | NA | 2.39 | — | NA | 2.97 | — |
| M5 | 16 | NA | 2.64 | — | NA | 3.29 | — |
| M8 | 1 | 1.46 | 0.47 | 0.96 | 3.13 | 0.82 | 1.95 |
| M8 | 2 | 1.56 | 1.10 | 1.11 | 2.61 | 1.88 | 2.15 |
| M8 | 4 | 1.67 | 0.92 | 1.51 | 2.95 | 1.57 | 2.06 |
| M8 | 8 | 1.65 | 2.11 | 2.12 | 2.81 | 2.67 | 2.62 |
| M8 | 16 | 1.17 | 3.58 | 2.55 | 2.26 | 4.83 | 3.42 |
| M9 | 1 | 1.46 | 0.34 | 0.89 | 3.13 | 0.64 | 1.87 |
| M9 | 2 | 1.56 | 0.64 | 1.01 | 2.61 | 1.20 | 1.83 |
| M9 | 4 | 1.67 | 0.57 | 1.21 | 2.95 | 0.67 | 1.73 |
| M9 | 8 | 1.65 | 1.30 | 1.42 | 2.81 | 1.60 | 2.12 |
| M9 | 16 | 1.17 | 2.01 | 1.73 | 2.26 | 3.15 | 2.58 |
<!-- END:MARGINS_ALL -->

- M3 and M5 have one stored logit set, the grounded one. Their Global and Combined columns are NA or —.
- M5's K1 mean is pulled down by two severely compressed runs: median margin 0.04 and 0.08.
- M9's VGAP is more compressed than M8's at every K.

## 10. Parameter efficiency and runtime

<!-- BEGIN:PARAMS -->
| Model | Runs | Trainable parameters | Image presentations | Optimizer updates | Training (min) | Evaluation (s) | Peak train GPU (MiB) | Role |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| M0 | 11 | 14,782,464 | 9000 | 9000 | 24.89 | 749.1 | 2384.0 | history only |
| M1 | 15 | 7,692,288 | 18600 | 18600 | 29.11 | 958.5 | 1614.7 | history only |
| M2 | 15 | 1,788,288 | 18600 | 18600 | 28.44 | 959.1 | 1549.2 | history only |
| M3 | 15 | 1,788,288 | 18600 | 18600 | 25.63 | 950.0 | 1521.7 | selected |
| M4 | 15 | 1,788,288 | 18600 | 18600 | 26.53 | 952.5 | 1521.7 | history only |
| M5 | 15 | 1,788,288 | 18600 | 18600 | 26.72 | 936.8 | 1521.8 | selected |
| M6 | 15 | 1,788,288 | 18600 | 18600 | 24.85 | 955.7 | 1521.8 | history only |
| M7 | 15 | 1,788,288 | 18600 | 18600 | 30.62 | 945.4 | 2894.2 | history only |
| M8 | 15 | 1,788,288 | 18600 | 18600 | 25.71 | 998.9 | 1521.7 | selected |
| M9 | 15 | 1,788,288 | 18600 | 7440 | 29.65 | 948.0 | 1521.7 | selected |
<!-- END:PARAMS -->

![Trainable parameters](figures/trainable_parameters.png)

Notes:
- **M0:** only 11 runs exist, and its runtime covers those 11 runs only.
- **M8:** 18,640 steps were executed, including 40 discarded steps (amendment A1).
- **M9:** the training time excludes the roughly 57 s pre-pause segment of K2 seed 2. Its training time was also measured partly on a shared GPU, so wall-clock times are only indicative.
- **All runs** used an NVIDIA GeForce RTX 5060 Ti.

## 11. Summary

| Question | Answer from stored evidence |
|---|---|
| Highest mean accuracy | M3 (72.36) |
| Most stable | M8 (avg SD 3.03; best worst run 60.22, tied with M9; monotone) |
| Does knowledge (M5) beat M3? | No reliable difference (−0.29 pp, 8/7; Macro-F1 −1.95 pp) |
| Does Global anchoring (M8) beat M3? | Not in mean (−0.85 pp, 4/11); yes in stability |
| Does class-balanced accumulation (M9) improve M8? | Not in mean (+0.12 pp, 9/6); worse stability and K16 |
| Are Global paths reproducible across experiments? | Yes. M8 and M9 Global logits are bit-identical in 15/15 runs |
