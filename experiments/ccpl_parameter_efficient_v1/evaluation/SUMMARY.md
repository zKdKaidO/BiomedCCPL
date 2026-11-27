# Summary: Parameter-Efficient BiomedCCPL Pilot (BTMRI, Gate5 clean validation)

**Scope:** BTMRI; K = 1, 2, 4, 8, 16; seeds 1–3; variants M1, M2 and M3.
- 45 runs were validated and 45 final checkpoints evaluated.
- New training runs: 0. TEST evaluation runs: 0.

**Validation:** All 45 runs pass; there are 0 discrepancies (`VALIDATION_REPORT.json`). That covers:
- step budgets (200·K);
- checkpoints and parameter counts;
- the frozen backbone and the supports;
- identical data streams;
- the M3 stage checks: 20% Stage 1, context frozen in Stage 2, no LR restart.

**M0 baseline:** 11 matched conditions.
- 8 are re-evaluated parity checks: K1 seeds 1–3, K2 seeds 1–3, K4 seeds 1–2. All have 0 prediction mismatches against the stored predictions.
- 3 are reused provenance-verified historical predictions: K4 seed3, K8 seed1, K16 seed1.
- K8 and K16 for seeds 2 and 3 have no matched M0 and are NA.

## Accuracy (%), mean ± SD [seeds]

| Variant | K1 | K2 | K4 | K8 | K16 | Mean | Mean (11 matched) | Params |
|---|---|---|---|---|---|---:|---:|---:|
| M0 | 62.66 ± 1.01 [3] | 70.71 ± 5.00 [3] | 68.75 ± 1.22 [3] | 77.58 [1] | 79.57 [1] | 71.85* | 69.41 | 14.78M |
| M1 | 58.47 ± 3.39 | 66.24 ± 6.29 | 53.13 ± 21.12 | 72.57 ± 1.85 | 79.93 ± 2.35 | 66.07 | 61.93 | 7.69M |
| M2 | 61.09 ± 5.50 | 65.55 ± 6.21 | 62.12 ± 8.93 | 78.84 ± 2.58 | 76.97 ± 10.27 | 68.92 | 66.15 | 1.79M |
| M3 | 62.33 ± 4.16 | 68.90 ± 7.84 | 67.66 ± 2.45 | 78.63 ± 1.97 | 84.30 ± 1.62 | 72.36 | 68.96 | 1.79M |

\*M0's mean mixes 3-seed values (K1, K2, K4) with 1-seed values (K8, K16).

## Paired accuracy differences (pp)

| Contrast | n | Mean | Median | W/T/L | ΔMacro-F1 | ΔBal. acc |
|---|---:|---:|---:|---|---:|---:|
| A. M1 − M0 | 11 | −7.47 | −3.53 | 1/0/10 | −7.97 | −7.02 |
| B. M2 − M1 | 15 | +2.85 | +2.62 | 10/0/5 | +3.44 | +2.56 |
| C. M3 − M2 | 15 | +3.45 | +1.63 | 11/1/3 | +4.30 | +3.56 |
| D. M2 − M0 | 11 | −3.25 | −2.35 | 4/0/7 | −2.22 | −3.13 |
| E. M3 − M0 | 11 | −0.44 | +0.18 | 6/0/5 | +0.95 | −0.27 |

## Key findings

- **Removing the non-causal branch (M1) hurts.** NOT_SUPPORTED_IN_TESTED_CONFIGURATION.
- **The 768→128 bottleneck (M2) preserves M1's accuracy with 4.3× fewer parameters.** PARTIALLY_SUPPORTED. Whether M2 actually outperforms M1 is INCONCLUSIVE.
- **Two-stage training (M3) improves on joint training (M2).** SUPPORTED on BTMRI: +3.45 pp, 11 wins / 3 losses, and no collapsed seeds.
- **M3 reaches parity with matched M0 but does not outperform it.** −0.44 pp, 6 wins / 5 losses, using 12.1% of the trainable parameters.
  - M3 is ahead at K8 and K16, but there is only one matched seed at each.
  - It is behind at K2 and K4.
  - The class trade-off: pituitary recall is −7.0 pp and glioma recall +7.2 pp compared with M0.
- **Two runs collapsed to near-chance training:** M1 K4 seed2 (28.75%) and M2 K16 seed2 (65.55%). Neither was excluded.
- **Best candidate for further datasets: M3.** The decision is yours; nothing was launched.

Details: `FINAL_EVALUATION_REPORT.md`. Workbook: `CCPL_PARAMETER_EFFICIENT_RESULTS.xlsx`.
