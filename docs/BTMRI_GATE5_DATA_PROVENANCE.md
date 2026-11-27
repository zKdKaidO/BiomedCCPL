# Gate 5 BTMRI split provenance and contamination control

The authorized policy selects **Case B: an existing valid local split with identified exact-byte leakage**. It preserves the original JSON and every source image. It does not create a random replacement partition or infer patient groups from filenames.

Source: `F:\FewShotMedicalVLM\datasets\biomedcoop_official\BTMRI\split_BTMRI.json`, SHA-256 `ddb419bb5313c52c8c74d4f6c174789892ec48394edda820dd3a8b996e97d49c`. Gate 5 rehashed all 5,712 records against the Gate 4 inventory, checked existence, class mapping and JPEG structure, and found no changed/missing files or conflicting labels in exact-hash groups. These checks do not medically certify class labels.

The [author's BTMRI loader](https://github.com/HealthX-Lab/BiomedCoOp/blob/main/datasets/btmri.py) reads an existing JSON when available, or constructs an image-level 50/20/30 partition. The current [official Hugging Face BTMRI archive](https://huggingface.co/datasets/TahaKoleilat/BiomedCoOp/blob/main/BTMRI.zip) was inspected by HTTP ranges: 657,036 directory bytes, zero image members retrieved. It contains 5,717 entries (images/directories) and **no split JSON or patient metadata**. Thus the local assignments cannot be independently identified as a published release partition. They are preserved as the existing benchmark-compatible local split. See [release-split-verification.json](btmri_gate5_v1/release-split-verification.json), including the initial failed split-member lookup that established the JSON's absence.

No actual patient, study or acquisition-group identifiers were found locally or in the released archive directory. The local JSON records only relative path, class ID and class name. The existing assignments are recorded at image level; their generation seed and any patient grouping provenance are unavailable. Trustworthy patient grouping cannot be recovered without additional metadata. **Exact-hash disjointness is not proof of patient independence.**

## Original overlaps and deterministic exclusions

| Pair | Distinct shared file hashes | First-side records | Second-side records |
|---|---:|---:|---:|
| Original train / val | 61 | 83 | 63 |
| Original train / TEST | 77 | 106 | 93 |
| Original val / TEST | 32 | 35 | 41 |

These pairwise counts are not additive because some groups span all three splits. No normalized path overlaps were found; identical byte content occurs under different paths.

The [derived split](../knowledge/datasets/BTMRI/gate5_v1/SPLIT.json) applies the researcher's exact rules:

1. Preserve all original TEST assignments and keep TEST model access locked.
2. Remove validation records whose hashes occur in original TEST.
3. Remove train eligibility records whose hashes occur in **original validation or original TEST**, including validation records removed by step 2.
4. Retain every remaining validation record in its original order. Record every original assignment and every exclusion reason.

No class relabeling, file copying/moving, pixel modification, score-based exclusion or random repartition occurred. The resulting split has **zero cross-partition exact-hash overlap**. It is the complete leakage-filtered held-out validation set, **not the unmodified official validation benchmark**.

| Class | Original train | Eligible train | Original val | Filtered full val | Locked TEST |
|---|---:|---:|---:|---:|---:|
| 0 glioma tumor | 660 | 660 | 264 | 264 | 397 |
| 1 meningioma tumor | 669 | 619 | 267 | 255 | 403 |
| 2 pituitary tumor | 728 | 719 | 291 | 290 | 438 |
| 3 normal brain | 797 | 687 | 319 | 297 | 479 |
| **Total** | **2854** | **2685** | **1141** | **1106** | **1717** |

Removed: **169 train eligibility records** and **35 validation records**. The 2,685 eligible training records contain 2,628 unique hashes: `[659,605,717,647]` by class, well above K=16. The 1,106 retained validation records contain **1,096 unique hashes**. Primary metrics use every retained record; a no-retraining sensitivity view uses the lexicographically first validation path per exact hash.

Derived split content SHA-256: `e08dbc2a43d32c0e3760711b8533d9002c61b318c7de09dc1be2f108d2260e78`. The JSON preserves all 5,712 original audit records, retained partitions, exact excluded records/reasons, grouping basis and unknown-patient limitations. [preflight-data-results.json](btmri_gate5_v1/preflight-data-results.json) records the checks and counts.

## Supports and reproducibility

The six [support manifests](../knowledge/datasets/BTMRI/gate5_v1/supports) record ordered paths, hashes and class labels. For each eligible class/hash, choose its lexicographically first path; apply class-wise `random.sample` with private seed 1, matching the benchmark sampling convention after the explicitly required eligibility/deduplication step. Each K has exactly K supports/class, with distinct hashes and no hash in original val/TEST. All three methods reuse the same ordered support manifest. Patient uniqueness is not asserted.

Support sets are **not nested across K**: the original class-wise K-specific sampling behavior was preserved rather than forcing a new nested sampling algorithm. All five adjacent-K subset checks are false and recorded in [experiment-plan.json](btmri_gate5_v1/experiment-plan.json). Supports were fixed before any validation prediction.

The [v3 researcher authorization](../knowledge/local/v1/research_approvals/v3/EXPERIMENT_AUTHORIZATION.json) separately binds the 18-job plan, split, unchanged research caches and source hashes. Historical v1/v2 scope flags are unchanged. K=12 is explicitly labelled `K12_DERIVED_FROM_K16`; its [overlay](../configs/experiments/btmri_gate5_v1/K12_DERIVED_FROM_K16.yaml) changes only the shot count. Every job's resolved configuration and hash are preserved under [configs](btmri_gate5_v1/configs).

Seed-1 support uncertainty, unknown patients and nonidentical near duplicates remain limitations. TEST was used only for allowed metadata/hash integrity filtering; no TEST model predictions, logits, metrics or outcome-based decisions are permitted.
