# Reproducibility Record

This document records everything needed to locate, read and audit the archived M3, M5, M8 and M9 results. **It does not invite re-execution.** No training, inference or evaluation command was run for this milestone, and none should be run to "check" the archive. The stored predictions are the source of truth.

## 1. Repository and code identity

| Item | Value |
|---|---|
| Repository | `F:\BiomedCCPL`, remote `origin` |
| Milestone branch | `research/ccpl-m3-m9-milestone` |
| Base commit of the branch | `32571760a0ef5edcfad6c935ac1e695b26df3222` ("Merge pull request #4 …") |
| Milestone commits | listed by `git log 32571760..research/ccpl-m3-m9-milestone` |
| Experiment code identity | every experiment's `EXPERIMENT_MANIFEST.json` records `code_sha256` of its source files. The committed files match those hashes (checked by `ARCHIVE_VALIDATION_REPORT.json`) |
| Shared model dependency | `trainers/biomedccpl.py` (working-tree version; SHA-256 equals the value recorded in the M3 manifest), `trainers/prompt_templates.py`, and the repo-local import closure listed in [`results/artifact_manifest.json`](results/artifact_manifest.json) |

**Line endings and hash verification.**
- Files newly added by the milestone are stored with their **exact working-tree bytes** (`core.autocrlf=false` was used for that one `git add`). Their SHA-256 in `results/artifact_manifest.json` and in the experiment manifests therefore verifies on any checkout.
- The three previously tracked files `trainers/biomedccpl.py`, `train.py` and `datasets/biomedical.py` follow the repository's existing convention: LF in git, CRLF in a Windows working tree with `core.autocrlf=true`. Their recorded SHA-256 values are of the CRLF form. They verify on a Windows checkout with `core.autocrlf=true`, or after converting LF to CRLF.

**Model architecture dependency chain.**

```mermaid
flowchart LR
    BC["trainers/biomedccpl.py<br/>CustomCLIP helpers"] --> PE["ccpl_parameter_efficient_v1/pe_model.py<br/>SingleBranchCCPL (M1-M3)"]
    PE --> KG["ccpl_knowledge_guided_v1/kg_model.py<br/>M5"]
    PE --> M8["ccpl_global_anchored_grounding_v1/m8_model.py<br/>GAVGModel (M8)"]
    M8 --> M9["ccpl_class_balanced_learning_v1/m9_train.py<br/>M9 (same model)"]
    EV["ccpl_parameter_efficient_v1/evaluation/code/eval_runs.py<br/>VAL manifest + preprocessing"] --> KG
    EV --> M8
    EV --> M9
```

## 2. Environment

| Item | Value |
|---|---|
| Training/evaluation Python | 3.11.9 (`F:\BiomedCCPL\.venv`) |
| Packages | torch 2.7.1+cu128, torchvision 0.22.1+cu128, open-clip-torch 2.23.0, dassl 0.6.3, timm 0.9.12, transformers 4.35.2, numpy 1.26.4 |
| Backbone | BiomedCLIP ViT-B/16 + PubMedBERT, Hugging Face revision `9f341de24bfb00180f1b847274256e9b65a3a32e`, frozen; fingerprint checked after every run |
| GPU | NVIDIA GeForce RTX 5060 Ti (driver 610.88), fp32, single GPU |
| Milestone analysis | Python 3.9.13 with numpy 2.0.2, matplotlib 3.9.4, openpyxl 3.1.5 (CPU only) |
| Environment freeze (earlier) | [`docs/environment-freeze.txt`](../environment-freeze.txt) (pre-existing, not modified) |

## 3. Data provenance and split policy

| Item | Value |
|---|---|
| Dataset | BTMRI from the BiomedCoOp benchmark package; local source `F:\FewShotMedicalVLM\datasets\biomedcoop_official\BTMRI` (**images not committed**) |
| Original split | `split_BTMRI.json`, SHA-256 `ddb419bb…`; 5,712 records |
| **Known leakage** | Byte-identical images across the original splits: 61 hashes train/val, 77 train/TEST, 32 val/TEST. The integrity gate also found inherited support/TEST byte identity in the original BTMRI seeds ([`SCIENTIFIC_DECISION.md`](../../experiments/biomedccpl_reproduction_integrity_gate_v1/SCIENTIFIC_DECISION.md)) |
| Audited split (used here) | Gate5 Case B exact-hash filtered split [`knowledge/datasets/BTMRI/gate5_v1/SPLIT.json`](../../knowledge/datasets/BTMRI/gate5_v1/SPLIT.json), content SHA-256 `e08dbc2a43d32c0e3760711b8533d9002c61b318c7de09dc1be2f108d2260e78` |
| Policy | Preserve TEST. Remove val records whose hash is in TEST. Remove train-eligible records whose hash is in the original val or TEST. No repartition, no relabelling. Zero cross-partition exact-hash overlap ([`docs/BTMRI_GATE5_DATA_PROVENANCE.md`](../BTMRI_GATE5_DATA_PROVENANCE.md)) |
| Eligible train | 2,685 records (2,628 unique hashes) |
| Development VAL | 1,106 records (264 / 255 / 290 / 297), 1,096 unique hashes; evaluation manifest SHA-256 `f0ebfa81ab182dc619aa280c519a7f988eb72ca06d56047bd72b9d2c07655be6` |
| Patient independence | **Unverified.** No patient, study or acquisition identifiers exist. Exact-hash disjointness is not proof of patient independence |
| TEST | 1,717 records, **locked**. No M1–M9 TEST predictions exist. All results in this milestone are **development-VAL** results, used repeatedly for development decisions; they are not independent test estimates |

### Support manifests (shared by M3, M5, M8 and M9; identical content hashes verified in each experiment)

Sampler `tools/gate5_data.support_rows`: class-wise `random.Random(seed).sample` after lexicographic de-duplication by file hash. Supports are **not nested** across K.

| K | Seed | Manifest | Content SHA-256 (prefix) |
|---:|---:|---|---|
| 1 | 1 | `knowledge/datasets/BTMRI/gate5_v1/supports/K1.seed1.json` | `e4549c48d533fec9…` |
| 1 | 2 | `knowledge/datasets/BTMRI/gate5_multiseed_v1/supports/K1.seed2.json` | `f7626191488af077…` |
| 1 | 3 | `knowledge/datasets/BTMRI/gate5_multiseed_v1/supports/K1.seed3.json` | `1d9a5cf5d5103ff7…` |
| 2 | 1 | `knowledge/datasets/BTMRI/gate5_v1/supports/K2.seed1.json` | `1ca0b3a6967a376c…` |
| 2 | 2 | `knowledge/datasets/BTMRI/gate5_multiseed_v1/supports/K2.seed2.json` | `30e9018a0daa7a21…` |
| 2 | 3 | `knowledge/datasets/BTMRI/gate5_multiseed_v1/supports/K2.seed3.json` | `0996e626cd9f3f66…` |
| 4 | 1 | `knowledge/datasets/BTMRI/gate5_v1/supports/K4.seed1.json` | `788fcd8f68ac88f8…` |
| 4 | 2 | `knowledge/datasets/BTMRI/gate5_multiseed_v1/supports/K4.seed2.json` | `47dd3c0c531237b7…` |
| 4 | 3 | `knowledge/datasets/BTMRI/gate5_multiseed_v1/supports/K4.seed3.json` | `b03c7a4b014749ba…` |
| 8 | 1 | `knowledge/datasets/BTMRI/gate5_v1/supports/K8.seed1.json` | `480ed61bff3ffc2f…` |
| 8 | 2 | `experiments/ccpl_parameter_efficient_v1/supports/K8.seed2.json` | `52188ce2da92555b…` |
| 8 | 3 | `experiments/ccpl_parameter_efficient_v1/supports/K8.seed3.json` | `2d0cae6024d45714…` |
| 16 | 1 | `knowledge/datasets/BTMRI/gate5_v1/supports/K16.seed1.json` | `40f88827b97fe98f…` |
| 16 | 2 | `experiments/ccpl_parameter_efficient_v1/supports/K16.seed2.json` | `b849450ebda1ebf7…` |
| 16 | 3 | `experiments/ccpl_parameter_efficient_v1/supports/K16.seed3.json` | `784904e48ff9ac62…` |

## 4. Initialisation, randomness and augmentation

| Item | Policy |
|---|---|
| Seeding | `set_random_seed(seed)` before model construction and again before training (Gate5 convention) |
| Initial tensors | M1–M3 reproduce and discard M0's non-causal context draw, so the prototype learners receive M0's exact initial tensors. M5, M8 and M9 verified their `initial_adaptable_sha256` equal to M3's sealed records. Per-run hashes are in `results/artifact_manifest.json` → `run_provenance` |
| Bottleneck attention init | `xavier_uniform_` Q/K/V, zero biases; default Linear O with zero bias; one module deep-copied per grounding stage |
| Augmentation | Dassl train transform `random_resized_crop` + `normalize`, 224 px, bicubic, online (no feature cache) |
| Data stream | M3, M5 and M8 Stage 1 have an identical CPU data and augmentation stream (`data_stream_sha256` recorded). M9 Stage 2 uses a private sampler RNG, so its Stage-2 augmentation realisations differ |
| Text-encoder dropout | p = 0.1 active in train mode (stochastic text features during training); eval mode at inference. M8/M9 cache `t_G` in eval mode |
| Evaluation preprocessing | deterministic resize + centre crop 224 + normalize; batch 16; M8/M9 record `image_tensor_sha256` |

## 5. Training budgets actually executed

| Model | Runs | Image presentations | Optimizer updates | Stage-1 reuse | Failed / resumed attempts |
|---|---:|---:|---:|---|---|
| M3 | 15 | 18,600 | 18,600 | n/a | none recorded in the validation report (0 discrepancies) |
| M5 | 15 | 18,600 | 18,600 | n/a | none |
| M8 | 15 | 18,600 kept (18,640 executed) | 18,600 kept | none: M3 resume states deleted; independent two-stage training | **A1:** K8 seed 2 attempt 1 stopped after 40 Stage-1 steps (Windows file lock on `STATUS.json`); retrained from initialisation |
| M9 | 15 | 18,600 | 7,440 (Stage 2: 3,720) | none: M8 resume states deleted | **A1:** K2 seed 2 paused by the operator after the epoch-25 resume state; resumed at epoch 26; < 8 presentations discarded; logs truncated to the restart counters |

Amendments are recorded in each experiment's `EXPERIMENT_MANIFEST.json` → `amendments`.

## 6. Evaluation procedure

- Each final (epoch-50) checkpoint was evaluated exactly **once** on the development VAL manifest. There was no checkpoint selection, calibration or fusion sweep.
- M8 and M9 store Global, VGAP and Combined logits from a single forward pass. M3 and M5 store grounded logits only, so their Global logits are **NA**.
- Metrics are accuracy, macro-F1, balanced accuracy, per-class precision/recall/F1 and the confusion matrix. M8 and M9 also report VAL CE, margins and inter-class SD.

## 7. Checkpoints (excluded from git, hashes recorded)

Checkpoints stay at `experiments/<dir>/checkpoints/BTMRI.K{K}.seed{s}.{M}.final.pt`. For all 60 selected runs (M3, M5, M8, M9), the file SHA-256 was recomputed by reading bytes; no model was loaded. It matches the `checkpoint_sha256` stored in the run record. The values are in `results/artifact_manifest.json` → `run_provenance` and `excluded_files`.

## 8. Available and unavailable artifacts

| Artifact | Status |
|---|---|
| Per-run metrics, per-class metrics, confusion matrices (M3, M5, M8, M9) | committed |
| Paired prediction JSONs with logits (M3, M5, M8, M9; plus M7 K8 seed 2) | committed |
| M3 and M5 Global (ungrounded) logits | **unavailable** (never stored) |
| M8 / M9 training logs per epoch (`TRAINING_BEHAVIOR.csv`), M9 optimisation statistics | committed |
| Per-step JSONL logs (`runs/*/train_metrics.jsonl`, `train_presentations.jsonl`, `train_updates.jsonl`) | excluded (large raw logs; gitignored `runs/`), kept on disk |
| Checkpoints, encoded bank tensors (`*.pt`) | excluded (weights / binary), kept on disk, hashed |
| Upload ZIPs | excluded (duplicate committed files), kept on disk, hashed |
| M0 checkpoints and logs (`outputs/…`) | excluded (gitignored `outputs/`); hashes in `BASELINE_REFERENCE.json` |
| Attention maps, prototype weights, text features at inference | **never stored**; unavailable |
| TEST predictions for M1–M9 | **do not exist** |

## 9. Locating and reading archived results (read-only commands)

```powershell
git switch research/ccpl-m3-m9-milestone
```

```powershell
Get-Content docs\research_milestone_m3_m9\results\accuracy_comparison.csv
```

```powershell
Get-Content experiments\ccpl_global_anchored_grounding_v1\SUMMARY.md
```

```powershell
python -c "import json; d=json.load(open(r'experiments\ccpl_class_balanced_learning_v1\predictions\BTMRI.K16.seed1.M9.json')); print(d['predictions'][0])"
```

To regenerate the milestone tables, figures and workbook from the stored records (CPU only; no model is loaded):

```powershell
python docs\research_milestone_m3_m9\tools\consolidate_results.py
```

```powershell
python docs\research_milestone_m3_m9\tools\build_workbook.py
```

```powershell
python docs\research_milestone_m3_m9\tools\render_tables.py
```

Do **not** run the experiments' `runner.py`, `start_runner.ps1` or `resume_runner.ps1` to verify the archive: they train models.
