# Repository Audit (before archiving)

Recorded on 2026-11-27, before any milestone change.

| Item | State |
|---|---|
| Original branch | `codex/cep-ccpl-v1` |
| Original HEAD | `32571760a0ef5edcfad6c935ac1e695b26df3222` (identical to `origin/main`) |
| Remotes | `origin` = `https://github.com/zKdKaidO/BiomedCCPL.git` (fetch/push); `upstream` = `https://github.com/burgers0708/BiomedCCPL.git` (fetch/push) |
| Upstream of the milestone | `origin`, the repository's own remote. `git ls-remote origin` succeeded. Write access was confirmed only by the push itself |
| Stashes | none |
| Staged changes | none |
| Unstaged modifications to tracked files | `datasets/biomedical.py` (+13), `train.py` (+20), `trainers/biomedccpl.py` (+44 / −2) |
| Untracked entries | 89 top-level entries, including `experiments/`, `docs/` subfolders, `knowledge/`, `research/`, `reports/`, `results/`, `tests/`, many `tools/*.py` and `trainers/*.py`, plus loose files (`BTMRI_Gate5_Code.zip`, `BTMRI_Gate5_Comparison.csv`, `README_V4.txt`, `RUN_Gate5_*.ps1`) |
| `.gitignore` | `__pycache__/`, `*.py[cod]`, `.venv/`, `venv/`, `data/`, `output/`, `outputs/`, `*.pth`, `*.pth.tar`, `*.pt`, `*.ckpt`, `wandb/`, `runs/`, IDE files |
| Requested branch `research/ccpl-m3-m9-milestone` | did not exist locally or on `origin`; created with `git switch -c` from the original HEAD, which keeps all working-tree changes in place |

## Experiment-specific code, dependencies, documentation and results

| Group | Location | Milestone treatment |
|---|---|---|
| Selected experiments | `experiments/ccpl_parameter_efficient_v1` (M1–M3), `ccpl_knowledge_guided_v1` (M5), `ccpl_global_anchored_grounding_v1` (M8), `ccpl_class_balanced_learning_v1` (M9) | source, configs, manifests, compact metrics, workbooks and paired predictions committed; checkpoints, logs and upload ZIPs excluded and hashed |
| History experiments | `ccpl_progressive_grounding_v1` (M4), `ccpl_discriminative_knowledge_v1` (M6), `ccpl_teacher_free_knowledge_v1` (M7), `biomedccpl_reproduction_integrity_gate_v1` (M0 evidence) | compact summaries and metric CSVs committed as evidence |
| Repo-local import closure of the selected code | `trainers/biomedccpl.py`, `train.py`, `datasets/biomedical.py` (all modified, tracked); `trainers/semantic_knowledge.py`, `trainers/srcr_p1.py`, `trainers/research_semantic.py`, `datasets/full_validation.py`, `tools/gate5_data.py`, `tools/full_validation_protocol.py`, `tools/local_semantic_knowledge.py`, `tools/reconcile_btmri_research.py`, `tools/record_btmri_research_approval.py`, `experiments/srcr_phase_g1_implementation_v1/srcr.py` (untracked) | committed in their current working-tree state. They are **required imports** of the archived experiment code, not unrelated changes. `trainers/biomedccpl.py` matches the SHA-256 recorded in the M3 manifest |
| Data protocol | `knowledge/datasets/BTMRI/gate5_v1`, `gate5_multiseed_v1` (split and support manifests: paths, hashes, labels; no images), `docs/btmri_gate5_v1`, `docs/btmri_gate5_multiseed_v1` (configs, initialisation records), `docs/BTMRI_GATE5_DATA_PROVENANCE.md` | committed (selected files) |
| Knowledge banks | `research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json` (M5), `research/discriminative_medical_bank_v1/` (M6) | committed; the rest of `research/dual_teacher_ccpl_v1` (~6.7 GB) excluded |

## Preserved and not staged

All other untracked entries and loose files listed above remain untouched in the working tree. This includes the other `tools/`, `trainers/`, `docs/`, `experiments/`, `reports/`, `results/` and `tests/` content. None of it is staged or committed by this milestone. No file was deleted, moved or reset. No `.gitignore` rule was added.
