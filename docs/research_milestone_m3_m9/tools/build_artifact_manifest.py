"""Build results/artifact_manifest.json: preserved files, excluded artifacts and per-run provenance.

Reads files and stored JSON records only (hashing a checkpoint file reads bytes; nothing is loaded into a model).
Also writes the explicit staging list used for the milestone commits to the path given as argv[1] (optional).

    python docs/research_milestone_m3_m9/tools/build_artifact_manifest.py [staging_list.txt]
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs" / "research_milestone_m3_m9"
EXP = ROOT / "experiments"

SELECTED = {
    "M3": "ccpl_parameter_efficient_v1",
    "M5": "ccpl_knowledge_guided_v1",
    "M8": "ccpl_global_anchored_grounding_v1",
    "M9": "ccpl_class_balanced_learning_v1",
}
HISTORY = {"M4": "ccpl_progressive_grounding_v1", "M6": "ccpl_discriminative_knowledge_v1",
           "M7": "ccpl_teacher_free_knowledge_v1"}

DEPENDENCIES = [  # transitive repo-local imports of the selected experiment code (AST closure)
    "trainers/biomedccpl.py", "train.py", "datasets/biomedical.py", "datasets/full_validation.py",
    "trainers/semantic_knowledge.py", "trainers/srcr_p1.py", "trainers/research_semantic.py",
    "tools/gate5_data.py", "tools/full_validation_protocol.py", "tools/local_semantic_knowledge.py",
    "tools/reconcile_btmri_research.py", "tools/record_btmri_research_approval.py",
    "experiments/srcr_phase_g1_implementation_v1/srcr.py",
]
DATA_PROTOCOL_GLOBS = [
    "knowledge/datasets/BTMRI/gate5_v1/SPLIT.json", "knowledge/datasets/BTMRI/gate5_v1/supports/*",
    "knowledge/datasets/BTMRI/gate5_multiseed_v1/**/*",
    "docs/btmri_gate5_v1/configs/*", "docs/btmri_gate5_v1/initializations/*",
    "docs/btmri_gate5_v1/experiment-plan.json", "docs/btmri_gate5_v1/preflight-data-results.json",
    "docs/btmri_gate5_v1/release-split-verification.json",
    "docs/btmri_gate5_multiseed_v1/configs/*", "docs/btmri_gate5_multiseed_v1/initializations/*",
    "docs/btmri_gate5_multiseed_v1/plan.json", "docs/BTMRI_GATE5_DATA_PROVENANCE.md", "docs/environment-freeze.txt",
    "experiments/biomedccpl_reproduction_integrity_gate_v1/SCIENTIFIC_DECISION.md",
    "experiments/biomedccpl_reproduction_integrity_gate_v1/RESEARCH_SUMMARY.md",
    "experiments/biomedccpl_reproduction_integrity_gate_v1/PUBLISHED_VS_REPRODUCED.csv",
]
KNOWLEDGE_GLOBS = [
    "research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json", "research/dual_teacher_ccpl_v1/README.md",
    "research/discriminative_medical_bank_v1/*",
]
TOP = ["*.py", "*.ps1", "*.md", "*.csv", "*.json", "*.xlsx"]
SELECTED_EXTRA = {
    "M3": ["supports/*", "evaluation/*.csv", "evaluation/*.md", "evaluation/*.json", "evaluation/*.xlsx",
           "evaluation/code/*.py", "evaluation/predictions/*.M3.json"],
    "M5": ["evaluation/predictions/*.json", "evaluation/raw/*.json"],
    "M8": ["predictions/*.json", "eval_runs/*.json"],
    "M9": ["predictions/*.json", "eval_runs/*.json"],
}
HISTORY_FILES = ["SUMMARY.md", "EXPERIMENT_PROTOCOL.md", "EXPERIMENT_MANIFEST.json", "ALL_RUN_METRICS.csv",
                 "AGGREGATED_METRICS.csv", "PER_CLASS_METRICS.csv", "TRAINING_BEHAVIOR.csv",
                 "KNOWLEDGE_SUPERVISION.csv", "MEDICAL_BANK_MANIFEST.json", "GLOBAL_LOCAL_DIAGNOSTICS.csv",
                 "GRADIENT_SUMMARY.csv", "KNOWLEDGE_PROMPTS.json", "VALIDATION_REPORT.json", "PARAMETER_RUNTIME.csv"]
HISTORY_EXTRA = ["experiments/ccpl_teacher_free_knowledge_v1/evaluation/predictions/BTMRI.K8.seed2.M7.json",
                 "experiments/ccpl_teacher_free_knowledge_v1/evaluation/predictions/BTMRI.K8.seed2.M7.ungrounded_diagnostic.json"]
SKIP_NAMES = {"STATUS.json"}  # transient runner state; kept on disk, not archived
MAX_FILE = 5 * 1024 * 1024


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return p.relative_to(ROOT).as_posix()


def expand(base, globs):
    out = []
    for g in globs:
        out += [p for p in base.glob(g) if p.is_file()]
    return out


def main():
    preserved = {}

    def add(paths, category):
        for p in paths:
            if p.name in SKIP_NAMES or "__pycache__" in p.parts or p.suffix in (".pt", ".pth", ".zip", ".log"):
                continue
            if p.stat().st_size > MAX_FILE:
                raise SystemExit(f"unexpectedly large file selected: {p}")
            preserved[rel(p)] = category

    add([ROOT / d for d in DEPENDENCIES], "code dependency (repo-local import closure)")
    add(expand(ROOT, DATA_PROTOCOL_GLOBS), "data / protocol provenance")
    add(expand(ROOT, KNOWLEDGE_GLOBS), "medical knowledge bank")
    for m, d in SELECTED.items():
        add(expand(EXP / d, TOP + SELECTED_EXTRA[m]), f"selected experiment {m}")
    for m, d in HISTORY.items():
        add([EXP / d / f for f in HISTORY_FILES if (EXP / d / f).is_file()], f"history evidence {m}")
    add([ROOT / p for p in HISTORY_EXTRA], "history evidence M7 (compression case)")

    files = [{"path": p, "category": c, "bytes": (ROOT / p).stat().st_size, "sha256": sha(ROOT / p)}
             for p, c in sorted(preserved.items())]

    # ---------------------------------------------------------------- excluded artifacts (recorded, never deleted)
    excluded = []

    def excl(p, reason, hash_it=True):
        if p.is_file():
            excluded.append({"path": rel(p), "bytes": p.stat().st_size, "sha256": sha(p) if hash_it else "NA",
                             "reason": reason})

    for m, d in SELECTED.items():
        for ck in sorted((EXP / d / "checkpoints").glob(f"*.{m}.final.pt")):
            excl(ck, "model checkpoint (PyTorch weights) - not committed by policy")
        for z in sorted((EXP / d).rglob("*_UPLOAD.zip")):
            excl(z, "upload ZIP duplicates files committed individually")
        for lg in sorted((EXP / d / "logs").glob("*")) if (EXP / d / "logs").is_dir() else []:
            excl(lg, "runner log (operational, not research data)", hash_it=False)
    excl(EXP / "ccpl_knowledge_guided_v1/bank/medical_bank.pt", "encoded bank tensor (.pt); re-derivable from SELECTED_KNOWLEDGE.json")
    excl(EXP / "ccpl_discriminative_knowledge_v1/bank/medical_bank.pt", "encoded bank tensor (.pt); re-derivable from SELECTED_KNOWLEDGE.json")
    for p in sorted((EXP / "ccpl_parameter_efficient_v1/evaluation/predictions").glob("*.json")):
        if not p.name.endswith(".M3.json"):
            excl(p, "M1/M2 predictions - not a selected variant (summary metrics are committed)")
    for p in sorted((EXP / "ccpl_parameter_efficient_v1/evaluation/raw").glob("*")):
        excl(p, "M0 re-evaluation raw outputs / raw eval log - M0 is not a selected variant")
    for name in ("research/dual_teacher_ccpl_v1/teacher_bank.pt", "research/dual_teacher_ccpl_v1/TRAIN_TEACHER_CACHE.pt"):
        excl(ROOT / name, "feature cache / tensor file from an earlier study (large or binary)")
    dirs_note = [
        {"path": f"experiments/{d}/runs/", "reason": "per-run train logs and per-step JSONL (large raw logs; gitignored 'runs/'). "
                                                      "Key provenance fields are extracted into run_provenance below."}
        for d in SELECTED.values()]
    dirs_note.append({"path": "experiments/biomedccpl_paper_reproduction_v1/", "reason": "~285 GB reproduction outputs (datasets, checkpoints)"})
    dirs_note.append({"path": "research/dual_teacher_ccpl_v1/ (other than SELECTED_KNOWLEDGE.json, README.md)",
                      "reason": "~6.7 GB earlier study (checkpoints, caches); only the bank source is needed"})
    dirs_note.append({"path": "outputs/btmri_gate5_v1/, outputs/btmri_gate5_multiseed_v1/",
                      "reason": "historical M0 checkpoints and logs (gitignored 'outputs/'); hashes listed in BASELINE_REFERENCE.json"})
    dirs_note.append({"path": "dataset images (F:\\FewShotMedicalVLM\\datasets\\biomedcoop_official\\BTMRI)",
                      "reason": "medical images are never committed; identified by file_sha256 in SPLIT.json and support manifests"})

    # ---------------------------------------------------------------- per-run provenance from stored records
    prov = []
    fields = ("support_content_sha256", "support_path", "initial_adaptable_sha256", "final_adaptable_sha256",
              "checkpoint_sha256", "data_stream_sha256", "split_content_sha256", "resumed_from_epoch", "gpu")
    for m, d in SELECTED.items():
        for k in (1, 2, 4, 8, 16):
            for s in (1, 2, 3):
                rid = f"BTMRI.K{k}.seed{s}.{m}"
                cp = EXP / d / "runs" / rid / "COMPLETE.json"
                ck = EXP / d / "checkpoints" / f"{rid}.final.pt"
                rec = {"run_id": rid}
                if cp.is_file():
                    c = json.loads(cp.read_text(encoding="utf-8"))
                    rec.update({f: c.get(f, "NA") for f in fields})
                    rec["record"] = rel(cp)
                else:
                    rec["record"] = "NA (run record unavailable)"
                rec["checkpoint_file_sha256"] = sha(ck) if ck.is_file() else "NA"
                rec["checkpoint_hash_matches_record"] = (rec["checkpoint_file_sha256"] == rec.get("checkpoint_sha256"))
                prov.append(rec)

    man = {
        "artifact_type": "biomedccpl_research_milestone_m3_m9_artifact_manifest",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "BTMRI", "evaluation": "development VAL (manifest f0ebfa81ab182dc619aa280c519a7f988eb72ca06d56047bd72b9d2c07655be6, n=1106); no TEST",
        "split_content_sha256": "e08dbc2a43d32c0e3760711b8533d9002c61b318c7de09dc1be2f108d2260e78",
        "selected_variants": SELECTED, "history_variants": HISTORY,
        "knowledge_banks": {
            "M5": {"path": "research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json",
                   "sha256": sha(ROOT / "research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json")},
            "M6": {"path": "research/discriminative_medical_bank_v1/SELECTED_KNOWLEDGE.json",
                   "sha256": sha(ROOT / "research/discriminative_medical_bank_v1/SELECTED_KNOWLEDGE.json")},
        },
        "preserved_files": files,
        "preserved_count": len(files), "preserved_bytes": sum(f["bytes"] for f in files),
        "excluded_files": excluded, "excluded_directories": dirs_note,
        "run_provenance": prov,
        "notes": ["Prediction JSONs contain dataset-relative image paths (e.g. 'glioma_tumor/image01.jpg'), file SHA-256, "
                  "labels and logits only; no patient identifiers exist in the dataset metadata. They also contain the local "
                  "absolute checkpoint path (machine path, no credentials).",
                  "Modified tracked files trainers/biomedccpl.py, train.py and datasets/biomedical.py are committed in their "
                  "working-tree state because the archived experiment code imports them; trainers/biomedccpl.py equals the "
                  "SHA-256 recorded in the M3 EXPERIMENT_MANIFEST.json."],
    }
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    (OUT / "results" / "artifact_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text("\n".join(f["path"] for f in files) + "\n", encoding="utf-8")
    bad = [r["run_id"] for r in prov if not r["checkpoint_hash_matches_record"]]
    print(json.dumps({"preserved": len(files), "bytes": man["preserved_bytes"], "excluded": len(excluded),
                      "runs": len(prov), "checkpoint_hash_mismatch": bad}, indent=1))


if __name__ == "__main__":
    main()
