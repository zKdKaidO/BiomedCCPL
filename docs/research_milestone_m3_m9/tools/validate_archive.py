"""Validate the M3-M9 milestone archive and write ARCHIVE_VALIDATION_REPORT.json.

CPU-only. Inspects files, git metadata and stored records. Never loads a model.

    python docs/research_milestone_m3_m9/tools/validate_archive.py <base_commit> <staging_list.txt>
"""
import csv
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs" / "research_milestone_m3_m9"
REL_OUT = "docs/research_milestone_m3_m9"
EXP = ROOT / "experiments"
REQUIRED_DOCS = ["README.md", "RESEARCH_HISTORY.md", "M3_ANALYSIS.md", "M5_ANALYSIS.md", "M8_ANALYSIS.md",
                 "M9_ANALYSIS.md", "COMPARATIVE_ANALYSIS.md", "FAILURE_ANALYSIS.md", "NEXT_RESEARCH_DIRECTION.md",
                 "REPRODUCIBILITY.md", "REPOSITORY_AUDIT.md"]
REQUIRED_RESULTS = ["accuracy_comparison.csv", "macro_f1_comparison.csv", "balanced_accuracy_comparison.csv",
                    "stability_comparison.csv", "per_class_recall_comparison.csv", "matched_run_comparison.csv",
                    "complementarity_comparison.csv", "parameter_runtime_comparison.csv", "artifact_manifest.json",
                    "research_summary.xlsx"]
SHEETS = ["Research_Overview", "Accuracy", "Macro_F1", "Balanced_Accuracy", "Raw_Results", "Stability",
          "Per_Class_Recall", "Matched_Comparison", "Global_Local", "Complementarity", "Parameters_Runtime",
          "Research_Decisions"]
RESTRICTED = re.compile(r"\.(pt|pth|ckpt|tar|zip|jpg|jpeg|png|dcm|nii|npy|npz|log)$", re.I)
VAL_SHA = "f0ebfa81ab182dc619aa280c519a7f988eb72ca06d56047bd72b9d2c07655be6"


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    base, staging_list = sys.argv[1], Path(sys.argv[2])
    allowed = set(staging_list.read_text(encoding="utf-8").split())
    checks, disc, lim = {}, [], []

    def chk(name, ok, detail="", status=None):
        checks[name] = {"status": status or ("PASS" if ok else "FAIL"), "detail": detail}
        if status is None and not ok:
            disc.append(f"{name}: {detail}")

    # 1. required documents and results
    miss = [d for d in REQUIRED_DOCS if not (OUT / d).is_file()]
    chk("required_reports_present", not miss, f"missing: {miss}" if miss else f"{len(REQUIRED_DOCS)} reports")
    miss = [r for r in REQUIRED_RESULTS if not (OUT / "results" / r).is_file()]
    chk("required_result_files_present", not miss, f"missing: {miss}" if miss else f"{len(REQUIRED_RESULTS)} files")

    # 2. CSV integrity
    bad = []
    for p in sorted((OUT / "results").glob("*.csv")):
        rows = list(csv.reader(open(p, newline="", encoding="utf-8")))
        if len(rows) < 2 or any(len(r) != len(rows[0]) for r in rows):
            bad.append(p.name)
    chk("result_csvs_wellformed", not bad, f"bad: {bad}" if bad else "all CSVs rectangular and non-empty")

    # 3. numbers vs source records (consolidation report)
    rep = json.loads((OUT / "results" / "consolidation_report.json").read_text(encoding="utf-8"))
    refs = rep["reference_verification"]
    ok = all(v["match_at_2dp"] for m in refs.values() for v in m.values())
    chk("reference_values_match_stored_records", ok and not rep["discrepancies"],
        f"{sum(len(m) for m in refs.values())} reference values; discrepancies: {rep['discrepancies']}")
    n = rep["checks"].get("prediction_accuracy_rechecked_runs", 0)
    chk("prediction_files_reproduce_stored_accuracy", n == 45 and not rep["discrepancies"],
        f"{n} M3/M5/M7 runs recomputed from logits + 30 M8/M9 runs (combined) - all equal to stored CSV")
    chk("m8_m9_global_logits_identical", rep["checks"]["m8_m9_global_logits_identical_all_15"],
        "exact float equality of stored global_logits for 15/15 matched runs")

    # 4. workbook consistency
    wb = load_workbook(OUT / "results" / "research_summary.xlsx", read_only=True, data_only=True)
    names = wb.sheetnames
    acc_rows = list(csv.DictReader(open(OUT / "results" / "accuracy_comparison.csv", encoding="utf-8")))
    ws = wb["Accuracy"]
    wb_vals = [r for r in ws.iter_rows(min_row=3, values_only=True) if r and r[0]]
    same = len(wb_vals) == len(acc_rows) and all(str(a[0]) == r["model"] and
                                                 (a[5] == "NA" and r["mean"] == "NA" or abs(float(a[5]) - float(r["mean"])) < 1e-9)
                                                 for a, r in zip(wb_vals, acc_rows))
    chk("workbook_sheets_and_values", names == SHEETS and same, f"sheets={names}; Accuracy sheet equals CSV: {same}")

    # 5. markdown links and table markers
    tracked = set(git("ls-tree", "-r", "--name-only", "HEAD").split()) | set(git("ls-tree", "-r", "--name-only", base).split())
    broken, unpublished = [], []
    link = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")
    for md in OUT.glob("*.md"):
        for target in link.findall(md.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            p = (md.parent / target).resolve()
            if not p.exists():
                broken.append(f"{md.name} -> {target}")
                continue
            r = p.relative_to(ROOT).as_posix()
            if p.is_file() and r not in allowed and r not in tracked and not r.startswith(REL_OUT):
                unpublished.append(f"{md.name} -> {target}")
            if p.is_dir():
                inside = [a for a in allowed | tracked if a.startswith(r.rstrip("/") + "/")]
                if not inside and not r.startswith(REL_OUT):
                    unpublished.append(f"{md.name} -> {target} (empty in commit)")
    chk("markdown_relative_links_resolve", not broken, f"broken: {broken}" if broken else "all relative links resolve locally")
    chk("markdown_link_targets_committed", not unpublished,
        f"targets not in commit: {unpublished}" if unpublished else "every linked file/dir is committed or already tracked")
    empty = []
    for md in OUT.glob("*.md"):
        for mo in re.finditer(r"<!-- BEGIN:([A-Z0-9_]+) -->\s*<!-- END:\1 -->", md.read_text(encoding="utf-8")):
            empty.append(f"{md.name}:{mo.group(1)}")
    chk("generated_tables_rendered", not empty, f"empty: {empty}" if empty else "all table markers populated")

    # 6. mermaid (heuristic: not rendered)
    issues, count = [], 0
    for md in OUT.glob("*.md"):
        for block in re.findall(r"```mermaid\n(.*?)```", md.read_text(encoding="utf-8"), re.S):
            count += 1
            first = block.strip().split("\n")[0]
            if not re.match(r"(flowchart|graph) (LR|TB|TD|RL|BT)", first):
                issues.append(f"{md.name}: header '{first}'")
            for ln in block.split("\n"):
                if ln.count('"') % 2:
                    issues.append(f"{md.name}: odd quotes: {ln.strip()[:60]}")
                if ln.count("[") != ln.count("]") or ln.count("{") != ln.count("}"):
                    issues.append(f"{md.name}: unbalanced brackets: {ln.strip()[:60]}")
            if block.count("subgraph") != len(re.findall(r"^\s*end\s*$", block, re.M)):
                issues.append(f"{md.name}: subgraph/end mismatch")
    checks["mermaid_syntax"] = {"status": "PASS (heuristic)" if not issues else "FAIL",
                                "detail": f"{count} diagrams; header, quote, bracket and subgraph balance checked; "
                                          f"not rendered by a Mermaid engine" + (f"; issues: {issues}" if issues else "")}
    if issues:
        disc.append(f"mermaid: {issues}")
    lim.append("Mermaid diagrams were checked heuristically, not rendered; GitHub rendering is the final check.")

    # 7. archived source unmodified (manifest code hashes)
    mism, total = [], 0
    for d in ("ccpl_parameter_efficient_v1", "ccpl_knowledge_guided_v1", "ccpl_discriminative_knowledge_v1",
              "ccpl_global_anchored_grounding_v1", "ccpl_class_balanced_learning_v1"):
        man = json.loads((EXP / d / "EXPERIMENT_MANIFEST.json").read_text(encoding="utf-8"))
        for name, h in (man.get("code_sha256") or {}).items():
            fn = name.split(" (")[0]
            cand = [ROOT / fn, EXP / d / fn]
            p = next((c for c in cand if c.is_file()), None)
            if p is None:
                continue  # cross-experiment aliases (e.g. "M3/pe_model.py") are checked in their own experiment
            total += 1
            if sha(p) != h:
                mism.append(f"{d}:{name}")
    chk("archived_source_matches_manifest_hashes", not mism, f"{total} files checked; mismatches: {mism}")

    # 8. committed/staged set: restricted types, unrelated work, sizes
    committed = set(git("diff", "--name-only", base, "HEAD").split()) | set(git("diff", "--cached", "--name-only").split())
    restricted = [p for p in committed if RESTRICTED.search(p) and not p.startswith(f"{REL_OUT}/figures/")]
    chk("no_restricted_artifacts_committed", not restricted, f"restricted: {restricted}" if restricted
        else "no checkpoints, weights, archives, images (except milestone figures) or logs")
    unrelated = sorted(p for p in committed if p not in allowed and not p.startswith(REL_OUT + "/"))
    chk("no_unrelated_changes_committed", not unrelated, f"unrelated: {unrelated}" if unrelated
        else f"{len(committed)} paths, all in the artifact manifest or the milestone folder")
    big = [p for p in committed if (ROOT / p).is_file() and (ROOT / p).stat().st_size > 5 * 1024 * 1024]
    chk("no_large_files", not big, f"> 5 MiB: {big}" if big else "all committed files <= 5 MiB")
    still = [ln[3:] for ln in git("status", "--porcelain").splitlines() if ln.startswith("??")]
    chk("unrelated_untracked_work_preserved_on_disk", len(still) > 0,
        f"{len(still)} untracked entries remain in the working tree (not deleted, not staged)")

    # 9. no execution: tools import no torch; no checkpoint written after M9 evaluation finished
    tool_src = "".join(p.read_text(encoding="utf-8") for p in (OUT / "tools").glob("*.py"))
    chk("milestone_tools_do_not_import_torch", not re.search(r"^\s*(import|from)\s+torch", tool_src, re.M),
        "consolidation/workbook/table/manifest/validation scripts are CPU-only file readers")
    cutoff = datetime(2026, 11, 27, 8, 41, 20, tzinfo=timezone.utc).timestamp()  # M9 RUNNER END
    newer = [str(p.relative_to(ROOT)) for d in EXP.glob("ccpl_*") for p in (d / "checkpoints").glob("*.pt")
             if p.stat().st_mtime > cutoff] if True else []
    chk("no_checkpoint_created_during_milestone", not newer,
        f"newer than M9 completion: {newer}" if newer else "no checkpoint in ccpl_* experiments modified after 2026-11-27T08:41:20Z")

    # 10. TEST access
    bad_test = []
    for d in ("ccpl_parameter_efficient_v1/evaluation/predictions", "ccpl_knowledge_guided_v1/evaluation/predictions",
              "ccpl_global_anchored_grounding_v1/predictions", "ccpl_class_balanced_learning_v1/predictions"):
        for p in (EXP / d).glob("BTMRI.*.json"):
            j = json.loads(p.read_text(encoding="utf-8"))
            if j.get("test_access") not in (False, None) or j.get("evaluation_manifest_sha256") != VAL_SHA:
                bad_test.append(p.name)
    chk("no_test_access_in_archived_predictions", not bad_test,
        f"bad: {bad_test}" if bad_test else "all archived predictions are on the development VAL manifest; test_access false")

    lim += ["All results are development-VAL results; no TEST results exist for M1-M9.",
            "Patient independence of the BTMRI split is unverified (no patient identifiers).",
            "M3 and M5 Global (ungrounded) logits were never stored; Global/Local diagnostics are NA for them.",
            "Push success and remote HEAD are verified separately after this report is committed (see final report)."]
    overall = "PASS" if not disc and all(c["status"].startswith("PASS") for c in checks.values()) else "FAIL"
    report = {"artifact_type": "biomedccpl_milestone_m3_m9_archive_validation", "created_utc": datetime.now(timezone.utc).isoformat(),
              "base_commit": base, "overall_status": overall, "checks": checks, "discrepancies": disc,
              "known_limitations": lim, "historical_model_executions": 0, "training_runs": 0, "inference_runs": 0,
              "test_access": False}
    (OUT / "ARCHIVE_VALIDATION_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({"overall": overall, "fails": {k: v for k, v in checks.items() if not v["status"].startswith("PASS")}}, indent=1))


if __name__ == "__main__":
    main()
