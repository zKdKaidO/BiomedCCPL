"""Build results/research_summary.xlsx from the consolidated CSV files (no model execution).

    python docs/research_milestone_m3_m9/tools/build_workbook.py
"""
import csv
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

OUT = Path(__file__).resolve().parents[1]
RES = OUT / "results"
HEAD = PatternFill("solid", fgColor="DDE7F3")


def load(name):
    with open(RES / name, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def conv(v):
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in v else f
    except ValueError:
        return v


def sheet(wb, title, blocks):
    ws = wb.create_sheet(title)
    r = 1
    for caption, table in blocks:
        if caption:
            ws.cell(r, 1, caption).font = Font(bold=True)
            r += 1
        for i, row in enumerate(table):
            for j, v in enumerate(row, 1):
                c = ws.cell(r, j, conv(v) if i else v)
                if i == 0:
                    c.font = Font(bold=True)
                    c.fill = HEAD
            r += 1
        r += 1
    for col in ws.columns:
        width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
    ws.freeze_panes = "A2"
    return ws


def text_sheet(wb, title, lines):
    ws = wb.create_sheet(title)
    for i, (a, b) in enumerate(lines, 1):
        ws.cell(i, 1, a).font = Font(bold=bool(b == "" or i == 1))
        ws.cell(i, 2, b).alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 34
    ws.column_dimensions["B"].width = 120
    return ws


def main():
    wb = Workbook()
    wb.remove(wb.active)
    src = "Source of truth: stored experiment CSV/JSON files listed in artifact_manifest.json; NA = not available in stored records."
    text_sheet(wb, "Research_Overview", [
        ("BiomedCCPL research milestone M3-M9", ""),
        ("Dataset", "BTMRI (4 classes: glioma, meningioma, pituitary, normal brain); Gate5 leakage-filtered split e08dbc2a..."),
        ("Evaluation", "Development VAL only (1,106 images, manifest f0ebfa81...). No TEST results exist for these models."),
        ("Design", "K in {1,2,4,8,16} x seeds {1,2,3}; one final checkpoint per run; no checkpoint selection."),
        ("M3", "Parameter-efficient two-stage adaptation (context then grounding) - accuracy reference."),
        ("M5", "M3 + Stage-1 medical knowledge supervision (SCCM + KDSP teacher) - knowledge reference."),
        ("M8", "Global-Anchored Visual Grounding: frozen global path fused 0.5/0.5 with grounded VGAP path - architecture reference."),
        ("M9", "M8 architecture with class-balanced gradient accumulation in Stage 2 - informative negative result."),
        ("Mean", "Arithmetic mean of 15 runs (K x seed). Average per-K SD = mean over K of the sample SD across 3 seeds."),
        ("Pooled vs per-run rates", "Pooled R_keep = sum(G ok & F ok)/sum(G ok) over runs; per-run mean = average of run-level ratios."),
        ("Provenance", src),
        ("Executions for this milestone", "0 training, 0 inference, 0 historical model executions, no TEST access."),
    ])
    for nm, title in (("accuracy_comparison.csv", "Accuracy"), ("macro_f1_comparison.csv", "Macro_F1"),
                      ("balanced_accuracy_comparison.csv", "Balanced_Accuracy")):
        sheet(wb, title, [(f"{title} (%), development VAL; per-seed, mean, sample SD, worst seed", load(nm))])
    sheet(wb, "Raw_Results", [("All stored M0-M9 runs (M0: 11 matched runs only)", load("raw_results_all_models.csv"))])
    sheet(wb, "Stability", [("Stability summary, all variants (selected models flagged)", load("stability_comparison.csv"))])
    sheet(wb, "Per_Class_Recall", [("Mean per-class recall (%), primary classifier", load("per_class_recall_comparison.csv"))])
    sheet(wb, "Matched_Comparison", [("Summary of matched (K, seed) differences", load("matched_run_summary.csv")),
                                      ("Per-pair differences", load("matched_run_comparison.csv"))])
    sheet(wb, "Global_Local", [("Global / VGAP / Combined accuracy (M8, M9)", load("global_local_accuracy.csv")),
                                ("M8 vs M9 Global logit identity (exact float equality of stored logits)",
                                 load("m8_m9_global_logit_identity.csv")),
                                ("Logit margins and inter-class SD from stored predictions", load("logit_margin_comparison.csv"))])
    sheet(wb, "Complementarity", [("Complementarity counts (mean per run) and rates", load("complementarity_comparison.csv")),
                                   ("Class-level complementarity (pooled)", load("class_complementarity_comparison.csv"))])
    sheet(wb, "Parameters_Runtime", [("Parameters, budgets, runtime (all variants)", load("parameter_runtime_comparison.csv"))])
    text_sheet(wb, "Research_Decisions", [
        ("Decision", "Rationale"),
        ("Retain M3 as accuracy reference", "Highest 15-run mean accuracy (72.36) at 12.1% of M0 trainable parameters."),
        ("Retain M8 as architecture reference", "Lowest average per-K SD (3.03), monotone in K, explicit Global-Local decomposition; mean 71.51 (-0.85 pp vs M3)."),
        ("Retain M5 as knowledge reference", "Strongest knowledge experiment (72.07) but no reliable gain over M3 (8/7 W/L, mean -0.29 pp); Teacher not to be inherited."),
        ("Record M9 as negative result", "Higher SD (5.27), K16 drop to 79.63, VGAP compression flags; do not inherit class-balanced accumulation by default."),
        ("Preserve M6 bank", "Discriminative bank kept as resource for knowledge-guided evidence retrieval (unverified hypothesis)."),
        ("Deprioritize", "CCPL reproduction, progressive grounding schedules, teacher-loss tuning, gradient projection sweeps, blind capacity increases, unmotivated sweeps."),
        ("Future question", "Can medical knowledge provide discriminative queries that guide visual grounding to class-specific evidence? Unverified; nothing implemented."),
    ])
    wb.save(RES / "research_summary.xlsx")
    print([ws.title for ws in wb.worksheets])


if __name__ == "__main__":
    main()
