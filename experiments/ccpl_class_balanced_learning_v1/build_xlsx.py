"""Build CCPL_CLASS_BALANCED_LEARNING_RESULTS.xlsx from the M9 CSV deliverables (read-only inputs).
Run with any Python that has openpyxl (the project venv lacks it; system Python is used).
"""
import csv
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

EXP = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
KS = (1, 2, 4, 8, 16)
PATHS = ("combined", "global", "vgap")
HEAD = PatternFill("solid", fgColor="1F3864")
PRIM = PatternFill("solid", fgColor="E2EFDA")
WHITE = Font(color="FFFFFF", bold=True)
BOLD = Font(bold=True)


def rd(name):
    with (EXP / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        x = float(v)
        return int(x) if x.is_integer() and "." not in str(v) else x
    except (TypeError, ValueError):
        return v


def header(ws, row, values):
    for j, v in enumerate(values, 1):
        c = ws.cell(row=row, column=j, value=v)
        c.fill, c.font = HEAD, WHITE


def autosize(ws):
    for col in ws.columns:
        width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(10, width + 2), 48)
    ws.freeze_panes = "A2"


def table_sheet(wb, title, rows, note=None):
    ws = wb.create_sheet(title)
    start = 1
    if note:
        ws.cell(row=1, column=1, value=note).font = BOLD
        start = 3
    header(ws, start, list(rows[0].keys()))
    for i, r in enumerate(rows, start + 1):
        for j, v in enumerate(r.values(), 1):
            ws.cell(row=i, column=j, value=num(v))
    autosize(ws)
    if note:
        ws.freeze_panes = f"A{start + 1}"
    return ws


def metric_sheet(wb, title, metric, agg, allrows):
    ws = wb.create_sheet(title)
    ws.cell(row=1, column=1, value=f"M9 {title.replace('_', ' ')} (%) on clean BTMRI VAL (n=1106). Primary = combined (gamma=0.5).").font = BOLD
    r0 = 3
    for path in PATHS:
        ws.cell(row=r0, column=1, value=f"{path}{' (PRIMARY)' if path == 'combined' else ' (internal diagnostic)'}").font = BOLD
        header(ws, r0 + 1, ["K", "seed 1", "seed 2", "seed 3", "mean", "sample SD", "worst seed"])
        for i, k in enumerate(KS):
            a = [x for x in agg if x["path"] == path and x["metric"] == metric and int(x["K"]) == k][0]
            vals = [k, float(a["seed1"]), float(a["seed2"]), float(a["seed3"]), float(a["mean"]), float(a["sample_sd"]), float(a["min"])]
            for j, v in enumerate(vals, 1):
                c = ws.cell(row=r0 + 2 + i, column=j, value=v)
                if path == "combined":
                    c.fill = PRIM
                if j > 1:
                    c.number_format = "0.00"
        if path == "combined":
            ch = LineChart()
            ch.title, ch.y_axis.title, ch.x_axis.title = f"Combined {metric} vs K (mean)", metric, "K"
            ch.add_data(Reference(ws, min_col=5, min_row=r0 + 1, max_row=r0 + 6), titles_from_data=True)
            ch.set_categories(Reference(ws, min_col=1, min_row=r0 + 2, max_row=r0 + 6))
            ch.height, ch.width = 7, 14
            ws.add_chart(ch, "J3")
        r0 += 9
    for col in "ABCDEFG":
        ws.column_dimensions[col].width = 14
    return ws


def main():
    agg = rd("AGGREGATED_METRICS.csv")
    allrows = rd("ALL_RUN_METRICS.csv")
    wb = Workbook()
    wb.remove(wb.active)
    metric_sheet(wb, "Accuracy", "accuracy", agg, allrows)
    metric_sheet(wb, "Macro_F1", "macro_f1", agg, allrows)
    metric_sheet(wb, "Balanced_Accuracy", "balanced_accuracy", agg, allrows)
    table_sheet(wb, "Raw_Results", allrows)
    pc = rd("PER_CLASS_METRICS.csv")
    ws = wb.create_sheet("Per_Class_Recall")
    classes = ["glioma tumor", "meningioma tumor", "pituitary tumor", "normal brain"]
    header(ws, 1, ["run_id", "K", "seed", "path"] + [f"recall {c}" for c in classes] + [f"F1 {c}" for c in classes])
    i = 2
    for r in allrows:
        for path in PATHS:
            sub = {int(x["class_id"]): x for x in pc if x["run_id"] == r["run_id"] and x["path"] == path}
            vals = [r["run_id"], int(r["K"]), int(r["seed"]), path] + [float(sub[c]["recall"]) for c in range(4)] + \
                   [float(sub[c]["f1"]) for c in range(4)]
            for j, v in enumerate(vals, 1):
                c = ws.cell(row=i, column=j, value=v)
                if path == "combined":
                    c.fill = PRIM
                if j > 4:
                    c.number_format = "0.000"
            i += 1
    autosize(ws)
    table_sheet(wb, "Stability", rd("STABILITY_SUMMARY.csv"),
                "Per-K mean / sample SD / worst seed; OVERALL row: mean of 15 runs, average of the five per-K SDs, worst run, monotonicity.")
    table_sheet(wb, "Global_Local_Diagnostics", rd("GLOBAL_LOCAL_DIAGNOSTICS.csv"))
    table_sheet(wb, "Complementarity", rd("COMPLEMENTARITY_ANALYSIS.csv"),
                "GV_* = Global vs VGAP; GF_* = Global vs Combined. Counts out of 1106 VAL images (single M9 evaluation pass).")
    table_sheet(wb, "Class_Complementarity", rd("CLASS_LEVEL_COMPLEMENTARITY.csv"))
    table_sheet(wb, "Logit_Margins", rd("LOGIT_MARGIN_STATISTICS.csv"))
    table_sheet(wb, "Training_Behavior", rd("TRAINING_BEHAVIOR.csv"))
    table_sheet(wb, "Optimization", rd("OPTIMIZATION_STATISTICS.csv"), "Per-epoch and per-run (epoch=ALL) accumulated gradient norms; Stage 2: one update per class-balanced group.")
    table_sheet(wb, "Parameters_Runtime", rd("PARAMETER_RUNTIME.csv"))
    out = EXP / "CCPL_CLASS_BALANCED_LEARNING_RESULTS.xlsx"
    wb.save(out)
    print(out, [ws.title for ws in wb.worksheets])


if __name__ == "__main__":
    main()
