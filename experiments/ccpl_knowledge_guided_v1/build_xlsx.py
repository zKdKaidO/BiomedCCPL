"""Build CCPL_KNOWLEDGE_GUIDED_RESULTS.xlsx from the CSV deliverables (openpyxl; no model execution)."""
import csv
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Font, PatternFill

EXP = Path(__file__).resolve().parent
HEAD = Font(bold=True, color="FFFFFF")
FILL = PatternFill("solid", fgColor="305496")


def rd(name):
    with (EXP / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        x = float(v)
        return int(x) if x.is_integer() and "." not in v and "e" not in v.lower() else x
    except (TypeError, ValueError):
        return v


def sheet(wb, title, header, rows, widths=14):
    ws = wb.create_sheet(title)
    ws.append(header)
    for c in ws[1]:
        c.font, c.fill = HEAD, FILL
    for r in rows:
        ws.append([num(x) if isinstance(x, str) else x for x in r])
    for i in range(1, len(header) + 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = widths
    ws.freeze_panes = "A2"
    return ws


def main():
    wb = Workbook()
    wb.remove(wb.active)
    agg = rd("AGGREGATED_METRICS.csv")
    for key, title in (("accuracy", "Accuracy"), ("macro_f1", "Macro_F1"), ("balanced_accuracy", "Balanced_Accuracy")):
        rows = [a for a in agg if a["metric"] == key]
        per_k = [[int(a["K"]), float(a["seed1"]), float(a["seed2"]), float(a["seed3"]), float(a["mean"]), float(a["sample_sd"])]
                 for a in rows if a["K"].isdigit()]
        ws = sheet(wb, title, ["K", "Seed 1", "Seed 2", "Seed 3", "Mean", "Sample SD"], per_k)
        for a in rows:
            if not a["K"].isdigit():
                ws.append([a["K"], None, None, None, float(a["mean"]), num(a["sample_sd"]) if a["sample_sd"] else None])
        for row in ws.iter_rows(min_row=2, min_col=2, max_col=6):
            for c in row:
                c.number_format = "0.00"
        ch = LineChart()
        ch.title, ch.y_axis.title, ch.x_axis.title = f"M5 {title} (%) vs K", title, "K"
        ch.add_data(Reference(ws, min_col=2, max_col=5, min_row=1, max_row=6), titles_from_data=True)
        ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=6))
        ch.height, ch.width = 8, 16
        ws.add_chart(ch, "H2")
    raw = rd("ALL_RUN_METRICS.csv")
    sheet(wb, "Raw_Results", list(raw[0]), [list(r.values()) for r in raw])
    pc = rd("PER_CLASS_METRICS.csv")
    classes = sorted({(int(r["class_id"]), r["class_name"]) for r in pc})
    rec = []
    for r in raw:
        rr = {int(p["class_id"]): float(p["recall"]) * 100 for p in pc if p["run_id"] == r["run_id"]}
        rec.append([r["run_id"], int(r["K"]), int(r["seed"])] + [rr[c] for c, _ in classes])
    ws = sheet(wb, "Per_Class_Recall", ["run_id", "K", "seed"] + [f"{n} recall (%)" for _, n in classes], rec, 20)
    for k in (1, 2, 4, 8, 16):
        xs = [x for x in rec if x[1] == k]
        ws.append([f"mean K{k}", k, None] + [sum(x[3 + i] for x in xs) / len(xs) for i in range(len(classes))])
    tb = rd("TRAINING_BEHAVIOR.csv")
    sheet(wb, "Training_Behavior", list(tb[0]), [list(r.values()) for r in tb])
    gs = rd("KNOWLEDGE_SUPERVISION.csv")
    sheet(wb, "Knowledge_Supervision", list(gs[0]), [list(r.values()) for r in gs], 18)
    pr = rd("PARAMETER_RUNTIME.csv")
    sheet(wb, "Parameters_Runtime", list(pr[0]), [list(r.values()) for r in pr], 18)
    out = EXP / "CCPL_KNOWLEDGE_GUIDED_RESULTS.xlsx"
    wb.save(out)
    print(out, wb.sheetnames)


if __name__ == "__main__":
    main()
