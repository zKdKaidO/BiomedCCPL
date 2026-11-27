"""Build CCPL_PARAMETER_EFFICIENT_RESULTS.xlsx from the evaluation CSVs (read-only inputs)."""
import csv
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference, ScatterChart, Series
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

EVAL = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
KS = (1, 2, 4, 8, 16)
HEAD = PatternFill("solid", fgColor="1F3864")
NOTE = PatternFill("solid", fgColor="FFF2CC")
NAFILL = PatternFill("solid", fgColor="EDEDED")
WHITE = Font(color="FFFFFF", bold=True)


def rd(name):
    with (EVAL / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    if x in (None, "", "NA"):
        return None
    try:
        return float(x)
    except ValueError:
        return x


def header(ws, row, cols):
    for j, c in enumerate(cols, 1):
        cell = ws.cell(row=row, column=j, value=c)
        cell.fill, cell.font = HEAD, WHITE
        cell.alignment = Alignment(wrap_text=True, vertical="center")


def put(ws, r, c, v, fmt=None):
    cell = ws.cell(row=r, column=c)
    if v is None or v == "NA":
        cell.value = "NA"
        cell.fill = NAFILL
        cell.alignment = Alignment(horizontal="center")
    else:
        cell.value = v
        if fmt:
            cell.number_format = fmt
    return cell


def widths(ws, w=14, first=22):
    for j in range(1, ws.max_column + 1):
        ws.column_dimensions[get_column_letter(j)].width = first if j == 1 else w
    ws.freeze_panes = "B3" if ws.max_row > 3 else None


def metric_sheet(wb, title, metric, agg, label):
    ws = wb.create_sheet(title)
    ws["A1"] = f"{label} (%) on Gate5 clean validation (n=1,106). Cells: mean ± sample SD across seeds; [n] = number of seeds."
    ws["A1"].font = Font(bold=True)
    cols = ["Variant"] + [f"K{k}" for k in KS] + ["Mean over K", "Mean over 11 matched conditions", "Trainable params", "Note"]
    header(ws, 2, cols)
    rows = [a for a in agg if a["metric"] == metric]
    for i, a in enumerate(rows, 3):
        put(ws, i, 1, a["variant"])
        for j, k in enumerate(KS, 2):
            m, s, n = num(a[f"K{k}_mean"]), num(a[f"K{k}_sd"]), int(float(a[f"K{k}_n_seeds"]))
            txt = "NA" if m is None else (f"{m:.2f} ± {s:.2f} [n={n}]" if s is not None else f"{m:.2f} [n={n}, no SD]")
            put(ws, i, j, txt)
        mk = num(a["mean_over_K"])
        put(ws, i, 7, None if mk is None else round(mk, 2), "0.00")
        put(ws, i, 8, round(float(a["mean_over_11_matched_conditions"]), 2), "0.00")
        put(ws, i, 9, int(float(a["trainable_params"])), "#,##0")
        put(ws, i, 10, a["note"])
    # numeric block for charts
    base = len(rows) + 6
    ws.cell(row=base - 1, column=1, value=f"Numeric means ({label}, %) used for the chart").font = Font(bold=True)
    header(ws, base, ["K"] + [a["variant"] for a in rows])
    for i, k in enumerate(KS, base + 1):
        put(ws, i, 1, f"K{k}")
        for j, a in enumerate(rows, 2):
            put(ws, i, j, num(a[f"K{k}_mean"]), "0.00")
    ch = LineChart()
    ch.title = f"{label} vs K (M0: 3 seeds at K1/K2/K4, 1 seed at K8/K16)"
    ch.y_axis.title = f"{label} (%)"
    ch.x_axis.title = "Shots per class (K)"
    data = Reference(ws, min_col=2, max_col=1 + len(rows), min_row=base, max_row=base + len(KS))
    ch.add_data(data, titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=base + 1, max_row=base + len(KS)))
    ch.height, ch.width = 9, 18
    ws.add_chart(ch, f"A{base + len(KS) + 3}")
    widths(ws, 22, 12)
    ws.column_dimensions["J"].width = 70
    return ws


def table_sheet(wb, title, rows, cols, note=None, fmts=None):
    ws = wb.create_sheet(title)
    ws["A1"] = note or title
    ws["A1"].font = Font(bold=True)
    header(ws, 2, cols)
    fmts = fmts or {}
    for i, r in enumerate(rows, 3):
        for j, c in enumerate(cols, 1):
            v = r.get(c)
            nv = num(v) if c not in ("run_id", "variant", "class_name", "status", "contrast", "comparison") else v
            put(ws, i, j, nv, fmts.get(c, "0.00" if isinstance(nv, float) and not float(nv).is_integer() else None))
    widths(ws)
    return ws


def main():
    agg = rd("AGGREGATED_METRICS.csv")
    wb = Workbook()
    wb.remove(wb.active)
    metric_sheet(wb, "Accuracy", "accuracy", agg, "Accuracy")
    metric_sheet(wb, "Macro_F1", "macro_f1", agg, "Macro-F1")
    metric_sheet(wb, "Balanced_Accuracy", "balanced_accuracy", agg, "Balanced accuracy")

    raw = rd("ALL_RUN_METRICS.csv")
    table_sheet(wb, "Raw_Results", raw,
                ["run_id", "variant", "K", "seed", "accuracy_pct", "macro_f1_pct", "balanced_accuracy_pct", "n_val",
                 "trainable_params", "optimizer_steps", "training_seconds", "peak_cuda_allocated_mib", "source"],
                "Every individual run (%, unrounded in CSV). M0 = historical Gate5 E0, 11 matched conditions only.",
                {"trainable_params": "#,##0", "optimizer_steps": "#,##0"})

    comp = rd("MATCHED_COMPARISONS.csv")
    ccols = ["comparison", "contrast", "condition_set", "n_conditions", "mean_acc_diff_pp", "median_acc_diff_pp",
             "sd_acc_diff_pp", "wins", "ties", "losses", "largest_improvement_pp", "largest_improvement_condition",
             "largest_degradation_pp", "largest_degradation_condition", "mean_macro_f1_diff_pp", "mean_balanced_acc_diff_pp"] + \
            [f"K{k}_mean_acc_diff_pp" for k in KS] + [f"K{k}_n" for k in KS] + [f"seed{s}_mean_acc_diff_pp" for s in (1, 2, 3)] + \
            [c for c in comp[0] if c.startswith("recall_diff_pp_")]
    ws = table_sheet(wb, "Matched_Comparisons", comp, ccols,
                     "Paired differences in percentage points (pp), first minus second. A/D/E use the 11 M0-matched conditions; "
                     "B/C use all 15. K-conditions share validation images and are NOT independent replicates.")
    det = rd("MATCHED_COMPARISONS_PER_CONDITION.csv")
    start = len(comp) + 6
    ws.cell(row=start - 1, column=1, value="Per-condition paired differences (pp)").font = Font(bold=True)
    dcols = ["comparison", "contrast", "K", "seed", "acc_a", "acc_b", "acc_diff_pp", "macro_f1_diff_pp", "balanced_acc_diff_pp", "outcome"]
    header(ws, start, dcols)
    for i, r in enumerate(det, start + 1):
        for j, c in enumerate(dcols, 1):
            v = r[c] if c in ("comparison", "contrast", "outcome") else num(r[c])
            put(ws, i, j, v, "0.00" if isinstance(v, float) else None)

    pc = rd("PER_CLASS_METRICS.csv")
    classes = ["glioma tumor", "meningioma tumor", "pituitary tumor", "normal brain"]
    ws = wb.create_sheet("Per_Class_Recall")
    ws["A1"] = "Per-class recall (%) — mean over available seeds [n seeds]; per-run values below."
    ws["A1"].font = Font(bold=True)
    header(ws, 2, ["Variant", "K", "n seeds"] + classes)
    r = 3
    for v in ("M0", "M1", "M2", "M3"):
        for k in KS:
            sel = [p for p in pc if p["variant"] == v and int(p["K"]) == k]
            seeds = sorted({p["seed"] for p in sel})
            put(ws, r, 1, v)
            put(ws, r, 2, k)
            put(ws, r, 3, len(seeds))
            for j, c in enumerate(classes, 4):
                xs = [100 * float(p["recall"]) for p in sel if p["class_name"] == c]
                put(ws, r, j, sum(xs) / len(xs) if xs else None, "0.00")
            r += 1
    r += 2
    header(ws, r, ["run_id", "variant", "K", "seed", "class_name", "precision", "recall", "f1"])
    for p in pc:
        r += 1
        for j, c in enumerate(["run_id", "variant", "K", "seed", "class_name", "precision", "recall", "f1"], 1):
            v = p[c] if c in ("run_id", "variant", "class_name") else num(p[c])
            put(ws, r, j, v, "0.000" if c in ("precision", "recall", "f1") else None)
    widths(ws, 16, 24)

    prt = rd("PARAMETER_RUNTIME_COMPARISON.csv")
    pcols = ["variant", "trainable_params", "reduction_vs_M0_pct", "params_ratio_vs_M0", "mean_accuracy_over_11_matched_pct",
             "mean_accuracy_all_runs_pct", "n_runs", "total_training_seconds", "mean_seconds_per_step"] + \
            [f"K{k}_mean_training_seconds" for k in KS] + ["max_peak_cuda_allocated_mib", "stage1_trainable", "stage2_trainable",
                                                           "frozen_backbone_note"]
    ws = table_sheet(wb, "Parameters_Runtime", prt, pcols,
                     "Trainable parameters, reduction vs M0, training time (s) and peak CUDA memory. M0 timings come from a "
                     "different historical session. Fewer trainable parameters != smaller model or faster inference.",
                     {"trainable_params": "#,##0", "stage1_trainable": "#,##0", "stage2_trainable": "#,##0",
                      "reduction_vs_M0_pct": "0.0", "params_ratio_vs_M0": "0.000"})
    sc = ScatterChart()
    sc.title = "Accuracy (11 matched conditions) vs trainable parameters (millions)"
    sc.style = 13
    sc.x_axis.title = "Trainable parameters (M)"
    sc.y_axis.title = "Mean accuracy (%)"
    base = len(prt) + 6
    header(ws, base, ["variant", "trainable_params_M", "mean_accuracy_11_matched_pct", "total_training_minutes"])
    for i, p in enumerate(prt, base + 1):
        put(ws, i, 1, p["variant"])
        put(ws, i, 2, float(p["trainable_params"]) / 1e6, "0.000")
        put(ws, i, 3, float(p["mean_accuracy_over_11_matched_pct"]), "0.00")
        put(ws, i, 4, float(p["total_training_seconds"]) / 60, "0.0")
    for i in range(len(prt)):
        s = Series(Reference(ws, min_col=3, min_row=base + 1 + i), Reference(ws, min_col=2, min_row=base + 1 + i),
                   title=prt[i]["variant"])
        s.marker.symbol = "circle"
        s.marker.size = 10
        s.graphicalProperties.line.noFill = True
        sc.series.append(s)
    sc.height, sc.width = 9, 16
    ws.add_chart(sc, f"A{base + len(prt) + 3}")
    bc = BarChart()
    bc.title = "Trainable parameters (M) by variant"
    bc.add_data(Reference(ws, min_col=2, min_row=base, max_row=base + len(prt)), titles_from_data=True)
    bc.set_categories(Reference(ws, min_col=1, min_row=base + 1, max_row=base + len(prt)))
    bc.height, bc.width = 9, 14
    ws.add_chart(bc, f"J{base + len(prt) + 3}")

    tb = rd("TRAINING_BEHAVIOR.csv")
    table_sheet(wb, "Training_Behavior", tb, list(tb[0].keys()),
                "Epoch-mean training losses/accuracy from existing logs (train acc uses random-resized-crop augmentation; "
                "val uses resize+center-crop). Gap ≠ causal evidence of overfitting.")
    bcomp = rd("BASELINE_COMPATIBILITY.csv")
    table_sheet(wb, "Baseline_Compatibility", bcomp, list(bcomp[0].keys()),
                "Historical M0 pairing. NA = no matched M0 (not retrained; comparisons unavailable).")
    out = EVAL / "CCPL_PARAMETER_EFFICIENT_RESULTS.xlsx"
    wb.save(out)
    print(out)


if __name__ == "__main__":
    main()
