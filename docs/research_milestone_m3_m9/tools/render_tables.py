"""Inject result tables into the milestone Markdown files.

Every quantitative table in the milestone documents sits between markers
    <!-- BEGIN:NAME --> ... <!-- END:NAME -->
and is regenerated from results/*.csv by this script, so the documents cannot drift from the data.

    python docs/research_milestone_m3_m9/tools/render_tables.py
"""
import csv
import json
import re
import statistics as st
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
RES = OUT / "results"
KS = ("1", "2", "4", "8", "16")
FOUR = ("M3", "M5", "M8", "M9")


def R(name):
    with open(RES / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f2(v, n=2):
    try:
        return f"{float(v):.{n}f}"
    except (TypeError, ValueError):
        return str(v)


def per_seed(nm, m):
    rows = [r for r in R(nm) if r["model"] == m]
    out = ["| K | Seed 1 | Seed 2 | Seed 3 | Mean | Sample SD | Worst seed |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["K"] == "all":
            out.append(f"| All 15 | | | | **{f2(r['mean'])}** | avg per-K **{f2(r['sample_sd'])}** | {f2(r['worst_seed'])} |")
        else:
            out.append(f"| {r['K']} | {f2(r['seed1'])} | {f2(r['seed2'])} | {f2(r['seed3'])} | **{f2(r['mean'])}** | "
                       f"{f2(r['sample_sd'])} | {f2(r['worst_seed'])} |")
    return "\n".join(out)


def compare(nm):
    rows = R(nm)
    worst = {r["model"]: r for r in R("stability_comparison.csv")}
    out = ["| Model | K=1 | K=2 | K=4 | K=8 | K=16 | Mean (15 runs) | Avg per-K SD | Worst run |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in FOUR:
        v = {r["K"]: r for r in rows if r["model"] == m}
        out.append(f"| {m} | " + " | ".join(f"{f2(v[k]['mean'])} ± {f2(v[k]['sample_sd'])}" for k in KS) +
                   f" | **{f2(v['all']['mean'])}** | {f2(v['all']['sample_sd'])} | {f2(v['all']['worst_seed'])} |")
    return "\n".join(out)


def pcr(m):
    out = ["| K | Glioma | Meningioma | Pituitary | Normal |", "|---|---:|---:|---:|---:|"]
    for r in R("per_class_recall_comparison.csv"):
        if r["model"] == m:
            out.append(f"| {r['K']} | {f2(r['recall_mean_glioma_tumor'])} | {f2(r['recall_mean_meningioma_tumor'])} | "
                       f"{f2(r['recall_mean_pituitary_tumor'])} | {f2(r['recall_mean_normal_brain'])} |")
    return "\n".join(out)


def pcr_all():
    rows = R("per_class_recall_comparison.csv")
    out = ["| K | Class | M3 | M5 | M8 | M9 |", "|---|---|---:|---:|---:|---:|"]
    for k in KS:
        for c, key in (("glioma", "glioma_tumor"), ("meningioma", "meningioma_tumor"), ("pituitary", "pituitary_tumor"),
                       ("normal", "normal_brain")):
            vals = {r["model"]: r[f"recall_mean_{key}"] for r in rows if r["K"] == k}
            out.append(f"| {k} | {c} | " + " | ".join(f2(vals[m]) for m in FOUR) + " |")
    return "\n".join(out)


def matched(filter_=None):
    out = ["| Contrast | Metric | n | Mean Δ (pp) | Median Δ | Win / tie / loss | ΔK1 | ΔK2 | ΔK4 | ΔK8 | ΔK16 |",
           "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for r in R("matched_run_summary.csv"):
        if filter_ and r["contrast"] not in filter_:
            continue
        out.append(f"| {r['contrast']} | {r['metric']} | {r['n_pairs']} | {f2(r['mean_diff_pp'])} | {f2(r['median_diff_pp'])} | "
                   f"{r['wins']}/{r['ties']}/{r['losses']} | " + " | ".join(f2(r[f'mean_diff_K{k}']) for k in KS) + " |")
    return "\n".join(out)


def gl(models=("M8", "M9")):
    g = {(r["model"], r["K"], r["path"]): r for r in R("global_local_accuracy.csv")}
    out = ["| Model | K | Global | VGAP | Combined (primary) |", "|---|---:|---:|---:|---:|"]
    for m in models:
        for k in KS:
            out.append(f"| {m} | {k} | " + " | ".join(f"{f2(g[(m, k, p)]['mean'])} ± {f2(g[(m, k, p)]['sample_sd'])}"
                                                      for p in ("global", "vgap", "combined")) + " |")
        ov = {p: st.mean(float(g[(m, k, p)]["mean"]) for k in KS) for p in ("global", "vgap", "combined")}
        out.append(f"| {m} | all | {ov['global']:.2f} | {ov['vgap']:.2f} | {ov['combined']:.2f} |")
    return "\n".join(out)


def margins(models):
    mr = R("logit_margin_comparison.csv")

    def a(m, k, path, f):
        x = [float(r[f]) for r in mr if r["model"] == m and r["K"] == k and r["path"].startswith(path)]
        return f"{st.mean(x):.2f}" if x else "NA"
    out = ["| Model | K | Global median margin | Grounded / VGAP median margin | Combined median margin | Global inter-class SD | "
           "Grounded / VGAP inter-class SD | Combined inter-class SD |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in models:
        for k in KS:
            if m in ("M8", "M9"):
                out.append(f"| {m} | {k} | {a(m, k, 'global', 'median_top1_minus_top2')} | {a(m, k, 'vgap', 'median_top1_minus_top2')} | "
                           f"{a(m, k, 'combined', 'median_top1_minus_top2')} | {a(m, k, 'global', 'mean_interclass_sd')} | "
                           f"{a(m, k, 'vgap', 'mean_interclass_sd')} | {a(m, k, 'combined', 'mean_interclass_sd')} |")
            else:
                out.append(f"| {m} | {k} | NA | {a(m, k, 'primary', 'median_top1_minus_top2')} | — | NA | "
                           f"{a(m, k, 'primary', 'mean_interclass_sd')} | — |")
    return "\n".join(out)


def comp(models=("M8", "M9")):
    out = ["| Model | K | G✓V✓ | G✓V✗ | G✗V✓ | G✗V✗ | G✓F✓ | G✓F✗ | G✗F✓ | G✗F✗ | G✗V✗F✓ | R_keep pooled | R_keep mean-of-runs | "
           "R_repair pooled | R_repair mean-of-runs | Net gain G (pp) |", "|---|---:|" + "---:|" * 14]
    for r in R("complementarity_comparison.csv"):
        if r["model"] in models:
            out.append(f"| {r['model']} | {r['K']} | " + " | ".join(f2(r[c], 1) for c in (
                "both_GV_correct", "G_correct_V_wrong", "G_wrong_V_correct", "both_GV_wrong", "G_correct_F_correct",
                "G_correct_F_wrong", "G_wrong_F_correct", "G_wrong_F_wrong", "GV_both_wrong_F_correct")) + " | " +
                " | ".join(f2(r[c], 3) for c in ("R_keep_pooled", "R_keep_mean_of_runs", "R_repair_pooled",
                                                 "R_repair_mean_of_runs")) + f" | {f2(r['net_gain_pp_mean'])} |")
    return "\n".join(out)


def class_comp(m):
    out = ["| K | Class | Global recall | VGAP recall | Combined recall | R_keep (pooled) | R_repair (pooled) |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for r in R("class_complementarity_comparison.csv"):
        if r["model"] == m:
            out.append(f"| {r['K']} | {r['class']} | {f2(r['recall_global'])} | {f2(r['recall_vgap'])} | {f2(r['recall_combined'])} | "
                       f"{f2(r['R_keep_pooled'], 3)} | {f2(r['R_repair_pooled'], 3)} |")
    return "\n".join(out)


def params():
    out = ["| Model | Runs | Trainable parameters | Image presentations | Optimizer updates | Training (min) | "
           "Evaluation (s) | Peak train GPU (MiB) | Role |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in R("parameter_runtime_comparison.csv"):
        out.append(f"| {r['model']} | {r['n_runs']} | {int(r['trainable_parameters']):,} | {r['image_presentations_total']} | "
                   f"{r['optimizer_updates_total']} | {r['training_minutes_total']} | {r['evaluation_seconds_total']} | "
                   f"{r['peak_train_gpu_mib']} | {r['milestone_role']} |")
    return "\n".join(out)


def stab(models=None):
    out = ["| Model | Runs | Mean Acc | Mean Macro-F1 | Mean Bal. Acc | Avg per-K SD (Acc) | Worst run (Acc) | "
           "ΔK1→2 | ΔK2→4 | ΔK4→8 | ΔK8→16 | Monotone |", "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|"]
    for r in R("stability_comparison.csv"):
        if models and r["model"] not in models:
            continue
        out.append(f"| {r['model']} | {r['n_runs']} | {f2(r['mean_accuracy'])} | {f2(r['mean_macro_f1'])} | "
                   f"{f2(r['mean_balanced_accuracy'])} | {f2(r['avg_per_K_sd_accuracy'])}"
                   f"{' (' + r['n_K_with_sd'] + ' K)' if r['n_K_with_sd'] != '5' else ''} | {r['worst_run']} ({f2(r['worst_run_accuracy'])}) | "
                   + " | ".join(f2(r[c]) for c in ("dK1_K2", "dK2_K4", "dK4_K8", "dK8_K16")) + f" | {r['monotone_accuracy']} |")
    return "\n".join(out)


def ident():
    rows = R("m8_m9_global_logit_identity.csv")
    out = ["| K | Seed | Same image order | Same image tensor hash | Global logits exactly equal | Max abs diff | "
           "Global preds equal | VGAP pred differences | Combined pred differences |", "|---:|---:|---|---|---|---:|---|---:|---:|"]
    for r in rows:
        out.append(f"| {r['K']} | {r['seed']} | {r['same_image_order_by_file_sha256']} | {r['same_image_tensor_sha256']} | "
                   f"{r['global_logits_exactly_equal']} | {r['max_abs_global_logit_difference']} | {r['global_predictions_equal']} | "
                   f"{r['vgap_prediction_differences']} | {r['combined_prediction_differences']} |")
    return "\n".join(out)


def ref():
    rep = json.loads((RES / "consolidation_report.json").read_text(encoding="utf-8"))["reference_verification"]
    out = ["| Model | K1 | K2 | K4 | K8 | K16 | Mean | Avg seed SD | All match? |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for m in FOUR:
        it = rep[m]
        cells = [f"{it[k]['stored']:.2f} (ref {it[k]['reference']:.2f})" for k in ("K1", "K2", "K4", "K8", "K16", "mean", "avg_seed_sd")]
        out.append(f"| {m} | " + " | ".join(cells) + f" | {'yes' if all(v['match_at_2dp'] for v in it.values()) else 'NO'} |")
    return "\n".join(out)


TABLES = {
    **{f"ACC_{m}": (lambda m=m: per_seed("accuracy_comparison.csv", m)) for m in FOUR},
    **{f"F1_{m}": (lambda m=m: per_seed("macro_f1_comparison.csv", m)) for m in FOUR},
    **{f"BA_{m}": (lambda m=m: per_seed("balanced_accuracy_comparison.csv", m)) for m in FOUR},
    **{f"PCR_{m}": (lambda m=m: pcr(m)) for m in FOUR},
    **{f"CLASSCOMP_{m}": (lambda m=m: class_comp(m)) for m in ("M8", "M9")},
    "PCR_ALL": pcr_all,
    "CMP_ACC": lambda: compare("accuracy_comparison.csv"),
    "CMP_F1": lambda: compare("macro_f1_comparison.csv"),
    "CMP_BA": lambda: compare("balanced_accuracy_comparison.csv"),
    "MATCHED": matched,
    "MATCHED_ACC": lambda: "\n".join(l for i, l in enumerate(matched().split("\n")) if i < 2 or "| accuracy |" in l),
    "MATCHED_M9M8": lambda: matched({"M9-M8"}),
    "MATCHED_M5M3": lambda: matched({"M5-M3"}),
    "MATCHED_M8M3": lambda: matched({"M8-M3", "M8-M5"}),
    "GL": gl, "GL_M8": lambda: gl(("M8",)), "GL_M9": lambda: gl(("M9",)),
    "MARGINS_ALL": lambda: margins(FOUR), "MARGINS_M3": lambda: margins(("M3",)), "MARGINS_M5": lambda: margins(("M5",)),
    "MARGINS_M8": lambda: margins(("M8",)), "MARGINS_M9": lambda: margins(("M9",)), "MARGINS_M8M9": lambda: margins(("M8", "M9")),
    "COMP": comp, "COMP_M8": lambda: comp(("M8",)), "COMP_M9": lambda: comp(("M9",)),
    "PARAMS": params, "STAB_ALL": stab, "STAB_FOUR": lambda: stab(FOUR),
    "IDENT": ident, "REF": ref,
}

PAT = re.compile(r"(<!-- BEGIN:([A-Z0-9_]+) -->)(.*?)(<!-- END:\2 -->)", re.S)


def main():
    changed = []
    for md in sorted(OUT.glob("*.md")):
        text = md.read_text(encoding="utf-8")

        def sub(mo):
            name = mo.group(2)
            if name not in TABLES:
                raise KeyError(f"{md.name}: unknown table {name}")
            return f"{mo.group(1)}\n{TABLES[name]()}\n{mo.group(4)}"
        new = PAT.sub(sub, text)
        if new != text:
            md.write_text(new, encoding="utf-8")
            changed.append(md.name)
    print("updated:", changed)


if __name__ == "__main__":
    main()
