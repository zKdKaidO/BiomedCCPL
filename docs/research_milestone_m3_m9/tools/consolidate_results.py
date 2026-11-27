"""Consolidate stored M0-M9 BTMRI results for the M3-M9 research milestone.

CPU-only. Reads saved CSV metrics and saved prediction JSON files. It never constructs, loads or executes a
model, never touches checkpoints, and never accesses TEST data. Run with any Python that has numpy, matplotlib
and openpyxl:

    python docs/research_milestone_m3_m9/tools/consolidate_results.py

Outputs go to docs/research_milestone_m3_m9/results/ and docs/research_milestone_m3_m9/figures/.
"""
import csv
import json
import math
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments"
OUT = ROOT / "docs" / "research_milestone_m3_m9"
RES = OUT / "results"
FIG = OUT / "figures"
KS = (1, 2, 4, 8, 16)
SEEDS = (1, 2, 3)
CLASSES = ("glioma tumor", "meningioma tumor", "pituitary tumor", "normal brain")
FOUR = ("M3", "M5", "M8", "M9")
REFERENCE = {  # values supplied in the milestone task; verified below, never forced
    "M3": (62.33, 68.90, 67.66, 78.63, 84.30, 72.36, 3.61),
    "M5": (62.90, 68.23, 66.52, 79.51, 83.21, 72.07, 4.20),
    "M8": (61.97, 66.27, 69.86, 77.40, 82.07, 71.51, 3.03),
    "M9": (62.21, 67.30, 72.42, 76.58, 79.63, 71.63, 5.27),
}

SRC = {
    "M0": EXP / "ccpl_parameter_efficient_v1/evaluation/ALL_RUN_METRICS.csv",
    "M1": EXP / "ccpl_parameter_efficient_v1/evaluation/ALL_RUN_METRICS.csv",
    "M2": EXP / "ccpl_parameter_efficient_v1/evaluation/ALL_RUN_METRICS.csv",
    "M3": EXP / "ccpl_parameter_efficient_v1/evaluation/ALL_RUN_METRICS.csv",
    "M4": EXP / "ccpl_progressive_grounding_v1/ALL_RUN_METRICS.csv",
    "M5": EXP / "ccpl_knowledge_guided_v1/ALL_RUN_METRICS.csv",
    "M6": EXP / "ccpl_discriminative_knowledge_v1/ALL_RUN_METRICS.csv",
    "M7": EXP / "ccpl_teacher_free_knowledge_v1/ALL_RUN_METRICS.csv",
    "M8": EXP / "ccpl_global_anchored_grounding_v1/ALL_RUN_METRICS.csv",
    "M9": EXP / "ccpl_class_balanced_learning_v1/ALL_RUN_METRICS.csv",
}
PC_SRC = {
    "M3": EXP / "ccpl_parameter_efficient_v1/evaluation/PER_CLASS_METRICS.csv",
    "M5": EXP / "ccpl_knowledge_guided_v1/PER_CLASS_METRICS.csv",
    "M8": EXP / "ccpl_global_anchored_grounding_v1/PER_CLASS_METRICS.csv",
    "M9": EXP / "ccpl_class_balanced_learning_v1/PER_CLASS_METRICS.csv",
}
PRED = {
    "M3": EXP / "ccpl_parameter_efficient_v1/evaluation/predictions",
    "M5": EXP / "ccpl_knowledge_guided_v1/evaluation/predictions",
    "M7": EXP / "ccpl_teacher_free_knowledge_v1/evaluation/predictions",
    "M8": EXP / "ccpl_global_anchored_grounding_v1/predictions",
    "M9": EXP / "ccpl_class_balanced_learning_v1/predictions",
}
NA = "NA"


def rel(p):
    return Path(p).relative_to(ROOT).as_posix()


def rows(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def sd(xs):
    return st.stdev(xs) if len(xs) > 1 else None


def r2(x, n=2):
    return NA if x is None else round(x, n)


def write_csv(name, header, data):
    RES.mkdir(parents=True, exist_ok=True)
    with open(RES / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in data:
            w.writerow([NA if v is None else v for v in r])


# ----------------------------------------------------------------------------------------------- run metrics
def load_runs():
    out = {}  # (model, K, seed) -> dict
    for m, p in SRC.items():
        for r in rows(p):
            if m in ("M0", "M1", "M2", "M3"):
                if r["variant"] != m:
                    continue
                acc, f1, ba = r["accuracy_pct"], r["macro_f1_pct"], r["balanced_accuracy_pct"]
                extra = {"train_s": fnum(r["training_seconds"]), "peak_mib": fnum(r["peak_cuda_allocated_mib"]),
                         "eval_s": fnum(r["evaluation_seconds"]), "params": int(r["trainable_params"]),
                         "steps": int(r["optimizer_steps"]), "source_note": r["source"],
                         "ckpt": r["checkpoint_sha256"]}
            elif m in ("M8", "M9"):
                acc, f1, ba = r["combined_accuracy"], r["combined_macro_f1"], r["combined_balanced_accuracy"]
                extra = {"g_acc": fnum(r["global_accuracy"]), "v_acc": fnum(r["vgap_accuracy"]),
                         "g_f1": fnum(r["global_macro_f1"]), "v_f1": fnum(r["vgap_macro_f1"]),
                         "g_ba": fnum(r["global_balanced_accuracy"]), "v_ba": fnum(r["vgap_balanced_accuracy"]),
                         "ckpt": r["checkpoint_sha256"]}
            else:
                acc, f1, ba = r["accuracy"], r["macro_f1"], r["balanced_accuracy"]
                extra = {"train_s": fnum(r.get("training_seconds")), "eval_s": fnum(r.get("evaluation_seconds")),
                         "peak_mib": fnum(r.get("peak_gpu_mib_training")), "params": int(r["trainable_parameters"]),
                         "steps": int(r["optimizer_steps"]), "ckpt": r["checkpoint_sha256"],
                         "final5_ce": fnum(r.get("final5_epoch_train_ce"))}
            out[(m, int(r["K"]), int(r["seed"]))] = {"acc": float(acc), "f1": float(f1), "ba": float(ba),
                                                     "source": rel(p), **extra}
    for m, fn in (("M8", "ccpl_global_anchored_grounding_v1"), ("M9", "ccpl_class_balanced_learning_v1")):
        for r in rows(EXP / fn / "PARAMETER_RUNTIME.csv"):
            d = out[(m, int(r["K"]), int(r["seed"]))]
            d.update({"train_s": fnum(r["training_seconds"]), "eval_s": fnum(r["evaluation_seconds"]),
                      "peak_mib": fnum(r["peak_train_gpu_allocated_mib"]),
                      "params": int(r["total_unique_adapted_params"])})
            if m == "M8":
                d.update({"steps": int(r["total_steps_executed"]), "updates": int(r["total_steps_executed"]),
                          "presentations": int(r["total_steps_executed"])})
            else:
                d.update({"steps": int(r["total_updates"]), "updates": int(r["total_updates"]),
                          "presentations": int(r["total_presentations"]),
                          "stage2_updates": int(r["stage2_updates"]), "stage2_presentations": int(r["stage2_presentations"])})
    for m in ("M3", "M5"):
        for (mm, k, s), d in out.items():
            if mm == m:
                d.setdefault("updates", d["steps"])
                d.setdefault("presentations", d["steps"])
    m3rt = {r["run_id"]: r for r in rows(EXP / "ccpl_parameter_efficient_v1/evaluation/RUNTIME_PER_RUN.csv")}
    for (m, k, s), d in out.items():
        if m in ("M1", "M2", "M3"):
            rt = m3rt.get(f"BTMRI.K{k}.seed{s}.{m}")
            if rt:
                d["eval_s"] = fnum(rt["validation_inference_seconds"]) or d.get("eval_s")
    return out


def per_k(runs, m, key):
    res = {}
    for k in KS:
        xs = [runs[(m, k, s)][key] for s in SEEDS if (m, k, s) in runs and runs[(m, k, s)].get(key) is not None]
        res[k] = xs
    return res


def stability(runs, m, key):
    pk = per_k(runs, m, key)
    means = {k: (st.mean(v) if v else None) for k, v in pk.items()}
    sds = {k: sd(v) for k, v in pk.items()}
    allv = [x for v in pk.values() for x in v]
    sdv = [v for v in sds.values() if v is not None]
    worst = min(((runs[(m, k, s)][key], f"BTMRI.K{k}.seed{s}.{m}") for k in KS for s in SEEDS if (m, k, s) in runs),
                default=(None, NA))
    mk = [means[k] for k in KS if means[k] is not None]
    mono = all(b > a for a, b in zip(mk, mk[1:])) if len(mk) == 5 else None
    return {"per_k": pk, "means": means, "sds": sds, "overall": st.mean(allv) if allv else None, "n": len(allv),
            "avg_sd": st.mean(sdv) if len(sdv) == 5 else (st.mean(sdv) if sdv else None), "n_sd": len(sdv),
            "worst": worst, "monotone": mono,
            "deltas": [(b - a) if (a is not None and b is not None) else None for a, b in
                       zip([means[k] for k in KS], [means[k] for k in KS][1:])]}


# ----------------------------------------------------------------------------------------------- predictions
def load_pred(m, k, s, suffix=""):
    p = PRED[m] / f"BTMRI.K{k}.seed{s}.{m}{suffix}.json"
    if not p.is_file():
        return None, p
    with open(p, encoding="utf-8") as f:
        return json.load(f), p


def margin_stats(logit_rows):
    L = np.asarray(logit_rows, dtype=np.float64)
    srt = np.sort(L, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    return float(np.median(margin)), float(np.mean(L.std(axis=1))), float(np.mean(margin < 0.5))


def complementarity(d):
    P = d["predictions"]
    y = np.array([p["label"] for p in P])
    g = np.array([p["global_pred"] for p in P])
    v = np.array([p["vgap_pred"] for p in P])
    f = np.array([p["combined_pred"] for p in P])
    G, V, F = g == y, v == y, f == y
    c = {
        "n": len(y), "both_GV_correct": int((G & V).sum()), "both_GV_wrong": int((~G & ~V).sum()),
        "G_correct_V_wrong": int((G & ~V).sum()), "G_wrong_V_correct": int((~G & V).sum()),
        "G_correct_F_correct": int((G & F).sum()), "G_correct_F_wrong": int((G & ~F).sum()),
        "G_wrong_F_correct": int((~G & F).sum()), "G_wrong_F_wrong": int((~G & ~F).sum()),
        "GV_wrong_F_correct": int((~G & ~V & F).sum()),
        "acc_G": float(G.mean() * 100), "acc_V": float(V.mean() * 100), "acc_F": float(F.mean() * 100),
        "per_class": {},
    }
    for ci in range(4):
        mk = y == ci
        c["per_class"][ci] = {"n": int(mk.sum()), "G_correct": int((G & mk).sum()),
                              "G_correct_F_correct": int((G & F & mk).sum()),
                              "G_wrong": int((~G & mk).sum()), "G_wrong_F_correct": int((~G & F & mk).sum()),
                              "acc_G": float(G[mk].mean() * 100), "acc_V": float(V[mk].mean() * 100),
                              "acc_F": float(F[mk].mean() * 100)}
    return c


def main():
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    discrepancies = []
    report = {"reference_verification": {}, "checks": {}}

    # ------------------------------------------------------------------ per-metric comparison CSVs (4 models)
    metric_names = {"acc": "accuracy", "f1": "macro_f1", "ba": "balanced_accuracy"}
    stab = {(m, key): stability(runs, m, key) for m in ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9")
            for key in metric_names}
    for key, nm in metric_names.items():
        data = []
        for m in FOUR:
            S = stab[(m, key)]
            for k in KS:
                vals = [runs[(m, k, s)][key] if (m, k, s) in runs else None for s in SEEDS]
                pres = [v for v in vals if v is not None]
                data.append([m, k] + [r2(v) for v in vals] + [r2(S["means"][k]), r2(S["sds"][k]),
                                                              r2(min(pres) if pres else None), len(pres)])
            data.append([m, "all"] + [NA] * 3 + [r2(S["overall"]), r2(S["avg_sd"]), r2(S["worst"][0]), S["n"]])
        write_csv(f"{nm}_comparison.csv",
                  ["model", "K", "seed1", "seed2", "seed3", "mean", "sample_sd", "worst_seed", "n_seeds"], data)

    # reference verification
    for m in FOUR:
        S = stab[(m, "acc")]
        mine = [S["means"][k] for k in KS] + [S["overall"], S["avg_sd"]]
        ref = REFERENCE[m]
        items = {}
        for lab, a, b in zip(["K1", "K2", "K4", "K8", "K16", "mean", "avg_seed_sd"], mine, ref):
            ok = abs(round(a, 2) - b) <= 0.005 + 1e-9
            items[lab] = {"stored": round(a, 4), "reference": b, "match_at_2dp": ok}
            if not ok:
                discrepancies.append(f"{m} {lab}: stored {a:.4f} vs reference {b}")
        report["reference_verification"][m] = items

    # stability (all models, for history)
    sdata = []
    for m in ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"):
        A, F1, B = stab[(m, "acc")], stab[(m, "f1")], stab[(m, "ba")]
        sdata.append([m, A["n"], r2(A["overall"]), r2(F1["overall"]), r2(B["overall"]), r2(A["avg_sd"]), A["n_sd"],
                      r2(F1["avg_sd"]), r2(B["avg_sd"]), A["worst"][1], r2(A["worst"][0])] +
                     [r2(x) for x in A["deltas"]] + [A["monotone"] if A["monotone"] is not None else NA,
                                                     "selected" if m in FOUR else "history only"])
    write_csv("stability_comparison.csv",
              ["model", "n_runs", "mean_accuracy", "mean_macro_f1", "mean_balanced_accuracy", "avg_per_K_sd_accuracy",
               "n_K_with_sd", "avg_per_K_sd_macro_f1", "avg_per_K_sd_balanced_accuracy", "worst_run",
               "worst_run_accuracy", "dK1_K2", "dK2_K4", "dK4_K8", "dK8_K16", "monotone_accuracy", "milestone_role"],
              sdata)

    # ------------------------------------------------------------------ per-class recall
    pcr = {}
    for m, p in PC_SRC.items():
        for r in rows(p):
            if m == "M3" and r["variant"] != "M3":
                continue
            if m in ("M8", "M9") and r["path"] != "combined":
                continue
            pcr.setdefault((m, int(r["K"])), {}).setdefault(r["class_name"], []).append(float(r["recall"]) * 100)
    pdata = []
    for m in FOUR:
        for k in KS:
            d = pcr[(m, k)]
            pdata.append([m, k] + [r2(st.mean(d[c])) for c in CLASSES] + [r2(sd(d[c])) for c in CLASSES] +
                         [len(d[CLASSES[0]])])
    write_csv("per_class_recall_comparison.csv",
              ["model", "K"] + [f"recall_mean_{c.replace(' ', '_')}" for c in CLASSES] +
              [f"recall_sd_{c.replace(' ', '_')}" for c in CLASSES] + ["n_seeds"], pdata)

    # ------------------------------------------------------------------ matched comparison
    pairs = [("M5", "M3"), ("M8", "M3"), ("M9", "M3"), ("M8", "M5"), ("M9", "M5"), ("M9", "M8")]
    mdata = []
    summary = []
    for a, b in pairs:
        for key, nm in metric_names.items():
            diffs = []
            for k in KS:
                for s in SEEDS:
                    if (a, k, s) in runs and (b, k, s) in runs:
                        dlt = runs[(a, k, s)][key] - runs[(b, k, s)][key]
                        diffs.append(dlt)
                        mdata.append([f"{a}-{b}", nm, k, s, r2(runs[(a, k, s)][key], 4), r2(runs[(b, k, s)][key], 4),
                                      r2(dlt, 4)])
            w = sum(1 for x in diffs if x > 1e-9)
            l_ = sum(1 for x in diffs if x < -1e-9)
            summary.append([f"{a}-{b}", nm, len(diffs), r2(st.mean(diffs), 3), r2(st.median(diffs), 3),
                            r2(sd(diffs), 3), w, len(diffs) - w - l_, l_, r2(min(diffs), 3), r2(max(diffs), 3)] +
                           [r2(st.mean([runs[(a, k, s)][key] - runs[(b, k, s)][key] for s in SEEDS]), 3) for k in KS])
    write_csv("matched_run_comparison.csv",
              ["contrast", "metric", "K", "seed", "value_first", "value_second", "difference_pp"], mdata)
    write_csv("matched_run_summary.csv",
              ["contrast", "metric", "n_pairs", "mean_diff_pp", "median_diff_pp", "sd_diff_pp", "wins", "ties",
               "losses", "min_diff_pp", "max_diff_pp", "mean_diff_K1", "mean_diff_K2", "mean_diff_K4", "mean_diff_K8",
               "mean_diff_K16"], summary)

    # ------------------------------------------------------------------ predictions: margins, complementarity, global identity
    margins = []
    comp = {}
    ident = []
    for m in ("M3", "M5", "M7", "M8", "M9"):
        for k in KS:
            for s in SEEDS:
                d, p = load_pred(m, k, s)
                if d is None:
                    continue
                if d["evaluation_manifest_sha256"] != "f0ebfa81ab182dc619aa280c519a7f988eb72ca06d56047bd72b9d2c07655be6":
                    discrepancies.append(f"{p}: unexpected evaluation manifest")
                if d.get("test_access") not in (False, None):
                    discrepancies.append(f"{p}: test_access flag")
                P = d["predictions"]
                if m in ("M8", "M9"):
                    for path in ("global", "vgap", "combined"):
                        med, isd, lt = margin_stats([q[f"{path}_logits"] for q in P])
                        margins.append([m, k, s, path, r2(med, 4), r2(isd, 4), r2(lt, 4), rel(p)])
                    comp[(m, k, s)] = complementarity(d)
                    acc_chk = comp[(m, k, s)]["acc_F"] - runs[(m, k, s)]["acc"]
                    if abs(acc_chk) > 1e-6:
                        discrepancies.append(f"{m} K{k} s{s}: combined accuracy from predictions differs by {acc_chk}")
                else:
                    med, isd, lt = margin_stats([q["logits"] for q in P])
                    margins.append([m, k, s, "primary (grounded)" if m != "M7" else "primary (grounded)",
                                    r2(med, 4), r2(isd, 4), r2(lt, 4), rel(p)])
                    acc = float(np.mean([q["prediction"] == q["label"] for q in P]) * 100)
                    if (m, k, s) in runs:
                        report["checks"].setdefault("prediction_accuracy_rechecked_runs", 0)
                        report["checks"]["prediction_accuracy_rechecked_runs"] += 1
                        if abs(acc - runs[(m, k, s)]["acc"]) > 1e-6:
                            discrepancies.append(f"{m} K{k} s{s}: accuracy from predictions {acc} vs CSV")
                    if m == "M7":
                        du, pu = load_pred(m, k, s, ".ungrounded_diagnostic")
                        if du is not None:
                            med, isd, lt = margin_stats([q["logits"] for q in du["predictions"]])
                            margins.append([m, k, s, "ungrounded diagnostic", r2(med, 4), r2(isd, 4), r2(lt, 4), rel(pu)])
    for k in KS:
        for s in SEEDS:
            d8, _ = load_pred("M8", k, s)
            d9, _ = load_pred("M9", k, s)
            ids_eq = [a["file_sha256"] for a in d8["predictions"]] == [b["file_sha256"] for b in d9["predictions"]]
            gl_eq = all(a["global_logits"] == b["global_logits"] for a, b in zip(d8["predictions"], d9["predictions"]))
            maxabs = max(max(abs(x - y) for x, y in zip(a["global_logits"], b["global_logits"]))
                         for a, b in zip(d8["predictions"], d9["predictions"]))
            gp_eq = all(a["global_pred"] == b["global_pred"] for a, b in zip(d8["predictions"], d9["predictions"]))
            vp_diff = sum(a["vgap_pred"] != b["vgap_pred"] for a, b in zip(d8["predictions"], d9["predictions"]))
            fp_diff = sum(a["combined_pred"] != b["combined_pred"] for a, b in zip(d8["predictions"], d9["predictions"]))
            img_eq = d8.get("image_tensor_sha256") == d9.get("image_tensor_sha256")
            ident.append([k, s, ids_eq, img_eq, gl_eq, maxabs, gp_eq, vp_diff, fp_diff])
    write_csv("m8_m9_global_logit_identity.csv",
              ["K", "seed", "same_image_order_by_file_sha256", "same_image_tensor_sha256",
               "global_logits_exactly_equal", "max_abs_global_logit_difference", "global_predictions_equal",
               "vgap_prediction_differences", "combined_prediction_differences"], ident)
    report["checks"]["m8_m9_global_logits_identical_all_15"] = all(r[4] for r in ident)
    write_csv("logit_margin_comparison.csv",
              ["model", "K", "seed", "path", "median_top1_minus_top2", "mean_interclass_sd", "frac_margin_lt_0.5",
               "source"], margins)

    cdata = []
    cls_data = []
    for m in ("M8", "M9"):
        for k in list(KS) + ["all"]:
            keys = [(m, k, s) for s in SEEDS] if k != "all" else [(m, kk, s) for kk in KS for s in SEEDS]
            C = [comp[x] for x in keys]
            tot = lambda f: sum(c[f] for c in C)  # noqa: E731
            pooled_keep = tot("G_correct_F_correct") / tot("both_GV_correct") if False else \
                tot("G_correct_F_correct") / (tot("G_correct_F_correct") + tot("G_correct_F_wrong"))
            pooled_rep = tot("G_wrong_F_correct") / (tot("G_wrong_F_correct") + tot("G_wrong_F_wrong"))
            per_keep = st.mean(c["G_correct_F_correct"] / (c["G_correct_F_correct"] + c["G_correct_F_wrong"]) for c in C)
            per_rep = st.mean(c["G_wrong_F_correct"] / (c["G_wrong_F_correct"] + c["G_wrong_F_wrong"]) for c in C)
            gain = st.mean(c["acc_F"] - c["acc_G"] for c in C)
            cdata.append([m, k, len(C)] + [r2(st.mean(c[f] for c in C), 1) for f in
                                           ("both_GV_correct", "G_correct_V_wrong", "G_wrong_V_correct", "both_GV_wrong",
                                            "G_correct_F_correct", "G_correct_F_wrong", "G_wrong_F_correct",
                                            "G_wrong_F_wrong", "GV_wrong_F_correct")] +
                         [r2(pooled_keep, 4), r2(per_keep, 4), r2(pooled_rep, 4), r2(per_rep, 4), r2(gain, 3),
                          r2(st.mean(c["acc_G"] for c in C)), r2(st.mean(c["acc_V"] for c in C)),
                          r2(st.mean(c["acc_F"] for c in C))])
            if k != "all":
                for ci, cn in enumerate(CLASSES):
                    pc = [c["per_class"][ci] for c in C]
                    gk = sum(x["G_correct"] for x in pc)
                    gw = sum(x["G_wrong"] for x in pc)
                    cls_data.append([m, k, cn, r2(st.mean(x["acc_G"] for x in pc)), r2(st.mean(x["acc_V"] for x in pc)),
                                     r2(st.mean(x["acc_F"] for x in pc)),
                                     r2(sum(x["G_correct_F_correct"] for x in pc) / gk if gk else None, 4),
                                     r2(sum(x["G_wrong_F_correct"] for x in pc) / gw if gw else None, 4)])
    write_csv("complementarity_comparison.csv",
              ["model", "K", "n_runs", "both_GV_correct", "G_correct_V_wrong", "G_wrong_V_correct", "both_GV_wrong",
               "G_correct_F_correct", "G_correct_F_wrong", "G_wrong_F_correct", "G_wrong_F_wrong",
               "GV_both_wrong_F_correct", "R_keep_pooled", "R_keep_mean_of_runs", "R_repair_pooled",
               "R_repair_mean_of_runs", "net_gain_pp_mean", "acc_global_mean", "acc_vgap_mean", "acc_combined_mean"],
              cdata)
    write_csv("class_complementarity_comparison.csv",
              ["model", "K", "class", "recall_global", "recall_vgap", "recall_combined", "R_keep_pooled",
               "R_repair_pooled"], cls_data)

    # global-local accuracy table
    gl = []
    for m in ("M8", "M9"):
        for k in KS:
            for path, key in (("global", "g_acc"), ("vgap", "v_acc"), ("combined", "acc")):
                xs = [runs[(m, k, s)][key] for s in SEEDS]
                gl.append([m, k, path] + [r2(x) for x in xs] + [r2(st.mean(xs)), r2(sd(xs))])
    write_csv("global_local_accuracy.csv", ["model", "K", "path", "seed1", "seed2", "seed3", "mean", "sample_sd"], gl)

    # ------------------------------------------------------------------ parameters and runtime
    prt = []
    for m in ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"):
        R = [runs[(m, k, s)] for k in KS for s in SEEDS if (m, k, s) in runs]
        params = sorted({r.get("params") for r in R if r.get("params")})
        ts = [r["train_s"] for r in R if r.get("train_s") is not None]
        es = [r["eval_s"] for r in R if r.get("eval_s") is not None]
        pk = [r["peak_mib"] for r in R if r.get("peak_mib") is not None]
        upd = [r.get("updates", r.get("steps")) for r in R if r.get("updates", r.get("steps")) is not None]
        prs = [r.get("presentations", r.get("steps")) for r in R if r.get("presentations", r.get("steps")) is not None]
        prt.append([m, len(R), "/".join(str(p) for p in params) or NA,
                    sum(prs) if len(prs) == len(R) else NA, sum(upd) if len(upd) == len(R) else NA,
                    r2(sum(ts) / 60, 2) if len(ts) == len(R) else NA, r2(sum(es), 1) if len(es) == len(R) else NA,
                    r2(max(pk), 1) if pk else NA,
                    "selected" if m in FOUR else "history only"])
    write_csv("parameter_runtime_comparison.csv",
              ["model", "n_runs", "trainable_parameters", "image_presentations_total", "optimizer_updates_total",
               "training_minutes_total", "evaluation_seconds_total", "peak_train_gpu_mib", "milestone_role"], prt)

    # raw results (all models)
    raw = []
    for (m, k, s), r in sorted(runs.items(), key=lambda x: (int(x[0][0][1:]), x[0][1], x[0][2])):
        raw.append([m, k, s, f"BTMRI.K{k}.seed{s}.{m}", r2(r["acc"], 4), r2(r["f1"], 4), r2(r["ba"], 4),
                    r2(r.get("g_acc"), 4), r2(r.get("v_acc"), 4), r.get("params", NA), r.get("updates", r.get("steps", NA)),
                    r.get("presentations", r.get("steps", NA)), r2(r.get("train_s"), 2), r2(r.get("eval_s"), 2),
                    r2(r.get("peak_mib"), 1), r.get("ckpt", NA), r["source"]])
    write_csv("raw_results_all_models.csv",
              ["model", "K", "seed", "run_id", "accuracy", "macro_f1", "balanced_accuracy", "global_accuracy",
               "vgap_accuracy", "trainable_parameters", "optimizer_updates", "image_presentations", "training_seconds",
               "evaluation_seconds", "peak_train_gpu_mib", "checkpoint_sha256", "source"], raw)

    # ------------------------------------------------------------------ figures
    colors = {"M3": "#2a78d6", "M5": "#eb6834", "M8": "#1baf7a", "M9": "#eda100"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                         "grid.color": "#e4e3df"})
    x = np.arange(len(KS))

    def line_fig(key, ylabel, fname, err=False):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        off = {"M3": -0.09, "M5": -0.03, "M8": 0.03, "M9": 0.09}
        for m in FOUR:
            S = stab[(m, key)]
            y = [S["means"][k] for k in KS]
            if err:
                ax.errorbar(x + off[m], y, yerr=[S["sds"][k] for k in KS], color=colors[m], lw=2, marker="o", ms=6,
                            capsize=3, label=m)
            else:
                ax.plot(x, y, color=colors[m], lw=2, marker="o", ms=6, label=m)
        ax.set_xticks(x, [f"K={k}" for k in KS])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", lw=0.6)
        ax.legend(frameon=False, ncol=4, loc="upper left")
        fig.tight_layout()
        fig.savefig(FIG / fname, dpi=150)
        plt.close(fig)

    line_fig("acc", "VAL accuracy (%), mean of 3 seeds", "accuracy_vs_k.png")
    line_fig("acc", "VAL accuracy (%), mean ± sample SD", "accuracy_sd_errorbars.png", err=True)
    line_fig("f1", "VAL macro-F1 (%), mean of 3 seeds", "macro_f1_vs_k.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.2
    for i, m in enumerate(FOUR):
        ax.bar(x + (i - 1.5) * w, [stab[(m, "acc")]["sds"][k] for k in KS], w * 0.92, color=colors[m], label=m)
    ax.set_xticks(x, [f"K={k}" for k in KS])
    ax.set_ylabel("Accuracy sample SD across seeds (pp)")
    ax.grid(axis="y", lw=0.6)
    ax.legend(frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(FIG / "per_k_seed_sd.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, c in zip(axes, CLASSES):
        for m in FOUR:
            ax.plot(x, [st.mean(pcr[(m, k)][c]) for k in KS], color=colors[m], lw=2, marker="o", ms=5, label=m)
        ax.set_title(c, fontsize=10)
        ax.set_xticks(x, [str(k) for k in KS])
        ax.set_xlabel("K")
        ax.grid(axis="y", lw=0.6)
    axes[0].set_ylabel("Recall (%), mean of 3 seeds")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "per_class_recall.png", dpi=150)
    plt.close(fig)

    pc = {"global": "#52514e", "vgap": "#6250d6", "combined": "#1baf7a"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, m in zip(axes, ("M8", "M9")):
        for path, key in (("global", "g_acc"), ("vgap", "v_acc"), ("combined", "acc")):
            ax.plot(x, [st.mean(runs[(m, k, s)][key] for s in SEEDS) for k in KS], color=pc[path], lw=2,
                    marker="o", ms=5, label=path.capitalize() if path != "vgap" else "VGAP")
        ax.set_title(m)
        ax.set_xticks(x, [f"K={k}" for k in KS])
        ax.grid(axis="y", lw=0.6)
    axes[0].set_ylabel("VAL accuracy (%), mean of 3 seeds")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "global_vgap_combined.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    cmap = {r[0] + str(r[1]): r for r in cdata}
    for ax, (col, title) in zip(axes, ((12, "Global preservation rate R_keep (pooled)"),
                                       (14, "Global error repair rate R_repair (pooled)"))):
        for i, m in enumerate(("M8", "M9")):
            ax.bar(x + (i - 0.5) * 0.36, [cmap[m + str(k)][col] for k in KS], 0.33, color=colors[m], label=m)
        ax.set_xticks(x, [f"K={k}" for k in KS])
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", lw=0.6)
        ax.set_ylim(0, max(ax.get_ylim()[1], 0.1) * 1.15)
        ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "preservation_repair.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    models = ["M0", "M1", "M2", "M3", "M5", "M8", "M9"]
    vals = [14782464, 7692288, 1788288, 1788288, 1788288, 1788288, 1788288]
    bc = ["#8a8984"] * 3 + [colors["M3"], colors["M5"], colors["M8"], colors["M9"]]
    ax.barh(models[::-1], [v / 1e6 for v in vals[::-1]], color=bc[::-1], height=0.6)
    for i, v in enumerate(vals[::-1]):
        ax.text(v / 1e6 + 0.15, i, f"{v / 1e6:.2f}M", va="center", fontsize=9, color="#0b0b0b")
    ax.set_xlabel("Trainable parameters (millions; frozen BiomedCLIP excluded)")
    ax.grid(axis="x", lw=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "trainable_parameters.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------ verification summary
    report["discrepancies"] = discrepancies
    report["m8_m9_global_identity"] = ident
    report["stability"] = {m: {"overall_acc": stab[(m, "acc")]["overall"], "avg_sd": stab[(m, "acc")]["avg_sd"],
                               "worst": stab[(m, "acc")]["worst"], "monotone": stab[(m, "acc")]["monotone"],
                               "means": stab[(m, "acc")]["means"]} for m in
                           ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9")}
    with open(RES / "consolidation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps({"discrepancies": discrepancies,
                      "global_identical": report["checks"]["m8_m9_global_logits_identical_all_15"]}, indent=1))


if __name__ == "__main__":
    main()
