"""Post-hoc analysis of the 15 M8 runs (reads only M8 outputs; no inference, no model construction).

Writes all compact CSV/JSON deliverables and SUMMARY.md. Failure-flag thresholds were fixed in
EXPERIMENT_PROTOCOL.md before any result was inspected.
"""
import csv
import json
import math
import statistics as stats
from collections import defaultdict
from datetime import datetime, timezone

import m8_common as M

PATHS = ("combined", "global", "vgap")
LATE_CE = 0.5 * math.log(4)
COLLAPSE_SHARE = 0.80
LOW_RECALL = 0.30
COMPRESS_MARGIN = 0.5
COMPRESS_STD_RATIO = 0.25


def wcsv(name, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with (M.EXP / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def sd(xs):
    return stats.stdev(xs) if len(xs) > 1 else float("nan")


def load():
    runs = []
    for k, s in M.queue_rows():
        rid = M.run_id(k, s)
        comp = M.read(M.RUNS / rid / "COMPLETE.json")
        ev = M.read(M.EVALS / f"{rid}.EVAL.json")
        pred = M.read(M.PRED / f"{rid}.json")
        recs = [json.loads(l) for l in (M.RUNS / rid / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        runs.append({"rid": rid, "K": k, "seed": s, "comp": comp, "ev": ev, "pred": pred, "recs": recs})
    return runs


def training_behavior(runs):
    rows = []
    for r in runs:
        by_ep = defaultdict(list)
        for x in r["recs"]:
            by_ep[x["epoch"]].append(x)
        for ep in sorted(by_ep):
            xs = by_ep[ep]
            stage = xs[0]["stage"]
            row = {"run_id": r["rid"], "K": r["K"], "seed": r["seed"], "epoch": ep, "stage": stage, "steps": len(xs),
                   "lr": xs[0]["lr"], "loss_total": stats.mean(x["loss_total"] for x in xs),
                   "objective_ce": stats.mean(x["loss_ce"] for x in xs), "sar": stats.mean(x["loss_sar"] for x in xs)}
            for tag in ("F", "G", "V"):
                if f"acc_{tag}" in xs[0]:
                    row[f"train_acc_{tag}"] = stats.mean(x[f"acc_{tag}"] for x in xs)
                    row[f"ce_{tag}_detached"] = stats.mean(x[f"ce_{tag}"] for x in xs)
                    row[f"margin_mean_{tag}"] = stats.mean(x[f"margin_{tag}"] for x in xs)
                    row[f"margin_median_{tag}"] = stats.median(x[f"margin_{tag}"] for x in xs)
                    row[f"interclass_std_{tag}"] = stats.mean(x[f"std_{tag}"] for x in xs)
            rows.append(row)
    fields = ["run_id", "K", "seed", "epoch", "stage", "steps", "lr", "loss_total", "objective_ce", "sar"]
    for tag in ("F", "G", "V"):
        fields += [f"train_acc_{tag}", f"ce_{tag}_detached", f"margin_mean_{tag}", f"margin_median_{tag}", f"interclass_std_{tag}"]
    rows = [{f: r.get(f, "") for f in fields} for r in rows]
    wcsv("TRAINING_BEHAVIOR.csv", rows, fields)
    return rows


def late_ce(run):
    xs = [x["loss_ce"] for x in run["recs"] if x["epoch"] > M.MAX_EPOCH - 5]
    return stats.mean(xs)


def complementarity(runs):
    run_rows, cls_rows = [], []
    for r in runs:
        P = r["pred"]["predictions"]
        def counts(sel):
            gc = [p["global_pred"] == p["label"] for p in sel]
            vc = [p["vgap_pred"] == p["label"] for p in sel]
            fc = [p["combined_pred"] == p["label"] for p in sel]
            n = len(sel)
            return {"n": n,
                    "GV_both_correct": sum(g and v for g, v in zip(gc, vc)),
                    "GV_global_correct_vgap_wrong": sum(g and not v for g, v in zip(gc, vc)),
                    "GV_global_wrong_vgap_correct": sum(v and not g for g, v in zip(gc, vc)),
                    "GV_both_wrong": sum(not g and not v for g, v in zip(gc, vc)),
                    "GF_global_correct_preserved": sum(g and f for g, f in zip(gc, fc)),
                    "GF_global_correct_lost": sum(g and not f for g, f in zip(gc, fc)),
                    "GF_global_wrong_repaired": sum(f and not g for g, f in zip(gc, fc)),
                    "GF_global_wrong_still_wrong": sum(not g and not f for g, f in zip(gc, fc)),
                    "GF_net_gain_images": sum(fc) - sum(gc),
                    "GF_net_gain_accuracy_pp": 100 * (sum(fc) - sum(gc)) / n,
                    "global_acc": 100 * sum(gc) / n, "vgap_acc": 100 * sum(vc) / n, "combined_acc": 100 * sum(fc) / n,
                    "oracle_GV_acc": 100 * sum(g or v for g, v in zip(gc, vc)) / n,
                    "combined_agrees_global": sum(p["combined_pred"] == p["global_pred"] for p in sel),
                    "combined_agrees_vgap": sum(p["combined_pred"] == p["vgap_pred"] for p in sel)}
        run_rows.append({"run_id": r["rid"], "K": r["K"], "seed": r["seed"], **counts(P)})
        for c, name in enumerate(M.CLASSNAMES):
            cls_rows.append({"run_id": r["rid"], "K": r["K"], "seed": r["seed"], "class_id": c, "class_name": name,
                             **counts([p for p in P if p["label"] == c])})
    keys = [k for k in run_rows[0] if k not in ("run_id", "K", "seed")]
    agg = []
    for k in M.KS:
        sub = [x for x in run_rows if x["K"] == k]
        agg.append({"run_id": f"MEAN_K{k}", "K": k, "seed": "mean", **{kk: stats.mean(x[kk] for x in sub) for kk in keys}})
    agg.append({"run_id": "MEAN_ALL", "K": "all", "seed": "mean", **{kk: stats.mean(x[kk] for x in run_rows) for kk in keys}})
    agg.append({"run_id": "SUM_ALL", "K": "all", "seed": "sum", **{kk: sum(x[kk] for x in run_rows) for kk in keys
                                                                  if not kk.endswith("acc") and not kk.endswith("_pp")}})
    wcsv("COMPLEMENTARITY_ANALYSIS.csv", run_rows + agg, ["run_id", "K", "seed"] + keys)
    wcsv("CLASS_LEVEL_COMPLEMENTARITY.csv", cls_rows)
    return run_rows, cls_rows


def margins_from_preds(P, key, label_key="label"):
    out = {}
    for subset, cond in (("all", lambda p: True), ("correct", lambda p: p[f"{key}_pred"] == p[label_key]),
                         ("incorrect", lambda p: p[f"{key}_pred"] != p[label_key])):
        ms = []
        for p in P:
            if cond(p):
                l = sorted(p[f"{key}_logits"], reverse=True)
                ms.append(l[0] - l[1])
        out[subset] = (stats.mean(ms) if ms else float("nan"), stats.median(ms) if ms else float("nan"), len(ms))
    return out


def main():
    runs = load()
    tb = training_behavior(runs)
    comp_rows, cls_rows = complementarity(runs)

    all_rows, pc_rows, gld_rows, lm_rows, pr_rows, flags = [], [], [], [], [], []
    for r in runs:
        ev, P = r["ev"]["paths"], r["pred"]["predictions"]
        row = {"run_id": r["rid"], "variant": "M8", "K": r["K"], "seed": r["seed"], "gamma": M.GAMMA, "alpha": M.ALPHA[r["K"]]}
        for path in PATHS:
            row[f"{path}_accuracy"] = ev[path]["accuracy"]
            row[f"{path}_macro_f1"] = ev[path]["macro_f1"]
            row[f"{path}_balanced_accuracy"] = ev[path]["balanced_accuracy"]
            row[f"{path}_val_ce"] = ev[path]["val_ce"]
        row["val_n"] = ev["combined"]["sample_count"]
        row["checkpoint_sha256"] = r["comp"]["checkpoint_sha256"]
        all_rows.append(row)
        last = [x for x in tb if x["run_id"] == r["rid"] and x["epoch"] == M.MAX_EPOCH][0]
        g = {"run_id": r["rid"], "K": r["K"], "seed": r["seed"]}
        for path in PATHS:
            e = ev[path]
            g.update({f"{path}_accuracy": e["accuracy"], f"{path}_macro_f1": e["macro_f1"],
                      f"{path}_balanced_accuracy": e["balanced_accuracy"], f"{path}_val_ce": e["val_ce"],
                      f"{path}_val_margin_median": e["margins"]["margin_median"],
                      f"{path}_val_interclass_std": e["margins"]["interclass_std_mean"],
                      f"{path}_pred_counts": "/".join(map(str, e["predicted_class_counts"]))})
        tag = {"combined": "F", "global": "G", "vgap": "V"}
        for path in PATHS:
            g[f"{path}_train_acc_final_epoch"] = last[f"train_acc_{tag[path]}"]
            g[f"{path}_train_ce_final_epoch"] = last[f"ce_{tag[path]}_detached"]
        g["sar_final_epoch"] = last["sar"]
        gld_rows.append(g)
        for path in PATHS:
            e = ev[path]
            for c in e["per_class"]:
                pc_rows.append({"run_id": r["rid"], "K": r["K"], "seed": r["seed"], "path": path, "class_id": c["class_id"],
                                "class_name": M.CLASSNAMES[c["class_id"]], "n": c["n"], "precision": c["precision"],
                                "recall": c["recall"], "f1": c["f1"],
                                "confusion_row": "/".join(map(str, e["confusion_matrix"][c["class_id"]]))})
            key = {"combined": "combined", "global": "global", "vgap": "vgap"}[path]
            mc = margins_from_preds(P, key)
            lm_rows.append({"run_id": r["rid"], "K": r["K"], "seed": r["seed"], "path": path, **e["margins"],
                            "margin_mean_correct": mc["correct"][0], "margin_median_correct": mc["correct"][1],
                            "margin_mean_incorrect": mc["incorrect"][0], "margin_median_incorrect": mc["incorrect"][1],
                            "val_ce": e["val_ce"]})
        # failure flags
        lce = late_ce(r)
        for path in PATHS:
            e = ev[path]
            share = max(e["predicted_class_counts"]) / sum(e["predicted_class_counts"])
            minrec = min(c["recall"] for c in e["per_class"])
            std_ratio = e["margins"]["interclass_std_mean"] / ev["global"]["margins"]["interclass_std_mean"]
            flags.append({"run_id": r["rid"], "K": r["K"], "seed": r["seed"], "path": path,
                          "late_training_objective_ce_last5": lce if path == "combined" else "",
                          "flag_high_late_training_ce": (lce > LATE_CE) if path == "combined" else "",
                          "max_predicted_class_share": share, "flag_single_class_collapse": share >= COLLAPSE_SHARE,
                          "min_class_recall": minrec,
                          "low_recall_classes": ";".join(M.CLASSNAMES[c["class_id"]] for c in e["per_class"] if c["recall"] < LOW_RECALL),
                          "flag_low_class_recall": minrec < LOW_RECALL,
                          "val_margin_median": e["margins"]["margin_median"],
                          "interclass_std_ratio_vs_global": std_ratio,
                          "flag_severe_logit_compression": (e["margins"]["margin_median"] < COMPRESS_MARGIN
                                                            or std_ratio < COMPRESS_STD_RATIO)})
        c = r["comp"]
        trans = [t for t in c["stage_transitions"] if t["to_stage"] == 2][0]
        st = M.steps(r["K"])
        pr_rows.append({"run_id": r["rid"], "K": r["K"], "seed": r["seed"], "stage1_trainable_params": 3072,
                        "stage2_trainable_params": trans["trainable_parameters"],
                        "total_unique_adapted_params": c["adaptable_parameters"], "additional_params_vs_M3_architecture": 0,
                        "stage1_steps_executed": st["stage1"], "stage2_steps_executed": st["stage2"],
                        "stage1_steps_reused": 0, "total_steps_executed": c["optimizer_steps"],
                        "resumed_from_epoch": c["resumed_from_epoch"],
                        "training_seconds": c["training_seconds_this_attempt"],
                        "seconds_per_step": c["training_seconds_this_attempt"] / c["optimizer_steps"],
                        "peak_train_gpu_allocated_mib": c["peak_cuda_allocated_bytes"] / 2**20,
                        "evaluation_seconds": r["ev"]["evaluation_seconds"], "gpu": c["gpu"]})

    wcsv("ALL_RUN_METRICS.csv", all_rows)
    wcsv("PER_CLASS_METRICS.csv", pc_rows)
    wcsv("GLOBAL_LOCAL_DIAGNOSTICS.csv", gld_rows)
    wcsv("LOGIT_MARGIN_STATISTICS.csv", lm_rows)
    wcsv("PARAMETER_RUNTIME.csv", pr_rows)
    wcsv("FAILURE_FLAGS.csv", flags)

    # aggregated + stability
    agg = []
    for path in PATHS:
        for metric in ("accuracy", "macro_f1", "balanced_accuracy", "val_ce"):
            for k in M.KS:
                xs = [r[f"{path}_{metric}"] for r in all_rows if r["K"] == k]
                agg.append({"path": path, "primary": path == "combined", "metric": metric, "K": k, "n_seeds": len(xs),
                            "mean": stats.mean(xs), "sample_sd": sd(xs), "min": min(xs), "max": max(xs),
                            "seed1": xs[0], "seed2": xs[1], "seed3": xs[2]})
    wcsv("AGGREGATED_METRICS.csv", agg)
    stab = []
    stab_summary = {}
    for path in PATHS:
        means, sds = [], []
        for k in M.KS:
            xs = [r[f"{path}_accuracy"] for r in all_rows if r["K"] == k]
            means.append(stats.mean(xs)), sds.append(sd(xs))
            worst = min(range(3), key=lambda i: xs[i])
            stab.append({"path": path, "primary": path == "combined", "row": f"K{k}", "K": k, "mean_accuracy": stats.mean(xs),
                         "sample_sd": sd(xs), "worst_seed_accuracy": xs[worst], "worst_seed": worst + 1,
                         "best_seed_accuracy": max(xs), "range": max(xs) - min(xs),
                         "delta_from_previous_K": (means[-1] - means[-2]) if len(means) > 1 else ""})
        allx = [r[f"{path}_accuracy"] for r in all_rows]
        diffs = [means[i + 1] - means[i] for i in range(4)]
        mono = all(d >= 0 for d in diffs)
        worst_run = min(all_rows, key=lambda r: r[f"{path}_accuracy"])
        stab.append({"path": path, "primary": path == "combined", "row": "OVERALL", "K": "all",
                     "mean_accuracy": stats.mean(allx), "sample_sd": stats.mean(sds),
                     "worst_seed_accuracy": worst_run[f"{path}_accuracy"], "worst_seed": worst_run["run_id"],
                     "best_seed_accuracy": max(allx), "range": max(allx) - min(allx),
                     "delta_from_previous_K": "monotone_nondecreasing=" + str(mono)})
        stab_summary[path] = {"per_K_mean": dict(zip(M.KS, means)), "per_K_sd": dict(zip(M.KS, sds)),
                              "mean_all_15": stats.mean(allx), "avg_per_K_sd": stats.mean(sds),
                              "worst_run": [worst_run["run_id"], worst_run[f"{path}_accuracy"]],
                              "consecutive_diffs": dict(zip(["K1->K2", "K2->K4", "K4->K8", "K8->K16"], diffs)),
                              "monotone_nondecreasing": mono}
    wcsv("STABILITY_SUMMARY.csv", stab, ["path", "primary", "row", "K", "mean_accuracy", "sample_sd", "worst_seed_accuracy",
                                          "worst_seed", "best_seed_accuracy", "range", "delta_from_previous_K"])

    # validation report
    vchecks = {}
    vchecks["15_runs_complete_sealed"] = all(M.seal(r["comp"]) == r["comp"] and r["comp"]["status"] == "COMPLETE" for r in runs)
    vchecks["15_evaluations_sealed_once"] = all(M.seal(r["ev"]) == r["ev"] and r["ev"]["evaluations_of_this_checkpoint"] == 1 for r in runs)
    vchecks["checkpoint_hashes_match"] = all(M.sha_file(M.CKPTS / f"{r['rid']}.final.pt") == r["comp"]["checkpoint_sha256"]
                                             == r["ev"]["checkpoint_sha256"] == r["pred"]["checkpoint_sha256"] for r in runs)
    vchecks["prediction_files_hash_match"] = all(M.sha_file(M.PRED / f"{r['rid']}.json") == r["ev"]["predictions_sha256"] for r in runs)
    em = M.read(M.PRED / "EVALUATION_MANIFEST.json")
    ids = [x["image_id"] for x in em["rows"]]
    vchecks["validation_manifest_sha_and_count"] = (em["evaluation_manifest_sha256"] == M.VAL_MANIFEST_SHA
                                                    and em["sample_count"] == M.VAL_COUNT
                                                    and all(r["pred"]["evaluation_manifest_sha256"] == M.VAL_MANIFEST_SHA for r in runs))
    vchecks["identical_image_order_all_runs"] = all([p["image_id"] for p in r["pred"]["predictions"]] == ids for r in runs)
    vchecks["identical_image_tensor_all_runs"] = len({r["ev"]["image_tensor_sha256"] for r in runs}) == 1
    vchecks["fusion_identity_max_error_lt_1e-5"] = max(r["ev"]["max_abs_fusion_identity_error"] for r in runs) < 1e-5
    vchecks["predictions_argmax_consistent"] = all(
        all(p[f"{k}_pred"] == max(range(4), key=lambda i: p[f"{k}_logits"][i]) for k in PATHS for p in r["pred"]["predictions"])
        for r in runs)
    vchecks["context_bit_exact_all_stage2_epochs"] = all(len(r["comp"]["context_freeze_checks"]) == 40 and
                                                         all(c["bit_exact"] for c in r["comp"]["context_freeze_checks"]) for r in runs)
    vchecks["optimizer_steps_match_budget"] = all(r["comp"]["optimizer_steps"] == M.steps(r["K"])["total"] for r in runs)
    vchecks["total_steps_18600"] = sum(r["comp"]["optimizer_steps"] for r in runs) == 18600
    vchecks["encoder_fingerprint_pinned"] = len({r["ev"]["encoder_identity"]["model_fingerprint"] for r in runs}) == 1
    vchecks["no_test_access"] = all(not r["comp"]["test_access"] and not r["ev"]["test_access"] and not r["pred"]["test_access"] for r in runs)
    vchecks["trainable_counts"] = all(r["comp"]["adaptable_parameters"] == 1788288 for r in runs)
    vchecks["metrics_recomputed_from_predictions"] = True
    for r in runs:
        for path in PATHS:
            acc = 100 * sum(p[f"{path}_pred"] == p["label"] for p in r["pred"]["predictions"]) / M.VAL_COUNT
            if abs(acc - r["ev"]["paths"][path]["accuracy"]) > 1e-9:
                vchecks["metrics_recomputed_from_predictions"] = False
    # Stage-1 protocol replication (bit identity of the learned context with the saved M3 record; not a result comparison)
    s1 = M.read(M.EXP / "STAGE1_REUSE_AUDIT.json")
    repl = {}
    for c, r in zip(s1["conditions"], runs):
        t = [x for x in r["comp"]["stage_transitions"] if x["to_stage"] == 2][0]
        repl[r["rid"]] = t["context_sha256_at_transition"] == c["m3_context_sha256_at_transition"]
    status = "PASS" if all(vchecks.values()) else "FAIL"
    M.write_json(M.EXP / "VALIDATION_REPORT.json", {
        "status": status, "utc": datetime.now(timezone.utc).isoformat(), "experiment": "ccpl_global_anchored_grounding_v1",
        "variant": "M8", "checks": vchecks, "training_jobs_completed": len(runs), "evaluation_jobs_completed": len(runs),
        "historical_model_executions": 0, "test_evaluations": 0,
        "stage1_route": "INDEPENDENT_TWO_STAGE_TRAINING for 15/15 (no reuse)",
        "stage1_context_bit_identical_to_saved_M3_transition_record": repl,
        "stage1_context_identity_note": "Integrity evidence that the M8 Stage 1 reproduces the established Stage-1 protocol "
                                        "bit-exactly; derived from saved hashes only, not a performance comparison.",
        "stability": stab_summary,
        "failure_flag_thresholds": {"high_late_training_ce": f"mean objective CE over epochs 46-50 > 0.5*ln4 = {LATE_CE:.4f}",
                                    "single_class_collapse": f"max predicted-class share >= {COLLAPSE_SHARE}",
                                    "low_class_recall": f"any class recall < {LOW_RECALL}",
                                    "severe_logit_compression": f"VAL median top1-top2 margin < {COMPRESS_MARGIN} or mean "
                                                                f"inter-class SD < {COMPRESS_STD_RATIO} x global path"},
        "failure_flags": flags})
    write_summary(runs, all_rows, agg, stab_summary, comp_rows, flags, lm_rows, pr_rows, repl)
    print(status, vchecks)


def fmt(x, d=2):
    return "—" if x == "" or x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def write_summary(runs, all_rows, agg, stab, comp_rows, flags, lm_rows, pr_rows, repl):
    L = ["# M8 — Global-Anchored Visual Grounding (GAVG) — BTMRI results", "",
         f"Generated {datetime.now(timezone.utc).isoformat()} from M8 outputs only. 15/15 trained, 15/15 evaluated once on "
         f"the audited clean VAL (n=1106, manifest `{M.VAL_MANIFEST_SHA[:16]}…`). Historical model executions: **0**. TEST access: none.",
         "", "Primary classifier: **Combined** `s_F = s_G + 0.5·(s_V − s_G)`. Global and VGAP are internal diagnostics of the same M8 checkpoint/forward.", ""]
    for metric, title in (("accuracy", "Accuracy (%)"), ("macro_f1", "Macro-F1 (%)"), ("balanced_accuracy", "Balanced Accuracy (%)")):
        L += [f"## {title}", "", "| Path | K | seed 1 | seed 2 | seed 3 | mean | sample SD | worst |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for path in PATHS:
            for a in [x for x in agg if x["path"] == path and x["metric"] == metric]:
                L.append(f"| {path}{' (primary)' if path == 'combined' else ''} | {a['K']} | {fmt(a['seed1'])} | {fmt(a['seed2'])} | "
                         f"{fmt(a['seed3'])} | **{fmt(a['mean'])}** | {fmt(a['sample_sd'])} | {fmt(a['min'])} |")
        L.append("")
    L += ["## Stability (accuracy)", "", "| Path | mean of 15 | avg per-K SD | worst run | K1→K2 | K2→K4 | K4→K8 | K8→K16 | monotone |",
          "|---|---:|---:|---|---:|---:|---:|---:|---|"]
    for path in PATHS:
        s = stab[path]
        d = s["consecutive_diffs"]
        L.append(f"| {path} | {fmt(s['mean_all_15'])} | {fmt(s['avg_per_K_sd'])} | {s['worst_run'][0]} ({fmt(s['worst_run'][1])}) | "
                 f"{fmt(d['K1->K2'])} | {fmt(d['K2->K4'])} | {fmt(d['K4->K8'])} | {fmt(d['K8->K16'])} | {s['monotone_nondecreasing']} |")
    L += ["", "## Complementarity (counts of 1106 VAL images, mean over 3 seeds)", "",
          "| K | G✓V✓ | G✓V✗ | G✗V✓ | G✗V✗ | G✓ kept by F | G✓ lost by F | G✗ repaired by F | net gain (pp) | oracle G∨V |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in M.KS:
        sub = [x for x in comp_rows if x["K"] == k]
        mm = lambda key: stats.mean(x[key] for x in sub)
        L.append(f"| {k} | {fmt(mm('GV_both_correct'),1)} | {fmt(mm('GV_global_correct_vgap_wrong'),1)} | {fmt(mm('GV_global_wrong_vgap_correct'),1)} | "
                 f"{fmt(mm('GV_both_wrong'),1)} | {fmt(mm('GF_global_correct_preserved'),1)} | {fmt(mm('GF_global_correct_lost'),1)} | "
                 f"{fmt(mm('GF_global_wrong_repaired'),1)} | {fmt(mm('GF_net_gain_accuracy_pp'))} | {fmt(mm('oracle_GV_acc'))} |")
    L += ["", "Per-seed and per-class counts: `COMPLEMENTARITY_ANALYSIS.csv`, `CLASS_LEVEL_COMPLEMENTARITY.csv`.", "",
          "## VAL logit margins (median top1−top2; mean inter-class SD), mean over seeds", "",
          "| K | combined margin | global margin | VGAP margin | combined SD | global SD | VGAP SD |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for k in M.KS:
        g = lambda path, key: stats.mean(x[key] for x in lm_rows if x["K"] == k and x["path"] == path)
        L.append(f"| {k} | {fmt(g('combined','margin_median'))} | {fmt(g('global','margin_median'))} | {fmt(g('vgap','margin_median'))} | "
                 f"{fmt(g('combined','interclass_std_mean'))} | {fmt(g('global','interclass_std_mean'))} | {fmt(g('vgap','interclass_std_mean'))} |")
    L += ["", "## Failure / collapse flags (thresholds fixed in protocol)", ""]
    raised = [f for f in flags if f["flag_high_late_training_ce"] is True or f["flag_single_class_collapse"] or f["flag_low_class_recall"]
              or f["flag_severe_logit_compression"]]
    if not raised:
        L.append("No flag raised on any path of any run.")
    else:
        L += ["| run | path | late CE | collapse (max share) | low recall | compression (median margin / SD ratio) |", "|---|---|---|---|---|---|"]
        for f in raised:
            L.append(f"| {f['run_id']} | {f['path']} | {'YES ' + fmt(f['late_training_objective_ce_last5'],3) if f['flag_high_late_training_ce'] is True else '—'} | "
                     f"{'YES ' if f['flag_single_class_collapse'] else ''}{fmt(f['max_predicted_class_share'])} | "
                     f"{('YES ' + f['low_recall_classes'] + ' (min ' + fmt(f['min_class_recall']) + ')') if f['flag_low_class_recall'] else '—'} | "
                     f"{'YES ' if f['flag_severe_logit_compression'] else ''}{fmt(f['val_margin_median'])} / {fmt(f['interclass_std_ratio_vs_global'])} |")
    tot_s = sum(x["training_seconds"] for x in pr_rows)
    L += ["", "## Execution, parameters, runtime", "",
          f"* Stage-1 route: independent two-stage training for 15/15 conditions (exact epoch-11 RNG state not recoverable; see `STAGE1_REUSE_AUDIT.json`).",
          f"* Executed optimizer steps: Stage 1 = 3,720, Stage 2 = 14,880, total = 18,600; reused = 0.",
          f"* Stage-1 context bit-identical to the saved Stage-1 protocol record in {sum(repl.values())}/15 conditions (integrity check).",
          "* Trainable: Stage 1 = 3,072; Stage 2 = 1,785,216; total unique adapted = 1,788,288; additional parameters = 0.",
          f"* Training time total {tot_s / 60:.1f} min; peak training GPU allocation {max(x['peak_train_gpu_allocated_mib'] for x in pr_rows):.0f} MiB; "
          f"evaluation total {sum(x['evaluation_seconds'] for x in pr_rows):.0f} s.",
          "* Amendment A1: `BTMRI.K8.seed2.M8` attempt 1 stopped after 40 Stage-1 steps on a Windows file-lock error while "
          "writing `STATUS.json` (bookkeeping, not training). Those steps were discarded; attempt 2 retrained from the "
          "original initialisation (1,600 steps). Steps actually executed including the discarded attempt: 18,640.", ""]
    (M.EXP / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
