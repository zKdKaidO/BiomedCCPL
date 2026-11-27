"""Post-hoc analysis of the 15 M9 runs (reads only M9 outputs; no inference, no model construction).
Failure-flag definitions are identical to M8 (fixed before any M9 result was inspected).
"""
import csv
import json
import math
import statistics as stats
from collections import defaultdict
from datetime import datetime, timezone

import m9_common as M

PATHS = ("combined", "global", "vgap")
TAG = {"combined": "F", "global": "G", "vgap": "V"}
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
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k in fields})


def sd(xs):
    return stats.stdev(xs) if len(xs) > 1 else float("nan")


def jl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def ratio(a, b):
    return a / b if b else ""  # explicit: empty when the denominator is zero


def load():
    runs = []
    for k, s in M.queue_rows():
        rid = M.run_id(k, s)
        runs.append({"rid": rid, "K": k, "seed": s, "comp": M.read(M.RUNS / rid / "COMPLETE.json"),
                     "ev": M.read(M.EVALS / f"{rid}.EVAL.json"), "pred": M.read(M.PRED / f"{rid}.json"),
                     "pres": jl(M.RUNS / rid / "train_presentations.jsonl"), "upd": jl(M.RUNS / rid / "train_updates.jsonl")})
    return runs


def training_behavior(runs):
    rows, opt_rows = [], []
    for r in runs:
        P, U = defaultdict(list), defaultdict(list)
        for x in r["pres"]:
            P[x["epoch"]].append(x)
        for x in r["upd"]:
            U[x["epoch"]].append(x)
        cum_p = cum_u = 0
        order = {o["epoch"]: o for o in r["comp"]["sample_order_hashes"]}
        for ep in sorted(P):
            xs, us = P[ep], U[ep]
            cum_p += len(xs)
            cum_u += len(us)
            stage = xs[0]["stage"]
            main = "F" if stage == 2 else "G"
            row = {"run_id": r["rid"], "K": r["K"], "seed": r["seed"], "epoch": ep, "stage": stage, "lr": xs[0]["lr"],
                   "image_presentations": len(xs), "optimizer_updates": len(us),
                   "balanced_groups_completed": len(us) if stage == 2 else "",
                   "cumulative_presentations": cum_p, "cumulative_updates": cum_u,
                   "class_coverage": "/".join(str(sum(x["label"] == c for x in xs)) for c in range(M.NUM_CLASSES)),
                   "loss_total": stats.mean(x["loss_total"] for x in xs),
                   "objective_ce": stats.mean(x["loss_ce"] for x in xs), "sar": stats.mean(x["loss_sar"] for x in xs)}
            for c in range(M.NUM_CLASSES):
                cx = [x for x in xs if x["label"] == c]
                row[f"train_acc_{main}_class{c}"] = stats.mean(x[f"acc_{main}"] for x in cx) if cx else ""
            for tag in ("F", "G", "V"):
                if f"acc_{tag}" in xs[0]:
                    row[f"train_acc_{tag}"] = stats.mean(x[f"acc_{tag}"] for x in xs)
                    row[f"ce_{tag}_detached"] = stats.mean(x[f"ce_{tag}"] for x in xs)
                    row[f"margin_mean_{tag}"] = stats.mean(x[f"margin_{tag}"] for x in xs)
                    row[f"margin_median_{tag}"] = stats.median(x[f"margin_{tag}"] for x in xs)
                    row[f"interclass_std_{tag}"] = stats.mean(x[f"std_{tag}"] for x in xs)
            rows.append(row)
            gn = [u["grad_norm"] for u in us]
            opt_rows.append({"run_id": r["rid"], "K": r["K"], "seed": r["seed"], "epoch": ep, "stage": stage,
                             "updates": len(us), "images_per_update": stats.mean(u["images"] for u in us),
                             "grad_norm_scope": "context (3,072)" if stage == 1 else "PL + attention (1,785,216), accumulated",
                             "grad_norm_mean": stats.mean(gn), "grad_norm_median": stats.median(gn), "grad_norm_max": max(gn),
                             "nonfinite_updates": sum(not u["finite"] for u in us), "zero_grad_updates": sum(u["zero"] for u in us),
                             "lr": us[0]["lr"], "sample_order_sha256": order.get(ep, {}).get("order_sha256", "Dassl RandomSampler")})
    base = ["run_id", "K", "seed", "epoch", "stage", "lr", "image_presentations", "optimizer_updates", "balanced_groups_completed",
            "cumulative_presentations", "cumulative_updates", "class_coverage", "loss_total", "objective_ce", "sar"]
    for tag in ("F", "G", "V"):
        base += [f"train_acc_{tag}", f"ce_{tag}_detached", f"margin_mean_{tag}", f"margin_median_{tag}", f"interclass_std_{tag}"]
    base += [f"train_acc_{m}_class{c}" for m in ("G", "F") for c in range(M.NUM_CLASSES)]
    wcsv("TRAINING_BEHAVIOR.csv", [{f: x.get(f, "") for f in base} for x in rows], base)
    # per-run optimisation summary rows
    summ = []
    for r in runs:
        for st in (1, 2):
            us = [u for u in r["upd"] if u["stage"] == st]
            gn = [u["grad_norm"] for u in us]
            summ.append({"run_id": r["rid"], "K": r["K"], "seed": r["seed"], "epoch": "ALL", "stage": st, "updates": len(us),
                         "images_per_update": stats.mean(u["images"] for u in us),
                         "grad_norm_scope": "context (3,072)" if st == 1 else "PL + attention (1,785,216), accumulated",
                         "grad_norm_mean": stats.mean(gn), "grad_norm_median": stats.median(gn), "grad_norm_max": max(gn),
                         "nonfinite_updates": sum(not u["finite"] for u in us), "zero_grad_updates": sum(u["zero"] for u in us),
                         "lr": "", "sample_order_sha256": ""})
    wcsv("OPTIMIZATION_STATISTICS.csv", opt_rows + summ)
    return rows, summ


def final5(run):
    xs = [x for x in run["pres"] if x["epoch"] > M.MAX_EPOCH - 5]
    out = {"ce": stats.mean(x["loss_ce"] for x in xs)}
    for tag in ("F", "G", "V"):
        out[f"acc_{tag}"] = stats.mean(x[f"acc_{tag}"] for x in xs)
        out[f"ce_{tag}"] = stats.mean(x[f"ce_{tag}"] for x in xs)
    return out


def comp_counts(sel):
    gc = [p["global_pred"] == p["label"] for p in sel]
    vc = [p["vgap_pred"] == p["label"] for p in sel]
    fc = [p["combined_pred"] == p["label"] for p in sel]
    n = len(sel)
    d = {"n": n,
         "GF_global_correct_combined_correct": sum(g and f for g, f in zip(gc, fc)),
         "GF_global_correct_combined_wrong": sum(g and not f for g, f in zip(gc, fc)),
         "GF_global_wrong_combined_correct": sum(f and not g for g, f in zip(gc, fc)),
         "GF_global_wrong_combined_wrong": sum(not g and not f for g, f in zip(gc, fc)),
         "GV_both_correct": sum(g and v for g, v in zip(gc, vc)),
         "GV_global_correct_vgap_wrong": sum(g and not v for g, v in zip(gc, vc)),
         "GV_global_wrong_vgap_correct": sum(v and not g for g, v in zip(gc, vc)),
         "GV_both_wrong": sum(not g and not v for g, v in zip(gc, vc)),
         "both_wrong_combined_correct": sum(not g and not v and f for g, v, f in zip(gc, vc, fc))}
    d["R_keep"] = ratio(d["GF_global_correct_combined_correct"], sum(gc))
    d["R_repair"] = ratio(d["GF_global_wrong_combined_correct"], n - sum(gc))
    d["global_acc"] = 100 * sum(gc) / n
    d["vgap_acc"] = 100 * sum(vc) / n
    d["combined_acc"] = 100 * sum(fc) / n
    d["G_net_gain_pp"] = d["combined_acc"] - d["global_acc"]
    d["oracle_GV_acc"] = 100 * sum(g or v for g, v in zip(gc, vc)) / n
    return d


def main():
    runs = load()
    tb, opt_summ = training_behavior(runs)

    comp_rows, cls_rows = [], []
    for r in runs:
        P = r["pred"]["predictions"]
        comp_rows.append({"run_id": r["rid"], "K": r["K"], "seed": r["seed"], **comp_counts(P)})
        for c, name in enumerate(M.CLASSNAMES):
            cls_rows.append({"run_id": r["rid"], "K": r["K"], "seed": r["seed"], "class_id": c, "class_name": name,
                             **comp_counts([p for p in P if p["label"] == c])})
    keys = [k for k in comp_rows[0] if k not in ("run_id", "K", "seed")]
    agg_c = []
    for k in list(M.KS) + ["all"]:
        sub = [x for x in comp_rows if k == "all" or x["K"] == k]
        row = {"run_id": f"MEAN_K{k}" if k != "all" else "MEAN_ALL", "K": k, "seed": "mean"}
        for kk in keys:
            vals = [x[kk] for x in sub if x[kk] != ""]
            row[kk] = stats.mean(vals) if vals else ""
        agg_c.append(row)
    wcsv("COMPLEMENTARITY_ANALYSIS.csv", comp_rows + agg_c, ["run_id", "K", "seed"] + keys)
    wcsv("CLASS_LEVEL_COMPLEMENTARITY.csv", cls_rows)

    all_rows, pc_rows, gld_rows, lm_rows, pr_rows, flags = [], [], [], [], [], []
    for r in runs:
        ev, P = r["ev"]["paths"], r["pred"]["predictions"]
        f5 = final5(r)
        row = {"run_id": r["rid"], "variant": "M9", "K": r["K"], "seed": r["seed"], "gamma": M.GAMMA, "alpha": M.ALPHA[r["K"]]}
        for path in PATHS:
            for met in ("accuracy", "macro_f1", "balanced_accuracy", "val_ce"):
                row[f"{path}_{met}"] = ev[path][met]
        row["final5_train_objective_ce"] = f5["ce"]
        row["final5_train_acc_combined"] = f5["acc_F"]
        row["train_val_gap_combined_pp"] = f5["acc_F"] - ev["combined"]["accuracy"]
        row["val_n"] = ev["combined"]["sample_count"]
        row["checkpoint_sha256"] = r["comp"]["checkpoint_sha256"]
        all_rows.append(row)
        g = {"run_id": r["rid"], "K": r["K"], "seed": r["seed"]}
        for path in PATHS:
            e = ev[path]
            t = TAG[path]
            g.update({f"{path}_val_accuracy": e["accuracy"], f"{path}_val_macro_f1": e["macro_f1"],
                      f"{path}_val_balanced_accuracy": e["balanced_accuracy"], f"{path}_val_ce": e["val_ce"],
                      f"{path}_val_margin_median": e["margins"]["margin_median"],
                      f"{path}_val_interclass_std": e["margins"]["interclass_std_mean"],
                      f"{path}_val_pred_counts": "/".join(map(str, e["predicted_class_counts"])),
                      f"{path}_final5_train_acc": f5[f"acc_{t}"], f"{path}_final5_train_ce": f5[f"ce_{t}"],
                      f"{path}_train_val_gap_acc_pp": f5[f"acc_{t}"] - e["accuracy"],
                      f"{path}_train_val_gap_ce": e["val_ce"] - f5[f"ce_{t}"]})
        g["final5_sar"] = stats.mean(x["loss_sar"] for x in r["pres"] if x["epoch"] > M.MAX_EPOCH - 5)
        g["gap_note"] = "descriptive train(augmented, final 5 epochs)-validation gap; not proof of overfitting"
        gld_rows.append(g)
        for path in PATHS:
            e = ev[path]
            for c in e["per_class"]:
                pc_rows.append({"run_id": r["rid"], "K": r["K"], "seed": r["seed"], "path": path, "class_id": c["class_id"],
                                "class_name": M.CLASSNAMES[c["class_id"]], "n": c["n"], "precision": c["precision"],
                                "recall": c["recall"], "f1": c["f1"],
                                "confusion_row": "/".join(map(str, e["confusion_matrix"][c["class_id"]]))})
            mc = {}
            for subset, cond in (("correct", lambda p: p[f"{path}_pred"] == p["label"]), ("incorrect", lambda p: p[f"{path}_pred"] != p["label"])):
                ms = [sorted(p[f"{path}_logits"], reverse=True) for p in P if cond(p)]
                ms = [l[0] - l[1] for l in ms]
                mc[subset] = (stats.mean(ms) if ms else "", stats.median(ms) if ms else "")
            lm_rows.append({"run_id": r["rid"], "K": r["K"], "seed": r["seed"], "path": path, **e["margins"],
                            "interclass_std_ratio_vs_global": e["margins"]["interclass_std_mean"] / ev["global"]["margins"]["interclass_std_mean"],
                            "margin_mean_correct": mc["correct"][0], "margin_median_correct": mc["correct"][1],
                            "margin_mean_incorrect": mc["incorrect"][0], "margin_median_incorrect": mc["incorrect"][1],
                            "val_ce": e["val_ce"]})
        lce = stats.mean(x["loss_ce"] for x in r["pres"] if x["epoch"] > M.MAX_EPOCH - 5)
        for path in PATHS:
            e = ev[path]
            share = max(e["predicted_class_counts"]) / sum(e["predicted_class_counts"])
            minrec = min(c["recall"] for c in e["per_class"])
            ratio_sd = e["margins"]["interclass_std_mean"] / ev["global"]["margins"]["interclass_std_mean"]
            flags.append({"run_id": r["rid"], "K": r["K"], "seed": r["seed"], "path": path,
                          "late_training_objective_ce_last5": lce if path == "combined" else "",
                          "flag_high_late_training_ce": (lce > LATE_CE) if path == "combined" else "",
                          "max_predicted_class_share": share, "flag_single_class_collapse": share >= COLLAPSE_SHARE,
                          "min_class_recall": minrec,
                          "low_recall_classes": ";".join(M.CLASSNAMES[c["class_id"]] for c in e["per_class"] if c["recall"] < LOW_RECALL),
                          "flag_low_class_recall": minrec < LOW_RECALL, "val_margin_median": e["margins"]["margin_median"],
                          "interclass_std_ratio_vs_global": ratio_sd,
                          "flag_severe_logit_compression": e["margins"]["margin_median"] < COMPRESS_MARGIN or ratio_sd < COMPRESS_STD_RATIO})
        c = r["comp"]
        b = c["budget"]
        pr_rows.append({"run_id": r["rid"], "K": r["K"], "seed": r["seed"], "stage1_trainable_params": 3072,
                        "stage2_trainable_params": [t for t in c["stage_transitions"] if t["to_stage"] == 2][0]["trainable_parameters"],
                        "total_unique_adapted_params": c["adaptable_parameters"], "additional_params": 0,
                        "stage1_presentations": b["stage1_presentations"], "stage2_presentations": b["stage2_presentations"],
                        "total_presentations": c["image_presentations"], "stage1_updates": b["stage1_updates"],
                        "stage2_updates": b["stage2_updates"], "total_updates": c["optimizer_updates"],
                        "stage2_update_reduction_vs_per_image": 1 - b["stage2_updates"] / b["stage2_presentations"],
                        "reused_presentations": 0, "reused_updates": 0, "resumed_from_epoch": c["resumed_from_epoch"],
                        "training_seconds": c["training_seconds_this_attempt"],
                        "seconds_per_presentation": c["training_seconds_this_attempt"] / c["image_presentations"],
                        "peak_train_gpu_allocated_mib": c["peak_cuda_allocated_bytes"] / 2**20,
                        "evaluation_seconds": r["ev"]["evaluation_seconds"], "gpu": c["gpu"]})
    wcsv("ALL_RUN_METRICS.csv", all_rows)
    wcsv("PER_CLASS_METRICS.csv", pc_rows)
    wcsv("GLOBAL_LOCAL_DIAGNOSTICS.csv", gld_rows)
    wcsv("LOGIT_MARGIN_STATISTICS.csv", lm_rows)
    wcsv("PARAMETER_RUNTIME.csv", pr_rows)
    wcsv("FAILURE_FLAGS.csv", flags)

    agg = []
    for path in PATHS:
        for metric in ("accuracy", "macro_f1", "balanced_accuracy", "val_ce"):
            for k in M.KS:
                xs = [r[f"{path}_{metric}"] for r in all_rows if r["K"] == k]
                agg.append({"path": path, "primary": path == "combined", "metric": metric, "K": k, "n_seeds": len(xs),
                            "mean": stats.mean(xs), "sample_sd": sd(xs), "min": min(xs), "max": max(xs),
                            "seed1": xs[0], "seed2": xs[1], "seed3": xs[2]})
    wcsv("AGGREGATED_METRICS.csv", agg)
    stab, stab_summary = [], {}
    for path in PATHS:
        means, sds = [], []
        for k in M.KS:
            sub = [r for r in all_rows if r["K"] == k]
            xs = [r[f"{path}_accuracy"] for r in sub]
            f1 = [r[f"{path}_macro_f1"] for r in sub]
            ba = [r[f"{path}_balanced_accuracy"] for r in sub]
            means.append(stats.mean(xs))
            sds.append(sd(xs))
            w = min(range(3), key=lambda i: xs[i])
            stab.append({"path": path, "primary": path == "combined", "row": f"K{k}", "K": k,
                         "acc_seed1": xs[0], "acc_seed2": xs[1], "acc_seed3": xs[2], "mean_accuracy": means[-1],
                         "sample_sd_accuracy": sds[-1], "worst_seed_accuracy": xs[w], "worst_seed": w + 1,
                         "mean_macro_f1": stats.mean(f1), "sample_sd_macro_f1": sd(f1),
                         "mean_balanced_accuracy": stats.mean(ba), "sample_sd_balanced_accuracy": sd(ba),
                         "delta_mean_acc_from_previous_K": (means[-1] - means[-2]) if len(means) > 1 else ""})
        allx = [r[f"{path}_accuracy"] for r in all_rows]
        diffs = [means[i + 1] - means[i] for i in range(4)]
        mono = all(d >= 0 for d in diffs)
        wr = min(all_rows, key=lambda r: r[f"{path}_accuracy"])
        stab.append({"path": path, "primary": path == "combined", "row": "OVERALL", "K": "all", "mean_accuracy": stats.mean(allx),
                     "sample_sd_accuracy": stats.mean(sds), "worst_seed_accuracy": wr[f"{path}_accuracy"], "worst_seed": wr["run_id"],
                     "mean_macro_f1": stats.mean(r[f"{path}_macro_f1"] for r in all_rows),
                     "mean_balanced_accuracy": stats.mean(r[f"{path}_balanced_accuracy"] for r in all_rows),
                     "delta_mean_acc_from_previous_K": "monotone_nondecreasing=" + str(mono)})
        stab_summary[path] = {"per_K_mean": dict(zip(map(str, M.KS), means)), "per_K_sd": dict(zip(map(str, M.KS), sds)),
                              "mean_all_15": stats.mean(allx), "mean_macro_f1_all_15": stab[-1]["mean_macro_f1"],
                              "mean_balanced_accuracy_all_15": stab[-1]["mean_balanced_accuracy"], "avg_per_K_sd": stats.mean(sds),
                              "worst_run": [wr["run_id"], wr[f"{path}_accuracy"]],
                              "consecutive_diffs": dict(zip(["K1->K2", "K2->K4", "K4->K8", "K8->K16"], diffs)),
                              "monotone_nondecreasing": mono}
    sfields = ["path", "primary", "row", "K", "acc_seed1", "acc_seed2", "acc_seed3", "mean_accuracy", "sample_sd_accuracy",
               "worst_seed_accuracy", "worst_seed", "mean_macro_f1", "sample_sd_macro_f1", "mean_balanced_accuracy",
               "sample_sd_balanced_accuracy", "delta_mean_acc_from_previous_K"]
    wcsv("STABILITY_SUMMARY.csv", [{f: x.get(f, "") for f in sfields} for x in stab], sfields)

    # validation
    v = {}
    v["15_runs_complete_sealed"] = all(M.seal(r["comp"]) == r["comp"] and r["comp"]["status"] == "COMPLETE" for r in runs)
    v["15_evaluations_sealed_once"] = all(M.seal(r["ev"]) == r["ev"] and r["ev"]["evaluations_of_this_checkpoint"] == 1 for r in runs)
    v["checkpoint_hashes_match"] = all(M.sha_file(M.CKPTS / f"{r['rid']}.final.pt") == r["comp"]["checkpoint_sha256"]
                                       == r["ev"]["checkpoint_sha256"] == r["pred"]["checkpoint_sha256"] for r in runs)
    v["prediction_files_hash_match"] = all(M.sha_file(M.PRED / f"{r['rid']}.json") == r["ev"]["predictions_sha256"] for r in runs)
    em = M.read(M.PRED / "EVALUATION_MANIFEST.json")
    ids = [x["image_id"] for x in em["rows"]]
    v["validation_manifest_sha_and_count"] = (em["evaluation_manifest_sha256"] == M.VAL_MANIFEST_SHA and em["sample_count"] == M.VAL_COUNT
                                              and all(r["pred"]["evaluation_manifest_sha256"] == M.VAL_MANIFEST_SHA for r in runs))
    v["identical_image_order_all_runs"] = all([p["image_id"] for p in r["pred"]["predictions"]] == ids for r in runs)
    v["identical_image_tensor_all_runs"] = len({r["ev"]["image_tensor_sha256"] for r in runs}) == 1
    v["fusion_identity_max_error_lt_1e-5"] = max(r["ev"]["max_abs_fusion_identity_error"] for r in runs) < 1e-5
    v["context_bit_exact_all_stage2_epochs"] = all(len(r["comp"]["context_freeze_checks"]) == 40 and all(
        c["bit_exact"] for c in r["comp"]["context_freeze_checks"]) and r["comp"]["context_sha256_before_stage2"]
        == r["comp"]["context_sha256_after_stage2"] for r in runs)
    v["presentations_and_updates_match_budget"] = all(
        r["comp"]["image_presentations"] == r["comp"]["budget"]["total_presentations"] == len(r["pres"])
        and r["comp"]["optimizer_updates"] == r["comp"]["budget"]["total_updates"] == len(r["upd"]) for r in runs)
    v["metrics_logs_no_duplicates"] = all(
        [x["presentation"] for x in r["pres"]] == list(range(1, len(r["pres"]) + 1))
        and [x["update"] for x in r["upd"]] == list(range(1, len(r["upd"]) + 1)) for r in runs)
    v["totals_18600_presentations_7440_updates"] = (sum(r["comp"]["image_presentations"] for r in runs) == 18600
                                                    and sum(r["comp"]["optimizer_updates"] for r in runs) == 7440)
    v["every_stage2_update_is_balanced_group"] = all(
        sorted(u["labels"]) == list(range(M.NUM_CLASSES)) for r in runs for u in r["upd"] if u["stage"] == 2)
    v["each_image_once_per_stage2_epoch"] = all(
        sorted(i for u in r["upd"] if u["stage"] == 2 and u["epoch"] == e for i in u["indices"]) == list(range(M.NUM_CLASSES * r["K"]))
        for r in runs for e in range(M.STAGE1_EPOCHS + 1, M.MAX_EPOCH + 1))
    v["stage2_order_matches_sampler_audit"] = True
    sa = M.read(M.EXP / "SAMPLER_AUDIT.json")
    for r, c in zip(runs, sa["conditions"]):
        rec = {o["epoch"]: o["order_sha256"] for o in r["comp"]["sample_order_hashes"] if o["stage"] == 2}
        if rec != {e["epoch"]: e["order_sha256"] for e in c["epochs"]}:
            v["stage2_order_matches_sampler_audit"] = False
    v["no_nonfinite_or_zero_grad_updates"] = all(s["nonfinite_updates"] == 0 and s["zero_grad_updates"] == 0 for s in opt_summ)
    v["encoder_fingerprint_pinned"] = len({r["ev"]["encoder_identity"]["model_fingerprint"] for r in runs}) == 1
    v["no_test_access"] = all(not r["comp"]["test_access"] and not r["ev"]["test_access"] and not r["pred"]["test_access"] for r in runs)
    v["trainable_counts"] = all(r["comp"]["adaptable_parameters"] == 1788288 for r in runs)
    v["metrics_recomputed_from_predictions"] = all(
        abs(100 * sum(p[f"{path}_pred"] == p["label"] for p in r["pred"]["predictions"]) / M.VAL_COUNT - r["ev"]["paths"][path]["accuracy"]) < 1e-9
        for r in runs for path in PATHS)
    s1 = M.read(M.EXP / "STAGE1_REUSE_AUDIT.json")
    repl = {r["rid"]: [t for t in r["comp"]["stage_transitions"] if t["to_stage"] == 2][0]["context_sha256_at_transition"]
            == c["m8_context_sha256_at_transition"] for r, c in zip(runs, s1["conditions"])}
    man = M.read(M.EXP / "EXPERIMENT_MANIFEST.json")
    status = "PASS" if all(v.values()) else "FAIL"
    M.write_json(M.EXP / "VALIDATION_REPORT.json", {
        "status": status, "utc": datetime.now(timezone.utc).isoformat(), "experiment": "ccpl_class_balanced_learning_v1",
        "variant": "M9", "checks": v, "training_jobs_completed": len(runs), "evaluation_jobs_completed": len(runs),
        "historical_model_executions": 0, "test_evaluations": 0, "amendments": man.get("amendments", []),
        "stage1_route": "INDEPENDENT_TWO_STAGE_TRAINING for 15/15 (no reuse)",
        "stage1_context_bit_identical_to_saved_M8_transition_record": repl,
        "stage1_context_identity_note": "Integrity evidence that Stage 1 (unchanged) reproduces the established protocol "
                                        "bit-exactly; from saved hashes only, not a performance comparison.",
        "stability": stab_summary,
        "failure_flag_thresholds": {"high_late_training_ce": f"mean objective CE over epochs 46-50 > 0.5*ln4 = {LATE_CE:.4f}",
                                    "single_class_collapse": f"max predicted-class share >= {COLLAPSE_SHARE}",
                                    "low_class_recall": f"any class recall < {LOW_RECALL}",
                                    "severe_logit_compression": f"VAL median margin < {COMPRESS_MARGIN} or mean inter-class SD < "
                                                                f"{COMPRESS_STD_RATIO} x global path"},
        "failure_flags": flags})
    write_summary(runs, all_rows, agg, stab_summary, comp_rows, cls_rows, flags, lm_rows, pr_rows, gld_rows, opt_summ, repl, man)
    print(status, {k: x for k, x in v.items() if not x})


def fmt(x, d=2):
    return "—" if x == "" or x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def write_summary(runs, all_rows, agg, stab, comp_rows, cls_rows, flags, lm_rows, pr_rows, gld_rows, opt_summ, repl, man):
    mean = lambda rows, key: stats.mean(x[key] for x in rows if x[key] != "")
    L = ["# M9 — Class-Balanced Complementary Learning (CBCL) — BTMRI results", "",
         f"Generated {datetime.now(timezone.utc).isoformat()} from M9 outputs only. 15/15 trained, 15/15 evaluated once on the "
         f"audited clean VAL (n=1106, manifest `{M.VAL_MANIFEST_SHA[:16]}…`). Historical model executions: **0**. TEST access: none.", "",
         "Primary classifier: **Combined** `s_F = 0.5·s_G + 0.5·s_V` (M8 inference, unchanged). Training change: Stage-2 "
         "class-balanced groups (one image per class) with gradient accumulation, one SGD update per group. This changes "
         "gradient aggregation, sample ordering and the frequency of momentum / weight-decay application together; no effect "
         "can be attributed exclusively to class balancing.", ""]
    for metric, title in (("accuracy", "Accuracy (%)"), ("macro_f1", "Macro-F1 (%)"), ("balanced_accuracy", "Balanced Accuracy (%)")):
        L += [f"## {title}", "", "| Path | K | seed 1 | seed 2 | seed 3 | mean | sample SD | worst |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for path in PATHS:
            for a in [x for x in agg if x["path"] == path and x["metric"] == metric]:
                L.append(f"| {path}{' (primary)' if path == 'combined' else ''} | {a['K']} | {fmt(a['seed1'])} | {fmt(a['seed2'])} | "
                         f"{fmt(a['seed3'])} | **{fmt(a['mean'])}** | {fmt(a['sample_sd'])} | {fmt(a['min'])} |")
        L.append("")
    L += ["## Stability", "", "| Path | mean Acc (15) | mean Macro-F1 | mean BAcc | avg per-K SD | worst run | K1→K2 | K2→K4 | K4→K8 | K8→K16 | monotone |",
          "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|"]
    for path in PATHS:
        s = stab[path]
        d = s["consecutive_diffs"]
        L.append(f"| {path} | {fmt(s['mean_all_15'])} | {fmt(s['mean_macro_f1_all_15'])} | {fmt(s['mean_balanced_accuracy_all_15'])} | "
                 f"{fmt(s['avg_per_K_sd'])} | {s['worst_run'][0]} ({fmt(s['worst_run'][1])}) | {fmt(d['K1->K2'])} | {fmt(d['K2->K4'])} | "
                 f"{fmt(d['K4->K8'])} | {fmt(d['K8->K16'])} | {s['monotone_nondecreasing']} |")
    L += ["", "## Complementarity (mean over 3 seeds; counts of 1106 VAL images)", "",
          "| K | G✓F✓ | G✓F✗ | G✗F✓ | G✗F✗ | G✓V✓ | G✗V✗ | G✗V✗ but F✓ | R_keep | R_repair | G (pp) |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in list(M.KS) + ["all"]:
        sub = [x for x in comp_rows if k == "all" or x["K"] == k]
        L.append(f"| {k} | {fmt(mean(sub,'GF_global_correct_combined_correct'),1)} | {fmt(mean(sub,'GF_global_correct_combined_wrong'),1)} | "
                 f"{fmt(mean(sub,'GF_global_wrong_combined_correct'),1)} | {fmt(mean(sub,'GF_global_wrong_combined_wrong'),1)} | "
                 f"{fmt(mean(sub,'GV_both_correct'),1)} | {fmt(mean(sub,'GV_both_wrong'),1)} | {fmt(mean(sub,'both_wrong_combined_correct'),1)} | "
                 f"{fmt(mean(sub,'R_keep'),3)} | {fmt(mean(sub,'R_repair'),3)} | {fmt(mean(sub,'G_net_gain_pp'))} |")
    L += ["", "## Per-class VAL recall, combined path (mean over seeds)", "", "| K | glioma | meningioma | pituitary | normal |", "|---:|---:|---:|---:|---:|"]
    pc = [x for x in cls_rows]
    for k in M.KS:
        vals = []
        for c in range(4):
            sub = [x for x in pc if x["K"] == k and x["class_id"] == c]
            vals.append(stats.mean(x["combined_acc"] for x in sub) / 100)
        L.append(f"| {k} | " + " | ".join(fmt(v, 3) for v in vals) + " |")
    L += ["", "## Descriptive train–validation gap (final 5 epochs, augmented training images; not proof of overfitting)", "",
          "| K | train CE (combined) | train Acc combined | VAL Acc combined | gap (pp) | gap global (pp) | gap VGAP (pp) |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for k in M.KS:
        sa = [x for x in all_rows if x["K"] == k]
        sg = [x for x in gld_rows if x["K"] == k]
        L.append(f"| {k} | {fmt(mean(sa,'final5_train_objective_ce'),3)} | {fmt(mean(sa,'final5_train_acc_combined'))} | "
                 f"{fmt(mean(sa,'combined_accuracy'))} | {fmt(mean(sa,'train_val_gap_combined_pp'))} | "
                 f"{fmt(mean(sg,'global_train_val_gap_acc_pp'))} | {fmt(mean(sg,'vgap_train_val_gap_acc_pp'))} |")
    L += ["", "## Optimisation statistics (Stage 2, accumulated PL+attention gradient norm; mean over seeds)", "",
          "| K | updates/run | mean | median | max | nonfinite | zero |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for k in M.KS:
        sub = [x for x in opt_summ if x["K"] == k and x["stage"] == 2]
        L.append(f"| {k} | {sub[0]['updates']} | {fmt(mean(sub,'grad_norm_mean'),4)} | {fmt(mean(sub,'grad_norm_median'),4)} | "
                 f"{fmt(max(x['grad_norm_max'] for x in sub),4)} | {sum(x['nonfinite_updates'] for x in sub)} | {sum(x['zero_grad_updates'] for x in sub)} |")
    L += ["", "## VAL logit margins (median top1−top2) and inter-class SD, mean over seeds", "",
          "| K | combined margin | global margin | VGAP margin | combined SD | global SD | VGAP SD |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for k in M.KS:
        g = lambda path, key: stats.mean(x[key] for x in lm_rows if x["K"] == k and x["path"] == path)
        L.append(f"| {k} | {fmt(g('combined','margin_median'))} | {fmt(g('global','margin_median'))} | {fmt(g('vgap','margin_median'))} | "
                 f"{fmt(g('combined','interclass_std_mean'))} | {fmt(g('global','interclass_std_mean'))} | {fmt(g('vgap','interclass_std_mean'))} |")
    L += ["", "## Failure / collapse flags (M8 definitions)", ""]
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
    tot = sum(x["training_seconds"] for x in pr_rows)
    L += ["", "## Execution, parameters, runtime", "",
          "* Stage-1 route: independent two-stage training for 15/15 (M8 resume states deleted; exact epoch-11 state unavailable).",
          f"* Stage-1 context bit-identical to the saved M8 Stage-1 record in {sum(repl.values())}/15 conditions (integrity check).",
          "* Image presentations: Stage 1 = 3,720, Stage 2 = 14,880, total = 18,600. Optimizer updates: Stage 1 = 3,720, "
          "Stage 2 = 3,720 (−75% vs per-image), total = 7,440. Reused = 0.",
          "* Trainable: Stage 1 = 3,072; Stage 2 = 1,785,216; total unique = 1,788,288; additional = 0.",
          f"* Training time total {tot / 60:.1f} min; peak training GPU allocation {max(x['peak_train_gpu_allocated_mib'] for x in pr_rows):.0f} MiB; "
          f"evaluation total {sum(x['evaluation_seconds'] for x in pr_rows):.0f} s. The GPU was shared with other processes during "
          "this experiment, so wall-clock times are inflated relative to an idle GPU.",
          f"* Amendments: {len(man.get('amendments', []))}" + "".join(f"; {a['id']}: {a['reason']}" for a in man.get("amendments", [])), ""]
    (M.EXP / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
