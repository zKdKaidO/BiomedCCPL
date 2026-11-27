"""Audit + aggregate the 15 M5 runs from persisted artifacts only (no model execution).
Identity with M3 (initial tensors, augmentation stream, support) is checked against M3's sealed
COMPLETE.json records; no historical metric is read."""
import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kg_common as G  # noqa: E402
from kg_common import PE  # noqa: E402

EV = G.EXP / "evaluation"
CLS = PE.CLASSNAMES


def wcsv(name, rows):
    with (G.EXP / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ev = G.read(EV / "raw" / "eval_results.json")
    man = G.read(G.BANK_MANIFEST)
    disc, runs, ep_rows, kn_rows = [], [], [], []
    for k, seed in G.queue_rows():
        rid = G.run_id(k, seed)
        c = G.read(G.RUNS / rid / "COMPLETE.json")
        m3 = PE.read(PE.RUNS / PE.run_id(k, seed, "M3") / "COMPLETE.json")
        steps = [json.loads(x) for x in (G.RUNS / rid / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        S, T = 4 * k, 200 * k
        tr = c["stage_transitions"]
        e = ev["runs"][rid]
        s1 = [s for s in steps if s["stage"] == 1]
        checks = {
            "seal": G.seal(c) == c,
            "checkpoint_sha": G.sha_file(G.CKPTS / f"{rid}.final.pt") == c["checkpoint_sha256"] == e["checkpoint_sha256"],
            "identity": (c["dataset"], c["K"], c["seed"], c["variant"]) == ("BTMRI", k, seed, "M5"),
            "steps_200K": c["optimizer_steps"] == T and [s["step"] for s in steps] == list(range(1, T + 1)),
            "stage1_40K_stage2_160K": len(s1) == 40 * k and sum(s["stage"] == 2 for s in steps) == 160 * k,
            "finite_losses": all(math.isfinite(s["loss_total"]) for s in steps)
            and all(math.isfinite(s["loss_sccm"]) and math.isfinite(s["loss_kdsp"]) for s in s1),
            "medical_terms_stage1_only": all("loss_sccm" in s for s in s1) and not any("loss_sccm" in s for s in steps if s["stage"] == 2),
            "nonempty_teacher_selection": min(s["retained_min"] for s in s1) >= 1,
            "params": c["adaptable_parameters"] == e["adaptable_parameters"] == G.EXPECTED_PARAMS["total"],
            "transitions": [(t["epoch"], t["to_stage"], t["trainable_parameters"], t["global_step"], t["knowledge_enabled"]) for t in tr]
            == [(1, 1, 3072, 0, True), (11, 2, 1785216, 10 * S, False)],
            "context_frozen_stage2": tr[1]["context_sha256_at_transition"] == c["final_context_sha256"],
            "init_identical_to_m3": c["initial_adaptable_sha256"] == m3["initial_adaptable_sha256"],
            "augmentation_stream_identical_to_m3": c["data_stream_sha256"] == m3["data_stream_sha256"],
            "support_identical_to_m3": c["support_content_sha256"] == m3["support_content_sha256"],
            "bank_fixed": c["medical_bank_embeddings_sha256"] == man["embeddings_tensor_sha256"],
            "lr_not_restarted": steps[10 * S]["lr"] > 1e-5 and all(a["lr"] >= b["lr"] for a, b in zip(steps[S:], steps[S + 1:])),
            "inference_m3_no_bank": e["alpha_inference"] == PE.ALPHA[k] and e["grounding_enabled"] is True and G.read(EV / "predictions" / f"{rid}.json")["medical_bank_loaded"] is False,
            "no_val_test_in_training": c["test_access"] is False and c["validation_access"] is False,
            "resumed_from_epoch_0": c["resumed_from_epoch"] == 0,
        }
        disc += [f"{rid}: {n}" for n, ok in checks.items() if not ok]
        by_ep = {}
        for s in steps:
            by_ep.setdefault(s["epoch"], []).append(s)
        for ep, ss in sorted(by_ep.items()):
            mean = lambda key: st.mean(x[key] for x in ss)  # noqa: E731
            ep_rows.append({"run_id": rid, "K": k, "seed": seed, "epoch": ep, "stage": ss[0]["stage"],
                            "loss_total": mean("loss_total"), "loss_ce": mean("loss_ce"), "loss_sar": mean("loss_sar"),
                            "loss_sccm": mean("loss_sccm") if ss[0]["stage"] == 1 else "",
                            "loss_kdsp": mean("loss_kdsp") if ss[0]["stage"] == 1 else "",
                            "train_acc": mean("acc"), "lr": ss[-1]["lr"], "optimizer_steps_cum": ss[-1]["step"]})
            if ss[0]["stage"] == 1:
                ce, sar, sc, kd = mean("loss_ce"), mean("loss_sar"), mean("loss_sccm"), mean("loss_kdsp")
                tot = ce + sar + G.LAMBDA_SCCM * sc + G.LAMBDA_KDSP * kd
                pcs = [st.mean(x["retained_per_class"][j] for x in ss) for j in range(4)]
                kn_rows.append({"run_id": rid, "K": k, "seed": seed, "epoch": ep, "loss_ce": ce, "loss_sar": sar,
                                "loss_sccm": sc, "loss_kdsp": kd, "weighted_sccm": G.LAMBDA_SCCM * sc,
                                "weighted_kdsp": G.LAMBDA_KDSP * kd, "loss_total": mean("loss_total"),
                                "share_ce": ce / tot, "share_sar": sar / tot, "share_sccm": G.LAMBDA_SCCM * sc / tot,
                                "share_kdsp": G.LAMBDA_KDSP * kd / tot,
                                "retained_mean_of_6": mean("retained_mean"), "retained_min": min(x["retained_min"] for x in ss),
                                **{f"retained_{CLS[j].split()[0]}": pcs[j] for j in range(4)},
                                "teacher_train_acc": mean("teacher_acc"), "student_train_acc": mean("acc")})
        m = e["metrics"]
        last5_ce = st.mean(x["loss_ce"] for x in steps if x["epoch"] > 45)
        top_share = max(sum(r[j] for r in m["confusion_matrix"]) for j in range(4)) / m["sample_count"]
        runs.append({"run_id": rid, "K": k, "seed": seed, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                     "balanced_accuracy": m["balanced_accuracy"], "final5_epoch_train_ce": last5_ce,
                     "max_predicted_class_share": top_share, "collapsed": last5_ce >= 1.0 or top_share >= 0.9,
                     "trainable_parameters": c["adaptable_parameters"], "stage1_trainable": tr[0]["trainable_parameters"],
                     "stage2_trainable": tr[1]["trainable_parameters"], "optimizer_steps": c["optimizer_steps"],
                     "training_seconds": c["training_seconds_this_attempt"], "evaluation_seconds": e["evaluation_seconds"],
                     "peak_gpu_mib_training": c["peak_cuda_allocated_bytes"] / 2**20, "checkpoint_sha256": c["checkpoint_sha256"],
                     "confusion_matrix": json.dumps(m["confusion_matrix"]), "per_class": m["per_class"]})

    wcsv("ALL_RUN_METRICS.csv", [{k_: v for k_, v in r.items() if k_ != "per_class"} for r in runs])
    agg = []
    for key in ("accuracy", "macro_f1", "balanced_accuracy"):
        for k in G.KS:
            xs = [r[key] for r in runs if r["K"] == k]
            agg.append({"metric": key, "K": k, "seed1": xs[0], "seed2": xs[1], "seed3": xs[2], "mean": st.mean(xs), "sample_sd": st.stdev(xs), "n": 3})
        allx = [r[key] for r in runs]
        agg.append({"metric": key, "K": "ALL_15", "seed1": "", "seed2": "", "seed3": "", "mean": st.mean(allx), "sample_sd": st.stdev(allx), "n": 15})
        agg.append({"metric": key, "K": "MEAN_WITHIN_K_SD", "seed1": "", "seed2": "", "seed3": "",
                    "mean": st.mean(a["sample_sd"] for a in agg if a["metric"] == key and isinstance(a["K"], int)), "sample_sd": "", "n": 5})
    wcsv("AGGREGATED_METRICS.csv", agg)
    wcsv("PER_CLASS_METRICS.csv", [{"run_id": r["run_id"], "K": r["K"], "seed": r["seed"], "class_id": p["class_id"],
                                    "class_name": CLS[p["class_id"]], "n": p["n"], "precision": p["precision"],
                                    "recall": p["recall"], "f1": p["f1"]} for r in runs for p in r["per_class"]])
    wcsv("TRAINING_BEHAVIOR.csv", ep_rows)
    wcsv("KNOWLEDGE_SUPERVISION.csv", kn_rows)
    prt = [{"run_id": r["run_id"], "K": r["K"], "seed": r["seed"], "trainable_parameters": r["trainable_parameters"],
            "stage1_trainable": r["stage1_trainable"], "stage2_trainable": r["stage2_trainable"], "optimizer_steps": r["optimizer_steps"],
            "training_seconds": r["training_seconds"], "seconds_per_step": r["training_seconds"] / r["optimizer_steps"],
            "evaluation_seconds": r["evaluation_seconds"], "peak_gpu_mib_training": r["peak_gpu_mib_training"]} for r in runs]
    prt.append({"run_id": "TOTAL", "K": "", "seed": "", "trainable_parameters": G.EXPECTED_PARAMS["total"], "stage1_trainable": 3072,
                "stage2_trainable": 1785216, "optimizer_steps": sum(r["optimizer_steps"] for r in runs),
                "training_seconds": sum(r["training_seconds"] for r in runs),
                "seconds_per_step": sum(r["training_seconds"] for r in runs) / sum(r["optimizer_steps"] for r in runs),
                "evaluation_seconds": sum(r["evaluation_seconds"] for r in runs),
                "peak_gpu_mib_training": max(r["peak_gpu_mib_training"] for r in runs)})
    wcsv("PARAMETER_RUNTIME.csv", prt)
    kn_by_k = [{"K": k, **{key: st.mean(r[key] for r in kn_rows if r["K"] == k) for key in
                           ("loss_ce", "loss_sar", "loss_sccm", "loss_kdsp", "share_sccm", "share_kdsp", "retained_mean_of_6")},
                "retained_min": min(r["retained_min"] for r in kn_rows if r["K"] == k),
                "sccm_epoch1": st.mean(r["loss_sccm"] for r in kn_rows if r["K"] == k and r["epoch"] == 1),
                "sccm_epoch10": st.mean(r["loss_sccm"] for r in kn_rows if r["K"] == k and r["epoch"] == 10)} for k in G.KS]
    summary = {"status": "PASS" if not disc else "DISCREPANCIES", "validated_runs": len(runs), "discrepancies": disc,
               "collapsed_runs": [r["run_id"] for r in runs if r["collapsed"]],
               "collapse_rule": "final-5-epoch mean train CE >= 1.0 (chance ln4 = 1.386) or >= 90% of validation predictions in one class",
               "knowledge_supervision_by_K": kn_by_k, "historical_models_executed": 0, "test_access": False}
    G.write_json(EV / "raw" / "analysis_summary.json", summary)
    print(json.dumps(summary, indent=1))
    for a in agg:
        print(a)


if __name__ == "__main__":
    main()
