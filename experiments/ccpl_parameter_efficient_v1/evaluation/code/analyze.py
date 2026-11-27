"""Artifact audit + metric aggregation + matched comparisons. Reads existing artifacts only.

Inputs: experiment artifacts (COMPLETE.json, train_metrics.jsonl, checkpoints via the inference
results), evaluation/raw/inference_results.json, historical M0 Gate5 validation predictions.
Outputs: CSV/JSON tables in evaluation/. Nothing outside evaluation/ is written.
"""
import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

EVAL = Path(__file__).resolve().parents[1]
EXP = EVAL.parent
sys.path.insert(0, str(EXP))
import pe_common as C  # noqa: E402

from tools.full_validation_protocol import metrics_from_predictions  # noqa: E402

KS, SEEDS, VARS = C.KS, C.SEEDS, C.VARIANTS
PARAMS = {"M0": 14782464, "M1": 7692288, "M2": 1788288, "M3": 1788288}
METRICS = ("accuracy", "macro_f1", "balanced_accuracy")
CLASSES = C.CLASSNAMES


def wcsv(name, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with (EVAL / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("NA" if r.get(k) is None else r.get(k)) for k in fields})


def sd(xs):
    return st.stdev(xs) if len(xs) >= 2 else None


def load_metrics_jsonl(path):
    by_step = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_step[r["step"]] = r  # resumed runs: keep the last record per step
    return [by_step[s] for s in sorted(by_step)]


def epoch_means(recs):
    ep = defaultdict(list)
    for r in recs:
        ep[r["epoch"]].append(r)
    out = {}
    for e, rs in sorted(ep.items()):
        out[e] = {k: st.mean(r[k] for r in rs) for k in ("loss_total", "loss_ce", "loss_sar", "acc")}
        out[e]["n"] = len(rs)
    return out


def main():
    inf = C.read(EVAL / "raw/inference_results.json")
    base = C.read(EXP / "BASELINE_REFERENCE.json")
    manifest_doc = C.read(EVAL / "predictions/EVALUATION_MANIFEST.json")
    mhash = manifest_doc["evaluation_manifest_sha256"]
    split = C.load_split()
    val_labels = [r["label"] for r in split["partitions"]["val"]]
    queue = {r["run_id"]: r for r in csv.DictReader((EXP / "RUN_QUEUE.csv").open(encoding="utf-8"))}
    status = C.read(EXP / "STATUS.json")
    preflight = C.read(EXP / "PREFLIGHT_REPORT.json")
    manifest = C.read(EXP / "EXPERIMENT_MANIFEST.json")
    pinned = None

    discrepancies, audit = [], {}
    run_rows, perclass_rows, behavior_rows, runtime_rows = [], [], [], []
    lr_seq, comp_all = {}, {}

    # ------------------------------------------------------------ audit 45 runs
    for k in KS:
        for seed in SEEDS:
            for v in VARS:
                rid = C.run_id(k, seed, v)
                comp = C.read(C.RUNS / rid / "COMPLETE.json")
                comp_all[rid] = comp
                ir = inf["runs"][rid]
                q = queue[rid]
                recs = load_metrics_jsonl(C.RUNS / rid / "train_metrics.jsonl")
                lr_seq[rid] = [r["lr"] for r in recs]
                total = 200 * k
                sup = C.load_support(split, k, seed)
                pair = next(p for p in base["pairs"] if p["K"] == k and p["seed"] == seed)
                enc = comp["encoder_identity"]
                pinned = pinned or enc
                finite = all(math.isfinite(r[x]) for r in recs for x in ("loss_total", "loss_ce", "loss_sar"))
                chk = {
                    "complete_seal_valid": C.seal(comp) == comp,
                    "identity_dataset_K_seed_variant": (comp["dataset"] == "BTMRI" and comp["K"] == k and comp["seed"] == seed
                                                        and comp["variant"] == v and q["dataset"] == "BTMRI"
                                                        and int(q["K"]) == k and int(q["seed"]) == seed and q["variant"] == v),
                    "optimizer_steps_200K": comp["optimizer_steps"] == total == int(q["optimizer_steps"]),
                    "metrics_log_steps_complete": [r["step"] for r in recs] == list(range(1, total + 1)),
                    "epochs_50": comp["epochs"] == 50 and comp["data_stream_epochs"] == 50,
                    "finite_training_losses": finite,
                    "checkpoint_sha256_matches": ir["checkpoint_sha256"] == comp["checkpoint_sha256"],
                    "checkpoint_tensor_digest_matches": ir["final_adaptable_sha256_recomputed"] == comp["final_adaptable_sha256"],
                    "checkpoint_tensors_finite": ir["final_tensors_finite"],
                    "adaptable_parameter_count": (comp["adaptable_parameters"] == PARAMS[v] == sum(
                        math.prod(s) for s in ir["final_tensor_shapes"].values())),
                    "checkpoint_meta_identity": (ir["checkpoint_meta"]["run_id"] == rid
                                                 and ir["checkpoint_meta"]["optimizer_steps"] == total),
                    "prediction_file_bound_to_checkpoint": ir["prediction_file_checkpoint_sha256"] == comp["checkpoint_sha256"],
                    "frozen_backbone_identity": (enc == pinned and enc["model_revision"].startswith("9f341de")
                                                 and enc["weights_sha256"].startswith("52cc993c")),
                    "support_manifest_matches": (comp["support_content_sha256"] == sup["content_sha256"]
                                                 == pair["new_support_content_sha256"]),
                    "split_matches": comp["split_content_sha256"] == C.SPLIT_SHA,
                    "no_val_test_access_during_training": comp["test_access"] is False and comp["validation_access"] is False,
                }
                for name, ok in chk.items():
                    if not ok:
                        discrepancies.append({"run_id": rid, "check": name})
                audit[rid] = {"checks": chk}

                m = ir["metrics"]
                run_rows.append({"run_id": rid, "dataset": "BTMRI", "K": k, "seed": seed, "variant": v,
                                 "accuracy_pct": m["accuracy"], "macro_f1_pct": m["macro_f1"],
                                 "balanced_accuracy_pct": m["balanced_accuracy"], "n_val": m["sample_count"],
                                 "trainable_params": PARAMS[v], "optimizer_steps": comp["optimizer_steps"],
                                 "training_seconds": comp["training_seconds_this_attempt"],
                                 "peak_cuda_allocated_mib": comp["peak_cuda_allocated_bytes"] / 2**20,
                                 "evaluation_seconds": ir["evaluation_seconds"], "source": "new_checkpoint_inference",
                                 "checkpoint_sha256": comp["checkpoint_sha256"], "evaluation_manifest_sha256": mhash,
                                 "confusion_matrix": json.dumps(m["confusion_matrix"])})
                for pc in m["per_class"]:
                    perclass_rows.append({"run_id": rid, "variant": v, "K": k, "seed": seed, "class_id": pc["class_id"],
                                          "class_name": CLASSES[pc["class_id"]], "n": pc["n"],
                                          "precision": pc["precision"], "recall": pc["recall"], "f1": pc["f1"]})
                em = epoch_means(recs)
                last = em[50]
                b = {"run_id": rid, "variant": v, "K": k, "seed": seed,
                     "ce_epoch1": em[1]["loss_ce"], "ce_epoch10": em[10]["loss_ce"], "ce_epoch11": em[11]["loss_ce"],
                     "ce_epoch25": em[25]["loss_ce"], "ce_epoch50": last["loss_ce"],
                     "sar_epoch1": em[1]["loss_sar"], "sar_epoch10": em[10]["loss_sar"], "sar_epoch11": em[11]["loss_sar"],
                     "sar_epoch50": last["loss_sar"],
                     "final_epoch_mean_total_loss": last["loss_total"], "final_epoch_mean_train_acc_pct": last["acc"],
                     "train_acc_epoch10_pct": em[10]["acc"], "train_acc_epoch11_pct": em[11]["acc"],
                     "val_accuracy_pct": m["accuracy"], "train_minus_val_acc_pp": last["acc"] - m["accuracy"],
                     "max_step_loss": max(r["loss_total"] for r in recs)}
                behavior_rows.append(b)
                runtime_rows.append({"run_id": rid, "variant": v, "K": k, "seed": seed, "trainable_params": PARAMS[v],
                                     "optimizer_steps": comp["optimizer_steps"],
                                     "training_seconds": comp["training_seconds_this_attempt"],
                                     "seconds_per_step": comp["training_seconds_this_attempt"] / comp["optimizer_steps"],
                                     "peak_cuda_allocated_mib": comp["peak_cuda_allocated_bytes"] / 2**20,
                                     "validation_inference_seconds": ir["evaluation_seconds"],
                                     "resumed_from_epoch": comp["resumed_from_epoch"], "source": "this experiment"})

    # ---- cross-variant checks per (K, seed)
    hist_init = {1: C.read(C.ROOT / "docs/btmri_gate5_v1/initializations/K1.seed1.json"),
                 2: C.read(C.ROOT / "docs/btmri_gate5_multiseed_v1/initializations/K1.seed2.json"),
                 3: C.read(C.ROOT / "docs/btmri_gate5_multiseed_v1/initializations/K1.seed3.json")}
    cross, m3_checks = {}, {}
    for k in KS:
        for seed in SEEDS:
            r = {v: comp_all[C.run_id(k, seed, v)] for v in VARS}
            i = {v: inf["runs"][C.run_id(k, seed, v)] for v in VARS}
            hist_t = hist_init[seed]["tensors"]
            m1_names = list(i["M1"]["final_tensor_digests"])
            c = {"data_stream_identical_M1_M2_M3": len({r[v]["data_stream_sha256"] for v in VARS}) == 1,
                 "support_identical_M1_M2_M3": len({r[v]["support_content_sha256"] for v in VARS}) == 1,
                 "M2_M3_identical_initialisation": r["M2"]["initial_adaptable_sha256"] == r["M3"]["initial_adaptable_sha256"],
                 # M1's recorded initial digest == digest of the historical M0 seed-s init restricted to M1's tensors
                 "M1_init_equals_historical_M0_init_shared_tensors": (
                     all(n in hist_t for n in m1_names)
                     and C.digest({n: hist_t[n] for n in m1_names}) == r["M1"]["initial_adaptable_sha256"]),
                 "M2_lr_schedule_equals_M1": lr_seq[C.run_id(k, seed, "M2")] == lr_seq[C.run_id(k, seed, "M1")]}
            cross[f"K{k}.seed{seed}"] = c
            for name, ok in c.items():
                if not ok:
                    discrepancies.append({"run_id": f"K{k}.seed{seed}", "check": name})
            # ---- M3 stage checks
            rid = C.run_id(k, seed, "M3")
            comp3, inf3 = r["M3"], i["M3"]
            tr = comp3["m3_stage_transitions"]
            recs = load_metrics_jsonl(C.RUNS / rid / "train_metrics.jsonl")
            total, s1 = 200 * k, 40 * k
            # Initial context / prototype-learner digests = historical M0 seed init (valid because the M1 check above
            # proves the shared construction RNG path; ctx and prototype learners are built before the attention module).
            init_d, fin_d = hist_t, inf3["final_tensor_digests"]
            protos = [n for n in fin_d if n.startswith("prototype_learner.")]
            m3 = {
                "two_transitions_recorded": len(tr) == 2 and tr[0]["to_stage"] == 1 and tr[1]["to_stage"] == 2,
                "stage1_starts_step0_with_3072_trainable": tr[0]["global_step"] == 0 and tr[0]["trainable_parameters"] == 3072
                and tr[0]["grounding_enabled"] is False,
                "stage1_consumed_exactly_20pct": tr[1]["global_step"] == s1 and s1 / total == 0.2,
                "stage2_1785216_trainable_grounding_on": tr[1]["trainable_parameters"] == 1785216 and tr[1]["grounding_enabled"],
                "per_step_stage_labels": all(rr["stage"] == (1 if rr["step"] <= s1 else 2) for rr in recs),
                "context_updated_in_stage1": tr[1]["context_sha256_at_transition"] != init_d["ctx_causal"],
                "context_frozen_throughout_stage2": fin_d["ctx_causal"] == tr[1]["context_sha256_at_transition"],
                "stage2_updated_every_prototype_learner_tensor": all(fin_d[n] != init_d[n] for n in protos),
                "stage2_updated_bottleneck_attention_(zero-init_biases_now_nonzero)": all(inf3["bottleneck_bias_nonzero"].values())
                and len(inf3["bottleneck_bias_nonzero"]) == 12,
                "lr_schedule_not_restarted_equals_M2": lr_seq[rid] == lr_seq[C.run_id(k, seed, "M2")],
                "first_stage2_lr_is_cosine_epoch11_not_warmup": (
                    recs[s1]["lr"] == lr_seq[C.run_id(k, seed, "M2")][s1] and recs[s1]["lr"] > 1e-5
                    and recs[s1]["lr"] <= recs[s1 - 1]["lr"]),
            }
            # Stage-1 grounding freeze is not snapshotted: evidence = recorded trainable count (3072) + preflight check 5.
            m3["stage1_only_context_trainable_(recorded_count+preflight_check5)"] = (
                tr[0]["trainable_parameters"] == 3072 and preflight["checks"]["5_M3_stage1_updates_only_context"])
            m3_checks[rid] = m3
            for name, ok in m3.items():
                if not ok:
                    discrepancies.append({"run_id": rid, "check": name})

    # ------------------------------------------------------------ M0 historical
    m0, compat_rows = {}, []
    for pair in base["pairs"]:
        k, seed = pair["K"], pair["seed"]
        row = {"K": k, "seed": seed, "status": pair["status"], "m0_run_dir": pair.get("run_dir"),
               "m0_checkpoint_sha256": pair.get("checkpoint_sha256"), "support_sha256": pair["new_support_content_sha256"]}
        if pair["status"] != "HISTORICAL_MATCHED_PROTOCOL":
            row.update({"used_in_paired_comparisons": False, "m0_accuracy_pct": None,
                        "reason": "No historical M0 trained on the audited support for this K/seed; M0 not retrained (forbidden)."})
            compat_rows.append(row)
            continue
        rd = Path(pair["run_dir"])
        met = C.read(rd / "metrics.json")
        preds = C.read(rd / "validation-predictions.json")
        re = inf["m0"].get(f"K{k}.seed{seed}")
        ck_sha_now = C.sha_file(Path(pair["checkpoint"]))  # file hash only; no inference
        ids_ok = [p["image_id"] for p in preds] == [m_["image_id"] for m_ in manifest_doc["rows"]]
        labels_ok = [p["label"] for p in preds] == val_labels
        recomputed = metrics_from_predictions(val_labels, [p["prediction"] for p in preds], 4)
        checks = {
            "metrics_seal_valid": C.seal(met) == met,
            "same_split": met["split_content_sha256"] == C.SPLIT_SHA,
            "same_support": met["support_content_sha256"] == pair["new_support_content_sha256"],
            "seed_K_epochs": met["K"] == k and met["seed"] == seed and met["epochs"] == 50 and met["method"] == "E0",
            "checkpoint_sha256_matches_reference": ck_sha_now == pair["checkpoint_sha256"] == met["checkpoint_file_sha256"],
            "same_validation_ids_order_and_labels": ids_ok and labels_ok,
            "stored_metrics_reproduced_from_predictions": (
                abs(recomputed["accuracy"] - met["metrics"]["accuracy"]) < 1e-9
                and abs(recomputed["macro_f1"] - met["metrics"]["macro_f1"]) < 1e-9
                and recomputed["confusion_matrix"] == met["metrics"]["confusion_matrix"]),
            "batch_invariance_recorded_pass": met["batch_invariance"]["status"] == "PASS",
            "no_test_access": met["test_access"] is False,
        }
        if re:
            checks["reinference_matches_stored_predictions"] = (
                re["comparison"]["prediction_mismatches_vs_historical"] == 0 and re["comparison"]["same_image_order"]
                and re["checkpoint_sha256"] == pair["checkpoint_sha256"])
        m0_source = ("RE-EVALUATED (inference-only parity check; identical to stored predictions)" if re
                     else "REUSED historical Gate5 predictions (provenance-verified; not re-evaluated)")
        ok = all(checks.values())
        if not ok:
            discrepancies.append({"run_id": f"M0.K{k}.seed{seed}", "check": [n for n, x in checks.items() if not x]})
        m0[(k, seed)] = {"metrics": recomputed, "training_seconds": met["training_seconds"],
                         "peak": met["peak_cuda_allocated_bytes"], "ok": ok}
        row.update({"used_in_paired_comparisons": ok, "m0_accuracy_pct": recomputed["accuracy"],
                    "m0_macro_f1_pct": recomputed["macro_f1"], "m0_balanced_accuracy_pct": recomputed["balanced_accuracy"],
                    "prediction_source": m0_source,
                    "reinference_max_abs_logit_diff": re["comparison"]["max_abs_logit_difference_vs_historical"] if re else None,
                    "reinference_prediction_mismatches": re["comparison"]["prediction_mismatches_vs_historical"] if re else None,
                    **{f"check_{n}": x for n, x in checks.items()},
                    "reason": "Same audited split, support manifest, resolved config, 50-epoch budget and seed."})
        compat_rows.append(row)
        run_rows.append({"run_id": f"BTMRI.K{k}.seed{seed}.M0", "dataset": "BTMRI", "K": k, "seed": seed, "variant": "M0",
                         "accuracy_pct": recomputed["accuracy"], "macro_f1_pct": recomputed["macro_f1"],
                         "balanced_accuracy_pct": recomputed["balanced_accuracy"], "n_val": recomputed["sample_count"],
                         "trainable_params": PARAMS["M0"], "optimizer_steps": 200 * k,
                         "training_seconds": met["training_seconds"], "peak_cuda_allocated_mib": (met["peak_cuda_allocated_bytes"] / 2**20 if met["peak_cuda_allocated_bytes"] is not None else None),
                         "evaluation_seconds": met["primary_validation_seconds"], "source": "M0 " + m0_source,
                         "checkpoint_sha256": pair["checkpoint_sha256"], "evaluation_manifest_sha256": mhash,
                         "confusion_matrix": json.dumps(recomputed["confusion_matrix"])})
        for pc in recomputed["per_class"]:
            perclass_rows.append({"run_id": f"BTMRI.K{k}.seed{seed}.M0", "variant": "M0", "K": k, "seed": seed,
                                  "class_id": pc["class_id"], "class_name": CLASSES[pc["class_id"]], "n": pc["n"],
                                  "precision": pc["precision"], "recall": pc["recall"], "f1": pc["f1"]})
        runtime_rows.append({"run_id": f"BTMRI.K{k}.seed{seed}.M0", "variant": "M0", "K": k, "seed": seed,
                             "trainable_params": PARAMS["M0"], "optimizer_steps": 200 * k,
                             "training_seconds": met["training_seconds"],
                             "seconds_per_step": met["training_seconds"] / (200 * k),
                             "peak_cuda_allocated_mib": (met["peak_cuda_allocated_bytes"] / 2**20 if met["peak_cuda_allocated_bytes"] is not None else None),
                             "validation_inference_seconds": met["primary_validation_seconds"], "resumed_from_epoch": None,
                             "source": "historical Gate5 (different session; timing not strictly comparable)"})

    # ------------------------------------------------------------ lookup
    val = {}
    for r in run_rows:
        val[(r["variant"], r["K"], r["seed"])] = {"accuracy": r["accuracy_pct"], "macro_f1": r["macro_f1_pct"],
                                                  "balanced_accuracy": r["balanced_accuracy_pct"]}
    matched11 = sorted((k, s) for (k, s), d in m0.items() if d["ok"])

    # ------------------------------------------------------------ aggregates
    agg_rows = []
    for metric in METRICS:
        for v in ("M0",) + VARS:
            row = {"metric": metric, "variant": v, "trainable_params": PARAMS[v]}
            kmeans = []
            for k in KS:
                xs = [val[(v, k, s)][metric] for s in SEEDS if (v, k, s) in val]
                row[f"K{k}_mean"] = st.mean(xs) if xs else None
                row[f"K{k}_sd"] = sd(xs)
                row[f"K{k}_n_seeds"] = len(xs)
                if xs:
                    kmeans.append(st.mean(xs))
            row["mean_over_K"] = st.mean(kmeans) if len(kmeans) == len(KS) else None
            all_x = [val[(v, k, s)][metric] for k in KS for s in SEEDS if (v, k, s) in val]
            row["mean_all_available_runs"] = st.mean(all_x)
            row["n_runs"] = len(all_x)
            row["mean_over_11_matched_conditions"] = st.mean(val[(v, k, s)][metric] for k, s in matched11)
            row["note"] = ("M0: historical, K8/K16 only seed 1 available (n=1, no SD); K-mean mixes 3-seed and 1-seed means"
                           if v == "M0" else "mean ± sample SD over seeds 1-3")
            agg_rows.append(row)
    agg_fields = ["metric", "variant", "trainable_params"] + [f"K{k}_{x}" for k in KS for x in ("mean", "sd", "n_seeds")] + \
                 ["mean_over_K", "mean_all_available_runs", "n_runs", "mean_over_11_matched_conditions", "note"]
    wcsv("AGGREGATED_METRICS.csv", agg_rows, agg_fields)

    # ------------------------------------------------------------ paired comparisons
    comps = [("A", "M1", "M0", "Does removing the non-causal branch improve few-shot accuracy?"),
             ("B", "M2", "M1", "Does 768->128 bottleneck attention preserve or improve accuracy?"),
             ("C", "M3", "M2", "Does two-stage context learning improve over joint training?"),
             ("D", "M2", "M0", "Does the lightweight single-branch architecture outperform the historical baseline?"),
             ("E", "M3", "M0", "Does the complete proposed method outperform the historical baseline?")]
    comp_rows, comp_detail, comp_summary = [], [], {}
    for cid, a, b, q in comps:
        conds = matched11 if "M0" in (a, b) else [(k, s) for k in KS for s in SEEDS]
        d = {mt: [val[(a, k, s)][mt] - val[(b, k, s)][mt] for k, s in conds] for mt in METRICS}
        acc = d["accuracy"]
        wins, ties, losses = sum(x > 0 for x in acc), sum(x == 0 for x in acc), sum(x < 0 for x in acc)
        imax, imin = max(range(len(acc)), key=lambda i: acc[i]), min(range(len(acc)), key=lambda i: acc[i])
        byk = {}
        for k in KS:
            xs = [acc[i] for i, (kk, s) in enumerate(conds) if kk == k]
            byk[k] = (st.mean(xs) if xs else None, len(xs), sum(x > 0 for x in xs), sum(x < 0 for x in xs))
        bys = {}
        for s in SEEDS:
            xs = [acc[i] for i, (k, ss) in enumerate(conds) if ss == s]
            bys[s] = (st.mean(xs) if xs else None, len(xs))
        # per-class recall change
        rec_change = {}
        for c in range(4):
            xs = []
            for k, s in conds:
                ra = next(p["recall"] for p in perclass_rows if p["variant"] == a and p["K"] == k and p["seed"] == s and p["class_id"] == c)
                rb = next(p["recall"] for p in perclass_rows if p["variant"] == b and p["K"] == k and p["seed"] == s and p["class_id"] == c)
                xs.append(100 * (ra - rb))
            rec_change[CLASSES[c]] = (st.mean(xs), sum(x < 0 for x in xs))
        row = {"comparison": cid, "contrast": f"{a} - {b}", "question": q, "n_conditions": len(conds),
               "condition_set": "11 matched (M0 available)" if len(conds) == 11 else "all 15",
               "mean_acc_diff_pp": st.mean(acc), "median_acc_diff_pp": st.median(acc), "sd_acc_diff_pp": sd(acc),
               "wins": wins, "ties": ties, "losses": losses,
               "largest_improvement_pp": acc[imax], "largest_improvement_condition": "K%d.seed%d" % conds[imax],
               "largest_degradation_pp": acc[imin], "largest_degradation_condition": "K%d.seed%d" % conds[imin],
               "mean_macro_f1_diff_pp": st.mean(d["macro_f1"]), "median_macro_f1_diff_pp": st.median(d["macro_f1"]),
               "mean_balanced_acc_diff_pp": st.mean(d["balanced_accuracy"]),
               "median_balanced_acc_diff_pp": st.median(d["balanced_accuracy"]),
               "macro_f1_wins_losses": f"{sum(x > 0 for x in d['macro_f1'])}/{sum(x < 0 for x in d['macro_f1'])}",
               "balanced_acc_wins_losses": f"{sum(x > 0 for x in d['balanced_accuracy'])}/{sum(x < 0 for x in d['balanced_accuracy'])}"}
        for k in KS:
            row[f"K{k}_mean_acc_diff_pp"] = byk[k][0]
            row[f"K{k}_n"] = byk[k][1]
            row[f"K{k}_wins_losses"] = f"{byk[k][2]}/{byk[k][3]}"
        for s in SEEDS:
            row[f"seed{s}_mean_acc_diff_pp"] = bys[s][0]
            row[f"seed{s}_n"] = bys[s][1]
        for cname, (mean_c, nloss) in rec_change.items():
            row[f"recall_diff_pp_{cname.replace(' ', '_')}"] = mean_c
            row[f"recall_drops_{cname.replace(' ', '_')}"] = nloss
        comp_rows.append(row)
        comp_summary[cid] = row
        for i, (k, s) in enumerate(conds):
            comp_detail.append({"comparison": cid, "contrast": f"{a} - {b}", "K": k, "seed": s,
                                f"acc_{a}": val[(a, k, s)]["accuracy"], f"acc_{b}": val[(b, k, s)]["accuracy"],
                                "acc_diff_pp": d["accuracy"][i], "macro_f1_diff_pp": d["macro_f1"][i],
                                "balanced_acc_diff_pp": d["balanced_accuracy"][i],
                                "outcome": "win" if acc[i] > 0 else ("tie" if acc[i] == 0 else "loss")})
    wcsv("MATCHED_COMPARISONS.csv", comp_rows)
    det_fields = ["comparison", "contrast", "K", "seed", "acc_a", "acc_b", "acc_diff_pp", "macro_f1_diff_pp",
                  "balanced_acc_diff_pp", "outcome"]
    det = []
    for r in comp_detail:
        ks = [x for x in r if x.startswith("acc_M")]
        det.append({**{f: r.get(f) for f in det_fields}, "acc_a": r[ks[0]], "acc_b": r[ks[1]]})
    wcsv("MATCHED_COMPARISONS_PER_CONDITION.csv", det, det_fields)

    # ------------------------------------------------------------ per-run, per-class, behavior, runtime, compat
    order = {"M0": 0, "M1": 1, "M2": 2, "M3": 3}
    run_rows.sort(key=lambda r: (order[r["variant"]], r["K"], r["seed"]))
    wcsv("ALL_RUN_METRICS.csv", run_rows)
    perclass_rows.sort(key=lambda r: (order[r["variant"]], r["K"], r["seed"], r["class_id"]))
    wcsv("PER_CLASS_METRICS.csv", perclass_rows)
    wcsv("TRAINING_BEHAVIOR.csv", behavior_rows)
    wcsv("BASELINE_COMPATIBILITY.csv", compat_rows,
         ["K", "seed", "status", "used_in_paired_comparisons", "m0_accuracy_pct", "m0_macro_f1_pct",
          "m0_balanced_accuracy_pct", "prediction_source", "reinference_max_abs_logit_diff",
          "reinference_prediction_mismatches", "m0_run_dir", "m0_checkpoint_sha256", "support_sha256", "reason"]
         + sorted({k for r in compat_rows for k in r if k.startswith("check_")}))

    # parameter / runtime summary
    pr_rows = []
    for v in ("M0",) + VARS:
        rr = [r for r in runtime_rows if r["variant"] == v]
        row = {"variant": v, "trainable_params": PARAMS[v],
               "reduction_vs_M0_pct": 100 * (1 - PARAMS[v] / PARAMS["M0"]),
               "params_ratio_vs_M0": PARAMS[v] / PARAMS["M0"],
               "n_runs": len(rr), "total_training_seconds": sum(r["training_seconds"] for r in rr),
               "max_peak_cuda_allocated_mib": max((r["peak_cuda_allocated_mib"] for r in rr if r["peak_cuda_allocated_mib"] is not None), default=None)}
        for k in KS:
            ks = [r for r in rr if r["K"] == k]
            row[f"K{k}_mean_training_seconds"] = st.mean(r["training_seconds"] for r in ks) if ks else None
            row[f"K{k}_n"] = len(ks)
            pk = [r["peak_cuda_allocated_mib"] for r in ks if r["peak_cuda_allocated_mib"] is not None]; row[f"K{k}_mean_peak_mib"] = st.mean(pk) if pk else None
        row["mean_seconds_per_step"] = st.mean(r["seconds_per_step"] for r in rr)
        acc_row = next(a for a in agg_rows if a["metric"] == "accuracy" and a["variant"] == v)
        row["mean_accuracy_over_11_matched_pct"] = acc_row["mean_over_11_matched_conditions"]
        row["mean_accuracy_all_runs_pct"] = acc_row["mean_all_available_runs"]
        row["frozen_backbone_note"] = "All variants carry the same frozen BiomedCLIP (~196M params); trainable count != model size"
        if v == "M3":
            row["stage1_trainable"] = 3072
            row["stage2_trainable"] = 1785216
        pr_rows.append(row)
    pr_fields = list(pr_rows[0].keys()) + ["stage1_trainable", "stage2_trainable"]
    pr_fields = list(dict.fromkeys(pr_fields))
    wcsv("PARAMETER_RUNTIME_COMPARISON.csv", pr_rows, pr_fields)
    wcsv("RUNTIME_PER_RUN.csv", runtime_rows)

    # ------------------------------------------------------------ validation report
    verified = [rid for rid, a in audit.items() if all(a["checks"].values())
                and all(m3_checks.get(rid, {"x": True}).values())]
    report = C.seal({
        "status": "PASS" if not discrepancies else "DISCREPANCIES_FOUND",
        "experiment": "ccpl_parameter_efficient_v1", "dataset": "BTMRI",
        "status_json_state": status["state"], "status_completed": len(status["completed"]), "status_failed": len(status["failed"]),
        "preflight_status": preflight["status"], "experiment_manifest_content_sha256": manifest.get("content_sha256"),
        "validated_training_runs": len(verified), "runs_total": len(audit),
        "evaluated_new_checkpoints": len(inf["runs"]), "matched_m0_conditions": len(matched11),
        "m0_reevaluated_checkpoints": sorted(inf["m0"]),
        "m0_reused_historical_predictions": [f"K{k}.seed{s}" for k, s in matched11 if f"K{k}.seed{s}" not in inf["m0"]],
        "m0_reevaluation_note": ("eval_runs.py was stopped on user instruction after 8/11 M0 parity checks; the in-memory "
                                 "summary was rebuilt from persisted prediction files and checkpoints by rebuild_summary.py "
                                 "(no inference, no model construction)."),
        "new_training_runs": 0, "test_evaluation_runs": 0,
        "optimizer_constructed_during_evaluation": inf["optimizer_constructed"],
        "evaluation_manifest_sha256": mhash, "validation_sample_count": inf["sample_count"],
        "split_content_sha256": C.SPLIT_SHA, "frozen_encoder": pinned,
        "evaluation_batch_invariance_spot_checks": {rid: r["batch_invariance"] for rid, r in inf["runs"].items() if r["batch_invariance"]},
        "per_run_checks": audit, "cross_variant_checks": cross, "m3_stage_checks": m3_checks,
        "m3_stage1_freeze_evidence_note": ("Grounding tensors are not snapshotted at the stage transition. Stage-1 'context only' is "
                                           "supported by the recorded trainable count (3,072) at stage-1 entry, per-step stage labels, "
                                           "requires_grad masking + SGD skipping grad=None parameters, and preflight check 5 "
                                           "(observed update mask). Context freeze in stage 2 IS verified bit-exactly "
                                           "(final context digest == digest at transition)."),
        "discrepancies": discrepancies,
    })
    C.write_json(EVAL / "VALIDATION_REPORT.json", report)
    C.write_json(EVAL / "raw/analysis_summary.json", {"comparisons": comp_summary, "aggregates": agg_rows,
                                                       "param_runtime": pr_rows, "matched11": matched11})
    print(json.dumps({"status": report["status"], "validated": len(verified), "discrepancies": discrepancies[:20]}, indent=1))


if __name__ == "__main__":
    main()
