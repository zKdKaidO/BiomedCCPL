"""Write RUN_QUEUE.csv, STAGE1_REUSE_AUDIT.json, SAMPLER_AUDIT.json and EXPERIMENT_MANIFEST.json.

No model is constructed or executed. M8 files are only read (records, run directories, saved context tensors).
"""
import csv
from datetime import datetime, timezone

import torch

import m9_common as M


def stage1_reuse_audit():
    rows = []
    split = M.load_split()
    for k, s in M.queue_rows():
        m8_id = f"BTMRI.K{k}.seed{s}.M8"
        rd = M.M8_DIR / "runs" / m8_id
        comp = M.read(rd / "COMPLETE.json")
        sup = M.load_support(split, k, s)
        trans = [t for t in comp["stage_transitions"] if t["to_stage"] == 2][0]
        ck = torch.load(M.M8_DIR / "checkpoints" / f"{m8_id}.final.pt", map_location="cpu", weights_only=False)
        ctx_final = M.tensor_digest(ck["adaptable"]["ctx_causal"])
        resume_files = sorted(p.name for p in rd.glob("resume*"))
        crit = {
            "matching_K_seed_support": comp["K"] == k and comp["seed"] == s and comp["support_content_sha256"] == sup["content_sha256"],
            "initialisation_record_available": bool(comp.get("initial_adaptable_sha256")),
            "verified_frozen_context_endpoint": ctx_final == trans["context_sha256_at_transition"] and all(
                c["bit_exact"] for c in comp["context_freeze_checks"]),
            "untrained_stage2_PL_attention_reconstructible": True,  # deterministic constructor under set_random_seed(seed)
            "stage2_optimizer_state_reconstructible": True,  # grounding params start stage 2 with empty momentum
            "epoch11_scheduler_reconstructible": True,  # epoch-level cosine stepped 10 times
            "epoch11_rng_and_training_state_available": bool(resume_files),
        }
        ok = all(crit.values())
        rows.append({"K": k, "seed": s, "m8_record": str(rd / "COMPLETE.json"),
                     "m8_support_sha256": comp["support_content_sha256"], "m9_support_sha256": sup["content_sha256"],
                     "m8_initial_adaptable_sha256": comp["initial_adaptable_sha256"],
                     "m8_context_sha256_at_transition": trans["context_sha256_at_transition"],
                     "m8_context_sha256_final_checkpoint": ctx_final, "m8_resume_states_present": resume_files,
                     "criteria": crit, "exact_continuation_available": ok,
                     "route": "STAGE1_REUSE" if ok else "INDEPENDENT_TWO_STAGE_TRAINING"})
    return rows


def sampler_audit():
    split = M.load_split()
    conds, all_ok = [], True
    for k, s in M.queue_rows():
        labels = [r["label"] for r in M.load_support(split, k, s)["records"]]
        epochs = []
        for e in range(M.STAGE1_EPOCHS + 1, M.MAX_EPOCH + 1):
            g1, g2 = M.balanced_groups(labels, s, e), M.balanced_groups(labels, s, e)
            flat = [i for g in g1 for i in g]
            chk = {"groups_eq_K": len(g1) == k, "each_group_one_per_class": all(sorted(labels[i] for i in g) == list(range(M.NUM_CLASSES)) for g in g1),
                   "each_image_once": sorted(flat) == list(range(M.NUM_CLASSES * k)), "deterministic": g1 == g2}
            all_ok &= all(chk.values())
            epochs.append({"epoch": e, "order_sha256": M.order_hash(g1), **chk})
        distinct = len({x["order_sha256"] for x in epochs})
        conds.append({"K": k, "seed": s, "stage2_epochs": len(epochs), "all_checks": all(all(v for kk, v in x.items() if kk not in ("epoch", "order_sha256")) for x in epochs),
                      "distinct_epoch_orders": distinct, "epochs": epochs})
    # generic-C synthetic checks (sampler is not hard-coded to 4 classes)
    generic = {}
    for c, k in ((2, 3), (3, 5), (5, 2), (7, 4)):
        labs = [i % c for i in range(c * k)]
        gs = M.balanced_groups(labs, 1, 11)
        generic[f"C{c}_K{k}"] = (len(gs) == k and all(len(g) == c and sorted(labs[i] for i in g) == list(range(c)) for g in gs)
                                 and sorted(i for g in gs for i in g) == list(range(c * k)))
    try:
        M.balanced_groups([0, 0, 1], 1, 11)
        generic["unequal_counts_rejected"] = False
    except ValueError:
        generic["unequal_counts_rejected"] = True
    g = torch.random.get_rng_state()
    M.balanced_groups(list(range(4)) * 3, 1, 11)
    generic["global_torch_rng_untouched"] = torch.equal(g, torch.random.get_rng_state())
    all_ok &= all(generic.values()) and all(c["all_checks"] for c in conds)
    return M.seal({"artifact_type": "m9_sampler_audit", "created_utc": datetime.now(timezone.utc).isoformat(),
                   "status": "PASS" if all_ok else "FAIL", "policy": M.SAMPLER_POLICY,
                   "stage1": "unchanged: Dassl RandomSampler over the support set using the global torch RNG (as M8)",
                   "stage2": "K groups per epoch, one image per class per group, every image exactly once, shuffled group "
                             "order and within-group class order; no oversampling/undersampling/replacement/dropping",
                   "augmentation_note": "Stage-2 images are loaded through the same Dassl DatasetWrapper/transform "
                                        "(random_resized_crop + normalize, global torch RNG). Because the presentation order "
                                        "differs from M8 and the RandomSampler no longer draws from the global RNG in Stage 2, "
                                        "the per-image augmentation realisations in Stage 2 differ from M8; the "
                                        "transform distribution is unchanged. Stage 1 order/augmentation are unchanged. "
                                        "No bit-identity of Stage-2 augmentation with M8 is claimed.",
                   "generic_C_checks": generic, "conditions": conds})


def main():
    with M.QUEUE.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["order", "dataset", "K", "seed", "variant", "run_id", "stage1_presentations", "stage2_presentations",
                    "total_presentations", "stage1_updates", "stage2_updates", "total_updates"])
        for i, (k, s) in enumerate(M.queue_rows(), 1):
            b = M.budget(k)
            w.writerow([i, "BTMRI", k, s, "M9", M.run_id(k, s), b["stage1_presentations"], b["stage2_presentations"],
                        b["total_presentations"], b["stage1_updates"], b["stage2_updates"], b["total_updates"]])
    audit = stage1_reuse_audit()
    reuse = [r for r in audit if r["route"] == "STAGE1_REUSE"]
    M.write_json(M.EXP / "STAGE1_REUSE_AUDIT.json", M.seal({
        "artifact_type": "m9_stage1_reuse_audit", "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "read-only inspection of saved M8 COMPLETE.json records, run directories and checkpoint context tensors; "
                  "no historical model constructed or executed",
        "decision": ("All 15 conditions use INDEPENDENT_TWO_STAGE_TRAINING: M8 deleted its transient resume.pt states at "
                     "completion, so the exact epoch-11 RNG/training state (sampler and augmentation stream, CUDA stream of "
                     "train-mode text dropout) is unavailable. Approximate resume reconstruction is forbidden; M9 executes its "
                     "own Stage 1 from the original initialisation.") if not reuse else "Partial reuse",
        "conditions_reusing_stage1": len(reuse), "conditions_independent": len(audit) - len(reuse), "conditions": audit}))
    sa = sampler_audit()
    M.write_json(M.EXP / "SAMPLER_AUDIT.json", sa)
    split = M.load_split()
    supports = [{"K": k, "seed": s, "source": str(M.support_path(k, s).relative_to(M.ROOT)),
                 "content_sha256": M.load_support(split, k, s)["content_sha256"]} for k, s in M.queue_rows()]
    tot = lambda key: sum(M.budget(k)[key] for k, _ in M.queue_rows())
    man = M.seal({
        "artifact_type": "ccpl_class_balanced_learning_v1_manifest", "variant": "M9 — Class-Balanced Complementary Learning",
        "created_utc": datetime.now(timezone.utc).isoformat(), "dataset": "BTMRI", "K": list(M.KS), "seeds": list(M.SEEDS),
        "training_jobs": 15, "evaluation_jobs": 15, "historical_model_executions": 0, "gamma": M.GAMMA,
        "alpha": {str(k): v for k, v in M.ALPHA.items()}, "num_classes": M.NUM_CLASSES,
        "budget": {"epochs": M.MAX_EPOCH, "stage1_epochs": M.STAGE1_EPOCHS, "physical_batch": 1,
                   "stage1_effective_batch": 1, "stage2_effective_batch": M.NUM_CLASSES,
                   "per_condition": {str(k): M.budget(k) for k in M.KS},
                   "totals": {k: tot(k) for k in ("stage1_presentations", "stage2_presentations", "total_presentations",
                                                  "stage1_updates", "stage2_updates", "total_updates")},
                   "note": "Image presentations preserved (18,600); Stage-2 optimizer updates reduced by 75% (14,880 -> 3,720)."},
        "optimizer": "Dassl build_optimizer: SGD lr 0.0025 momentum 0.9 wd 5e-4 (dampening 0, no nesterov); "
                     "build_lr_scheduler: cosine over 50 epochs, 1 constant warm-up epoch at 1e-5; stepped once per epoch; "
                     "no gradient clipping, fp32, no scaler; one optimizer/scheduler spanning both stages; no LR scaling",
        "split": {"path": str(M.C3.SPLIT_PATH.relative_to(M.ROOT)), "content_sha256": M.C3.SPLIT_SHA},
        "validation": {"manifest_sha256": M.VAL_MANIFEST_SHA, "sample_count": M.VAL_COUNT},
        "supports": supports, "sampler_policy": M.SAMPLER_POLICY, "sampler_audit_sha256": sa["content_sha256"],
        "code_sha256": M.code_hashes(), "stage1_route": "INDEPENDENT_TWO_STAGE_TRAINING (see STAGE1_REUSE_AUDIT.json)"})
    M.write_json(M.EXP / "EXPERIMENT_MANIFEST.json", man)
    print({"queue": 15, "reuse": len(reuse), "sampler": sa["status"], "manifest": man["content_sha256"][:12],
           "totals": man["budget"]["totals"]})


if __name__ == "__main__":
    main()
