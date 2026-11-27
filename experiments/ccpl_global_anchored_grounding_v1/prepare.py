"""Write RUN_QUEUE.csv, EXPERIMENT_MANIFEST.json and the Stage-1 reuse audit (read-only M3 records).

No model is constructed or executed. M3 checkpoints are opened only to hash saved context tensors.
"""
import csv
from datetime import datetime, timezone

import torch

import m8_common as M


def stage1_reuse_audit():
    rows = []
    for k, s in M.queue_rows():
        m3_id = f"BTMRI.K{k}.seed{s}.M3"
        rd = M.M3_DIR / "runs" / m3_id
        comp = M.read(rd / "COMPLETE.json")
        split = M.load_split()
        sup = M.load_support(split, k, s)
        trans = [t for t in comp["m3_stage_transitions"] if t["to_stage"] == 2][0]
        ck = torch.load(M.M3_DIR / "checkpoints" / f"{m3_id}.final.pt", map_location="cpu", weights_only=False)
        ctx_final = M.tensor_digest(ck["adaptable"]["ctx_causal"])
        resume_files = sorted(p.name for p in rd.glob("resume*"))
        crit = {
            "matching_K_seed_support": comp["K"] == k and comp["seed"] == s
                                       and comp["support_content_sha256"] == sup["content_sha256"],
            "initialisation_record_available": bool(comp.get("initial_adaptable_sha256")),
            "context_frozen_transition_to_final": ctx_final == trans["context_sha256_at_transition"],
            "untrained_stage2_PL_attention_reconstructible": True,  # deterministic constructor under set_random_seed(seed)
            "stage2_optimizer_state_reconstructible": True,  # M3: grounding params start stage 2 with empty momentum
            "epoch11_scheduler_reconstructible": True,  # epoch-level cosine, 10 steps
            "epoch11_rng_and_augmentation_state_available": bool(resume_files),
        }
        rows.append({"K": k, "seed": s, "m3_record": str(rd / "COMPLETE.json"),
                     "m3_support_sha256": comp["support_content_sha256"], "m8_support_sha256": sup["content_sha256"],
                     "m3_initial_adaptable_sha256": comp["initial_adaptable_sha256"],
                     "m3_context_sha256_at_transition": trans["context_sha256_at_transition"],
                     "m3_context_sha256_final_checkpoint": ctx_final, "m3_resume_states_present": resume_files,
                     "criteria": crit, "exact_stage2_continuation_available": all(crit.values()),
                     "route": "INDEPENDENT_TWO_STAGE_TRAINING" if not all(crit.values()) else "STAGE1_REUSE"})
    return rows


def main():
    M.EXP.mkdir(parents=True, exist_ok=True)
    with M.QUEUE.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["order", "dataset", "K", "seed", "variant", "run_id", "stage1_steps", "stage2_steps", "total_steps"])
        for i, (k, s) in enumerate(M.queue_rows(), 1):
            st = M.steps(k)
            w.writerow([i, "BTMRI", k, s, "M8", M.run_id(k, s), st["stage1"], st["stage2"], st["total"]])

    audit = stage1_reuse_audit()
    reuse = [r for r in audit if r["route"] == "STAGE1_REUSE"]
    M.write_json(M.EXP / "STAGE1_REUSE_AUDIT.json", M.seal({
        "artifact_type": "m8_stage1_reuse_audit", "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "read-only inspection of saved M3 COMPLETE.json records, run directories and checkpoint context "
                  "tensors; no historical model constructed or executed",
        "decision": ("All 15 conditions use INDEPENDENT_TWO_STAGE_TRAINING: M3 deleted its transient resume.pt "
                     "states at completion, so the exact epoch-11 RNG state (CPU augmentation/sampler stream and the "
                     "CUDA stream consumed by the frozen text encoder's train-mode dropout) cannot be restored. "
                     "Simulating the resume is forbidden; M8 therefore executes its own Stage 1 from the original "
                     "initialisation.") if not reuse else "Partial reuse",
        "conditions_reusing_stage1": len(reuse), "conditions_independent": len(audit) - len(reuse),
        "conditions": audit}))

    split = M.load_split()
    supports = []
    for k, s in M.queue_rows():
        sup = M.load_support(split, k, s)
        supports.append({"K": k, "seed": s, "source": str(M.support_path(k, s).relative_to(M.ROOT)),
                         "content_sha256": sup["content_sha256"]})
    man = M.seal({
        "artifact_type": "ccpl_global_anchored_grounding_v1_manifest", "variant": "M8 — Global-Anchored Visual Grounding",
        "created_utc": datetime.now(timezone.utc).isoformat(), "dataset": "BTMRI", "K": list(M.KS),
        "seeds": list(M.SEEDS), "training_jobs": 15, "evaluation_jobs": 15, "historical_model_executions": 0,
        "gamma": M.GAMMA, "alpha": {str(k): v for k, v in M.ALPHA.items()},
        "budget": {"epochs": M.MAX_EPOCH, "stage1_epochs": M.STAGE1_EPOCHS, "batch_size": 1,
                   "steps_per_condition": {str(k): M.steps(k) for k in M.KS},
                   "stage1_total": sum(M.steps(k)["stage1"] for k, _ in M.queue_rows()),
                   "stage2_total": sum(M.steps(k)["stage2"] for k, _ in M.queue_rows()),
                   "total": sum(M.steps(k)["total"] for k, _ in M.queue_rows())},
        "optimizer": "SGD lr 0.0025 momentum 0.9 wd 5e-4; cosine over 50 epochs, 1 constant warm-up epoch at 1e-5; "
                     "epoch-level scheduler; single optimizer/scheduler spanning both stages (no restart)",
        "split": {"path": str(M.C3.SPLIT_PATH.relative_to(M.ROOT)), "content_sha256": M.C3.SPLIT_SHA},
        "validation": {"manifest_sha256": M.VAL_MANIFEST_SHA, "sample_count": M.VAL_COUNT},
        "supports": supports, "code_sha256": M.code_hashes(),
        "stage1_route": "INDEPENDENT_TWO_STAGE_TRAINING (see STAGE1_REUSE_AUDIT.json)"})
    M.write_json(M.EXP / "EXPERIMENT_MANIFEST.json", man)
    print({"queue": 15, "reuse": len(reuse), "manifest": man["content_sha256"]})


if __name__ == "__main__":
    main()
