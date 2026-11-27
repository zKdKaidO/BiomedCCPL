"""Prepare supports, queue, manifest and historical-baseline reference. CPU only, no training."""
import csv
from datetime import datetime, timezone

import pe_common as C
from tools.gate5_data import support_rows

GATE5_OUT = C.ROOT / "outputs/btmri_gate5_v1"
MULTI_OUT = C.ROOT / "outputs/btmri_gate5_multiseed_v1"


def now():
    return datetime.now(timezone.utc).isoformat()


def strip(r):
    return {k: r[k] for k in ("split", "relative_path", "label", "class_name", "file_sha256", "bytes")}


def prepare_supports(split):
    train = split["partitions"]["train"]
    report = []
    # 1) Prove the documented sampler reproduces every existing audited manifest exactly.
    for k in C.KS:
        for s in C.SEEDS:
            p = C.support_path(k, s)
            if p.parent == C.LOCAL_SUPPORTS:
                continue
            existing = C.validate_support(split, C.read(p), k, s)
            regenerated = [strip(r) for r in support_rows(train, k, s)]
            if regenerated != [strip(r) for r in existing["records"]]:
                raise ValueError(f"Sampler does not reproduce existing manifest {p}")
            report.append({"K": k, "seed": s, "source": str(p.relative_to(C.ROOT)), "origin": "EXISTING_AUDITED",
                           "content_sha256": existing["content_sha256"], "regeneration_identical": True})
    # 2) Derive missing K8/K16 seed2/3 manifests with the identical sampler (experiment-local).
    for k in (8, 16):
        for s in (2, 3):
            p = C.support_path(k, s)
            doc = C.seal({
                "artifact_type": "btmri_ccpl_parameter_efficient_v1_support", "K": k, "seed": s,
                "split_content_sha256": split["content_sha256"],
                "sampling": "tools.gate5_data.support_rows: class-wise random.Random(seed).sample after lexicographic "
                            "per-hash representative selection on leakage-filtered Gate5 train; identical to Gate5 "
                            "seed1 and multiseed seed2/3 manifests (regeneration verified)",
                "records": [strip(r) for r in support_rows(train, k, s)],
                "unique_hashes": 4 * k, "patient_uniqueness_verified": False})
            if p.exists():
                if C.read(p) != doc:
                    raise ValueError(f"Existing derived support {p} differs from deterministic regeneration")
            else:
                C.write_json(p, doc, new=True)
            C.validate_support(split, C.read(p), k, s)
            report.append({"K": k, "seed": s, "source": str(p.relative_to(C.ROOT)), "origin": "DERIVED_THIS_EXPERIMENT",
                           "content_sha256": doc["content_sha256"], "regeneration_identical": True})
    return report


def baseline_reference(split, supports):
    sup = {(r["K"], r["seed"]): r["content_sha256"] for r in supports}
    rows = []
    for k in C.KS:
        for s in C.SEEDS:
            if s == 1:
                d = GATE5_OUT / f"K{k}" / "E0" / "seed1"
            else:
                d = MULTI_OUT / f"K{k}" / "E0" / f"seed{s}" / "attempt-001"
            entry = {"K": k, "seed": s, "method": "M0 (Gate5 E0: original BiomedCCPL, semantic MODE=none)",
                     "new_support_content_sha256": sup[(k, s)]}
            m = d / "metrics.json"
            ck = d / "causal_model" / "model.pth.tar-50"
            if m.is_file() and ck.is_file():
                met = C.read(m)
                mismatches = []
                if met.get("support_content_sha256") != sup[(k, s)]:
                    mismatches.append("support")
                if met.get("split_content_sha256") != split["content_sha256"]:
                    mismatches.append("split")
                if met.get("epochs") not in (50, None):
                    mismatches.append("epochs")
                entry.update({
                    "status": "HISTORICAL_MATCHED_PROTOCOL" if not mismatches else "HISTORICAL_NOT_MATCHED",
                    "mismatches": mismatches, "run_dir": str(d), "checkpoint": str(ck),
                    "checkpoint_sha256": C.sha_file(ck), "historical_support_content_sha256": met.get("support_content_sha256"),
                    "historical_split_content_sha256": met.get("split_content_sha256"),
                    "initial_trainable_sha256": met.get("initial_trainable_sha256"),
                    "trainable_parameters": 14782464,
                    "note": "Same audited split, support manifest, resolved config, 50-epoch budget and seed. "
                            "Existing validation outputs are NOT read or used by this task. Re-evaluation of the "
                            "existing checkpoint is possible later without retraining."})
            else:
                entry.update({"status": "HISTORICAL_NOT_MATCHED", "mismatches": ["no_M0_run_on_audited_support"],
                              "note": "No historical M0 exists on the leakage-filtered support for this K/seed. "
                                      "Paper-reproduction M0 runs used the unfiltered official few-shot split and are "
                                      "not support-matched. M0 is NOT retrained."})
            rows.append(entry)
    return C.seal({"artifact_type": "ccpl_parameter_efficient_v1_baseline_reference", "created_utc": now(),
                   "m0_new_training_runs": 0, "pairs": rows,
                   "summary": {st: sum(r["status"] == st for r in rows)
                               for st in ("HISTORICAL_MATCHED_PROTOCOL", "HISTORICAL_NOT_MATCHED")}})


def write_queue():
    rows = C.queue_rows()
    if len(rows) != 45 or any(v == "M0" for _, _, v in rows):
        raise ValueError("Queue must contain exactly 45 M1/M2/M3 jobs")
    with C.QUEUE.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["order", "run_id", "dataset", "K", "seed", "variant", "alpha", "epochs", "optimizer_steps",
                    "m3_stage1_steps", "m3_stage2_steps", "support_path"])
        for i, (k, s, v) in enumerate(rows, 1):
            st = C.steps_per_run(k)
            s1 = C.M3_STAGE1_EPOCHS * 4 * k if v == "M3" else ""
            s2 = st - s1 if v == "M3" else ""
            w.writerow([i, C.run_id(k, s, v), C.DATASET, k, s, v, C.ALPHA[k], C.MAX_EPOCH, st, s1, s2,
                        str(C.support_path(k, s).relative_to(C.ROOT))])
    return rows


def main():
    split = C.load_split()
    supports = prepare_supports(split)
    for k in C.KS:
        C.build_cfg(k, 1)  # protocol cross-check against original YAML
    rows = write_queue()
    base = baseline_reference(split, supports)
    C.write_json(C.EXP / "BASELINE_REFERENCE.json", base)
    code = {p: C.sha_file(C.EXP / p) for p in ("pe_common.py", "pe_model.py", "pe_train.py", "runner.py", "prepare.py",
                                                "preflight.py")}
    code["trainers/biomedccpl.py (working tree, CustomCLIP helpers)"] = C.sha_file(C.ROOT / "trainers/biomedccpl.py")
    code["tools/gate5_data.py"] = C.sha_file(C.ROOT / "tools/gate5_data.py")
    manifest = C.seal({
        "artifact_type": "ccpl_parameter_efficient_v1_manifest", "created_utc": now(),
        "dataset": C.DATASET, "K": list(C.KS), "seeds": list(C.SEEDS), "variants": list(C.VARIANTS),
        "planned_training_runs": len(rows), "m0_training_runs": 0,
        "alpha": {str(k): v for k, v in C.ALPHA.items()},
        "budget": {"epochs": C.MAX_EPOCH, "batch_size": 1, "optimizer_steps_per_run": {str(k): C.steps_per_run(k) for k in C.KS},
                   "m3_stage1_epochs": C.M3_STAGE1_EPOCHS, "m3_stage2_epochs": C.MAX_EPOCH - C.M3_STAGE1_EPOCHS},
        "optimizer": "SGD lr 0.0025 momentum 0.9 wd 5e-4; cosine over 50 epochs, 1 constant warmup epoch at 1e-5; "
                     "scheduler stepped once per epoch (original)",
        "split": {"path": str(C.SPLIT_PATH.relative_to(C.ROOT)), "content_sha256": split["content_sha256"]},
        "supports": supports, "expected_parameters": C.EXPECTED_PARAMS, "code_sha256": code,
        "base_configs": {str(k): {"path": str((C.BASE_CONFIGS / f'K{k}.E0.yaml').relative_to(C.ROOT)),
                                  "sha256": C.sha_file(C.BASE_CONFIGS / f"K{k}.E0.yaml")} for k in C.KS},
        "test_access": False, "validation_access_during_training": False,
        "evaluation": "NOT PERFORMED by this experiment runner; reserved for a separate task"})
    C.write_json(C.EXP / "EXPERIMENT_MANIFEST.json", manifest)
    print({"supports": len(supports), "derived": sum(r["origin"] == "DERIVED_THIS_EXPERIMENT" for r in supports),
           "queue": len(rows), "baseline": base["summary"]})


if __name__ == "__main__":
    main()
