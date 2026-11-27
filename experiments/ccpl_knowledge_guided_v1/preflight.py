"""Lightweight M5 preflight in its own process; the smoke model and throwaway steps are discarded.
No M0-M4 model is executed. Writes PREFLIGHT_REPORT.json and EXPERIMENT_MANIFEST.json."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kg_common as G  # noqa: E402
from kg_common import PE  # noqa: E402
import torch  # noqa: E402


def main():
    from dassl.utils import set_random_seed
    from kg_train import build_model, adaptable_identity, trainable_count, build_optim

    c = {}
    bank, man = G.load_bank()
    c["bank_provenance_and_class_map"] = {
        "source": man["source"]["selected_knowledge_json"], "source_sha256": man["source"]["sha256"],
        "class_map": man["class_map"], "counts": man["description_counts_per_class"], "modality": man["modality"],
        "cache_agreement": man["existing_cache_agreement"],
        "pass": man["class_map"] == {str(i): n for i, n in enumerate(PE.CLASSNAMES)} and man["llm_calls"] == 0
        and all(v >= 3 for v in man["description_counts_per_class"].values())}
    k, seed = 1, 1
    cfg = PE.build_cfg(k, seed)
    set_random_seed(seed)
    model, _ = build_model(cfg, bank)
    init = adaptable_identity(model)
    m3_init = G.read(PE.RUNS / PE.run_id(k, seed, "M3") / "COMPLETE.json")["initial_adaptable_sha256"]
    c["init_identical_to_m3_record"] = {"pass": init["sha256"] == m3_init and init["scalars"] == G.EXPECTED_PARAMS["total"],
                                        "total_params": init["scalars"]}
    split = PE.load_split()
    loader = PE.make_train_loader(cfg, split, PE.load_support(split, k, seed)["records"])
    optim, _ = build_optim(model, cfg)
    batch = next(iter(loader))
    img, lab = batch["img"].cuda(), batch["label"].cuda()
    # ---- Stage 1
    model.set_stage(1)
    p1 = trainable_count(model)
    model.train()
    model.last = {}
    logits, total, ce, sar = model(img, lab)
    L = model.last
    sccm, kdsp = L["loss_sccm"], L["loss_kdsp"]
    grads = {}
    for name, loss in (("ce", ce), ("sccm", sccm), ("kdsp", kdsp)):
        g = torch.autograd.grad(loss, model.ctx_causal, retain_graph=True, allow_unused=True)[0]
        grads[name] = None if g is None else float(g.abs().sum())
    c["stage1_trainable_3072"] = {"value": p1, "grounding_enabled": model.grounding_enabled, "pass": p1 == 3072 and not model.grounding_enabled}
    c["shapes"] = {"bank": list(model.med_bank.shape), "teacher_mean": list(model.med_mean.shape), "student_logits": list(logits.shape),
                   "pass": list(model.med_bank.shape) == [4, 6, 512] and list(model.med_mean.shape) == [4, 512] and list(logits.shape) == [1, 4]}
    c["finite_losses"] = {"ce": ce.item(), "sar": sar.item(), "sccm": sccm.item(), "kdsp": kdsp.item(),
                          "pass": all(torch.isfinite(x).item() for x in (ce, sar, sccm, kdsp))}
    c["nonempty_teacher_selection"] = {"retained_min": L["retained_min"], "retained_mean": L["retained_mean"], "pass": L["retained_min"] >= 1}
    c["context_gradients_from_ce_sccm_kdsp"] = {**grads, "pass": all(v for v in grads.values())}
    bank_names = [n for n, _ in model.named_parameters() if "med_" in n]
    enc_trainable = sum(p.numel() for p in model.biomedclip_model.parameters() if p.requires_grad)
    c["frozen_teacher_and_backbone"] = {"bank_is_parameter": bool(bank_names), "bank_requires_grad": model.med_bank.requires_grad,
                                        "bank_in_state_dict": any("med_" in n for n in model.state_dict()),
                                        "backbone_trainable": enc_trainable,
                                        "pass": not bank_names and not model.med_bank.requires_grad and enc_trainable == 0
                                        and not any("med_" in n for n in model.state_dict())}
    optim.zero_grad()
    total.backward()
    optim.step()
    # ---- Stage 2
    model.set_stage(2)
    p2 = trainable_count(model)
    ctx0 = G.tensor_digest(model.ctx_causal)
    model.last = {}
    _, total2, _, _ = model(img, lab)
    no_kn = model.last == {} and not model.knowledge_enabled
    optim.zero_grad()
    total2.backward()
    ctx_grad = model.ctx_causal.grad
    optim.step()
    c["stage2_trainable_1785216"] = {"value": p2, "pass": p2 == 1785216 and model.grounding_enabled}
    c["context_frozen_stage2"] = {"ctx_grad_is_none": ctx_grad is None, "ctx_unchanged": G.tensor_digest(model.ctx_causal) == ctx0,
                                  "pass": ctx_grad is None and G.tensor_digest(model.ctx_causal) == ctx0}
    c["medical_supervision_disabled_stage2"] = {"pass": no_kn, "alpha": model.alpha, "alpha_is_fixed_target": model.alpha == PE.ALPHA[k]}
    c["optimizer_step_budget"] = {f"K{kk}": {"total": PE.steps_per_run(kk), "stage1": G.STAGE1_EPOCHS * 4 * kk,
                                       "stage2": (G.MAX_EPOCH - G.STAGE1_EPOCHS) * 4 * kk} for kk in G.KS}
    c["optimizer_step_budget"]["pass"] = all(v["total"] == 200 * int(kk[1:]) and v["stage1"] == 40 * int(kk[1:]) and v["stage2"] == 160 * int(kk[1:])
                                              for kk, v in c["optimizer_step_budget"].items())
    with G.QUEUE.open(encoding="utf-8") as f:
        q = list(csv.DictReader(f))
    c["exactly_15_m5_jobs"] = {"pass": len(q) == 15 and {r["variant"] for r in q} == {"M5"}
                               and [(int(r["K"]), int(r["seed"])) for r in q] == G.queue_rows()}
    del model, optim
    status = "PASS" if all(v["pass"] for v in c.values()) else "FAIL"
    G.write_json(G.EXP / "PREFLIGHT_REPORT.json", G.seal({"status": status, "checks": c, "historical_models_executed": 0, "test_access": False}))
    G.write_json(G.EXP / "EXPERIMENT_MANIFEST.json", G.seal({
        "experiment": "ccpl_knowledge_guided_v1", "dataset": "BTMRI", "variant": "M5", "runs": 15,
        "conditions": [G.run_id(*r) for r in G.queue_rows()], "lambda_sccm": G.LAMBDA_SCCM, "lambda_kdsp": G.LAMBDA_KDSP,
        "kd_temperature": G.KD_T, "mad": {"k": G.MAD_K, "scale": G.MAD_SCALE},
        "code_sha256": {n: G.sha_file(G.EXP / n) for n in ("kg_common.py", "kg_model.py", "kg_train.py", "runner.py")},
        "reused_code_sha256": {n: G.sha_file(G.PE_EXP / n) for n in ("pe_common.py", "pe_model.py", "pe_train.py")},
        "medical_bank_manifest_sha256": man["content_sha256"], "split_content_sha256": PE.SPLIT_SHA}))
    print(status, {k_: v["pass"] for k_, v in c.items()})


if __name__ == "__main__":
    main()
