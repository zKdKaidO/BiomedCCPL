"""Minimal M9-specific preflight (GPU). Smoke updates are discarded; nothing is saved as a research run.
No historical model is constructed or executed; M8 is referenced only through saved JSON records.
"""
import csv
from datetime import datetime, timezone
import shutil
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

import m9_common as M
from m9_train import build_model, train_condition
from pe_train import adaptable_identity, build_optim, encoder_fingerprint, trainable_count


def numel(mod):
    return sum(p.numel() for p in mod.parameters())


def synthetic_accumulation():
    """Small synthetic model: sequential (loss_i / C).backward() == grad of mean batch loss; SGD step equal."""
    torch.manual_seed(0)
    C = 4
    net = torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.LayerNorm(5), torch.nn.ReLU(), torch.nn.Linear(5, C))
    x, y = torch.randn(C, 6), torch.arange(C)
    anchor = torch.randn(C)
    def loss_fn(out, yy):
        return F.cross_entropy(out, yy) + F.mse_loss(out.mean(-1), anchor[yy])
    ref = [p.detach().clone() for p in net.parameters()]
    net.zero_grad(set_to_none=True)
    loss_fn(net(x), y).backward()
    g_batch = [p.grad.clone() for p in net.parameters()]
    net.zero_grad(set_to_none=True)
    for i in range(C):
        (loss_fn(net(x[i:i + 1]), y[i:i + 1]) / C).backward()
    g_acc = [p.grad.clone() for p in net.parameters()]
    eq = all(torch.allclose(a, b, atol=1e-7, rtol=1e-5) for a, b in zip(g_batch, g_acc))
    err = max(float((a - b).abs().max()) for a, b in zip(g_batch, g_acc))
    double = [p.grad / C for p in net.parameters()]
    not_double = not all(torch.allclose(a, b) for a, b in zip(g_batch, double))
    # SGD with momentum/wd: one step with accumulated grads == one step with batch grads
    params = []
    for grads in (g_batch, g_acc):
        ps = [torch.nn.Parameter(r.clone()) for r in ref]
        opt = torch.optim.SGD(ps, lr=0.0025, momentum=0.9, weight_decay=5e-4)
        for p, g in zip(ps, grads):
            p.grad = g.clone()
        opt.step()
        params.append(ps)
    step_eq = all(torch.allclose(a, b, atol=1e-8, rtol=1e-6) for a, b in zip(*params))
    return {"S1_accumulated_grad_equals_mean_batch_grad": eq, "S2_single_division_by_C": not_double,
            "S3_one_sgd_step_identical": step_eq}, err


def main():
    from dassl.utils import set_random_seed
    checks, details = {}, {}
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    free, total = torch.cuda.mem_get_info()
    details["environment"] = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                              "vram_free_mib": free // 2**20, "disk_free_gib": round(shutil.disk_usage(str(M.ROOT)).free / 2**30, 1)}
    syn, err = synthetic_accumulation()
    checks.update(syn)
    details["S1_max_abs_grad_error"] = err

    split = M.load_split()
    checks["01_btmri_class_mapping"] = sorted({(r["label"], r["class_name"]) for r in split["partitions"]["train"]}) == list(enumerate(M.CLASSNAMES))
    man = M.read(M.EXP / "EXPERIMENT_MANIFEST.json")
    ok = []
    for e in man["supports"]:
        sup = M.load_support(split, e["K"], e["seed"])
        m8c = M.read(M.M8_DIR / "runs" / f"BTMRI.K{e['K']}.seed{e['seed']}.M8" / "COMPLETE.json")
        ok.append(sup["content_sha256"] == e["content_sha256"] == m8c["support_content_sha256"])
    checks["02_support_manifests_exact_15"] = len(ok) == 15 and all(ok)
    sa = M.read(M.EXP / "SAMPLER_AUDIT.json")
    checks["03_sampler_audit_pass_K_groups_one_per_class_each_once_deterministic"] = (
        sa["status"] == "PASS" and M.seal(sa) == sa and all(c["stage2_epochs"] == 40 for c in sa["conditions"]))

    cfg = M.build_cfg(1, 1)
    loader = M.make_train_loader(cfg, split, M.load_support(split, 1, 1)["records"])
    ds = loader.dataset
    labels = [d.label for d in ds.data_source]
    imgs = torch.cat([ds[i]["img"].unsqueeze(0) for i in range(4)]).cuda()
    ys = torch.tensor(labels[:4]).cuda()

    set_random_seed(1)
    model, ident = build_model(cfg)
    init = adaptable_identity(model)
    m8c = M.read(M.M8_DIR / "runs" / "BTMRI.K1.seed1.M8" / "COMPLETE.json")
    details["initialisation_matches_M8_record_K1_seed1"] = init["sha256"] == m8c["initial_adaptable_sha256"]
    counts = {"context": model.ctx_causal.numel(), "prototype_learners": numel(model.prototype_learner),
              "cross_attention": numel(model.crossattention_layer), "bottleneck_module": numel(model.crossattention_layer[0]),
              "total_unique_adapted": init["scalars"]}
    model.set_stage(1)
    counts["stage1_trainable"] = trainable_count(model)
    model.set_stage(2)
    counts["stage2_trainable"] = trainable_count(model)
    checks["04_parameter_counts"] = all(counts[k] == M.EXPECTED_PARAMS[k] for k in counts) and (
        sum(p.numel() for p in model.parameters()) == numel(model.biomedclip_model) + init["scalars"])
    details["parameter_counts"] = {k: {"expected": M.EXPECTED_PARAMS[k], "actual": v} for k, v in counts.items()}

    # optimizer / scheduler configuration (actual objects)
    optim, sched = build_optim(model, cfg)
    pg = optim.param_groups[0]
    lrs = []
    for _ in range(M.MAX_EPOCH):
        lrs.append(optim.param_groups[0]["lr"])
        sched.step()
    m8_lr11 = [t for t in m8c["stage_transitions"] if t["to_stage"] == 2][0]["lr"]
    checks["05_optimizer_scheduler_as_M8"] = (type(optim).__name__ == "SGD" and pg["momentum"] == 0.9 and pg["weight_decay"] == 5e-4
                                              and pg["dampening"] == 0 and not pg["nesterov"] and lrs[0] == 1e-5
                                              and abs(lrs[10] - m8_lr11) < 1e-15 and abs(lrs[1] - 0.0025) < 1e-12)
    details["optimizer"] = {"type": type(optim).__name__, "momentum": pg["momentum"], "weight_decay": pg["weight_decay"],
                            "dampening": pg["dampening"], "nesterov": pg["nesterov"], "lr_epoch1": lrs[0], "lr_epoch2": lrs[1],
                            "lr_epoch11": lrs[10], "M8_recorded_lr_epoch11": m8_lr11, "lr_epoch50": lrs[-1]}
    del optim, sched

    # real-model accumulation equivalence (eval mode: dropout off -> deterministic)
    model.build_global_text()
    model.eval()
    grounding = [(n, p) for n, p in model.adaptable_named() if n != "ctx_causal"]
    def obj(out, y):
        return F.cross_entropy(out["s_F"], y) + model._sar(out["t_V"])
    model.zero_grad(set_to_none=True)
    obj(model.forward_paths(imgs), ys).backward()
    gb = {n: p.grad.clone() for n, p in grounding}
    model.zero_grad(set_to_none=True)
    before = {n: p.detach().clone() for n, p in model.adaptable_named()}
    calls = {"pe": 0}
    h = model.biomedclip_model.visual.trunk.patch_embed.register_forward_hook(lambda *a: calls.__setitem__("pe", calls["pe"] + 1))
    for i in range(4):
        (obj(model.forward_paths(imgs[i:i + 1]), ys[i:i + 1]) / 4).backward()
    h.remove()
    ga = {n: p.grad.clone() for n, p in grounding}
    # Global relative difference over all trainable grads (k_proj.bias has a mathematically zero gradient:
    # softmax over keys is invariant to a shared key shift, so per-tensor relative errors are meaningless there).
    vb, va = torch.cat([gb[n].flatten() for n in gb]), torch.cat([ga[n].flatten() for n in gb])
    rel = float((vb - va).norm() / vb.norm())
    scale = float(vb.abs().max())
    per_tensor_ok = all(torch.allclose(gb[n], ga[n], atol=1e-4 * scale, rtol=1e-3) for n in gb)
    checks["06_real_model_accumulation_equals_batched_mean"] = rel < 1e-4 and per_tensor_ok
    details["real_model_global_relative_grad_diff"] = rel
    details["real_model_per_tensor_allclose"] = per_tensor_ok
    details["k_proj_bias_grad_norms"] = {n: float(gb[n].norm()) for n in gb if n.endswith("k_proj.bias")}
    checks["07_no_update_within_group"] = all(torch.equal(before[n], p) for n, p in model.adaptable_named())
    checks["08_single_visual_pass_per_presentation"] = calls["pe"] == 4
    checks["09_finite_grads_PL_attention"] = all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in ga.values())
    checks["10_no_grads_context_or_encoders"] = all(p.grad is None for n, p in model.named_parameters()
                                                    if not (n.startswith("prototype_learner.") or n.startswith("crossattention_layer.")))
    del model
    torch.cuda.empty_cache()

    # smoke: Stage 1 one full K1 epoch (4 updates) and Stage 2 two balanced groups (8 presentations, 2 updates)
    steps = {"n": 0}
    import torch.optim.optimizer as _toptim
    hook = _toptim.register_optimizer_step_post_hook(lambda *a, **kw: steps.__setitem__("n", steps["n"] + 1))
    scratch = Path(tempfile.mkdtemp(prefix="m9_preflight_"))
    smoke = {}
    try:
        steps["n"] = 0
        r1 = train_condition(1, 1, lambda m: None, max_updates=4, save=False, run_dir=scratch / "s1")
        smoke["stage1"] = {"done": r1["done"], "optimizer_steps_counted": steps["n"],
                           "epoch1_stream_sha256": r1["stream_partial"],
                           "matches_M8_saved_epoch1_stream": r1["stream_partial"] == m8c["data_stream_epoch_sha256"][0],
                           "trainable": trainable_count(r1["model"]), "init_matches": r1["init_identity"]["sha256"] == init["sha256"]}
        del r1
        torch.cuda.empty_cache()
        steps["n"] = 0
        r2 = train_condition(1, 1, lambda m: None, max_updates=2, save=False, run_dir=scratch / "s2", stage_start=2)
        m = r2["model"]
        smoke["stage2"] = {"done": r2["done"], "optimizer_steps_counted": steps["n"], "trace": r2["trace"],
                           "trainable": trainable_count(m),
                           "params_finite": all(torch.isfinite(p).all().item() for _, p in m.adaptable_named()),
                           "encoder_unchanged": encoder_fingerprint(m) == r2["enc_fp_before"],
                           "first_presentation_has_paths": "acc_F" in (r2["first"] or {})}
        del m, r2
        torch.cuda.empty_cache()
    finally:
        hook.remove()
        shutil.rmtree(scratch, ignore_errors=True)
    s1, s2 = smoke["stage1"], smoke["stage2"]
    checks["11_stage1_sampling_unchanged"] = s1["matches_M8_saved_epoch1_stream"] and s1["done"] == {"presentations": 4, "updates": 4} \
        and s1["optimizer_steps_counted"] == 4 and s1["trainable"] == 3072 and s1["init_matches"]
    checks["12_one_optimizer_step_per_group"] = (s2["done"] == {"presentations": 8, "updates": 2} and s2["optimizer_steps_counted"] == 2
                                                 and all(sorted(t["group"]) == [0, 1, 2, 3] for t in s2["trace"]))
    checks["13_stage2_smoke_finite_frozen"] = (s2["trainable"] == 1785216 and s2["params_finite"] and s2["encoder_unchanged"]
                                               and s2["first_presentation_has_paths"] and all(t["grad_norm"] > 0 for t in s2["trace"]))
    details["smoke"] = smoke

    with M.QUEUE.open(encoding="utf-8") as f:
        q = list(csv.DictReader(f))
    checks["14_exactly_15_M9_conditions_and_budget"] = (
        len(q) == 15 and all(r["variant"] == "M9" and r["dataset"] == "BTMRI" for r in q)
        and sum(int(r["total_presentations"]) for r in q) == 18600 and sum(int(r["total_updates"]) for r in q) == 7440
        and sum(int(r["stage2_updates"]) for r in q) == 3720 and sum(int(r["stage2_presentations"]) for r in q) == 14880)
    checks["15_manifest_code_hashes_current"] = man["code_sha256"] == M.code_hashes()
    status = "PASS" if all(bool(v) for v in checks.values()) else "FAIL"
    report = {"status": status, "utc": datetime.now(timezone.utc).isoformat(), "checks": {k: bool(v) for k, v in checks.items()},
              "details": details, "manifest_content_sha256": man["content_sha256"], "historical_model_executions": 0,
              "smoke_tests_saved_any_state": False, "smoke_counted_as_research_runs": False,
              "stochasticity_note": "Accumulation equivalence on the real model is tested in eval mode (text dropout off); in "
                                    "train mode each microbatch draws its own dropout mask, so per-image gradients are "
                                    "stochastic by design and exact batch equivalence is not expected.",
              "note": "S1-S3 use a small synthetic network; they are unit tests, not experimental variants."}
    M.write_json(M.EXP / "PREFLIGHT_REPORT.json", report)
    print(status)
    for k, v in report["checks"].items():
        print(f"  {k}: {v}")
    print(details["optimizer"], "relgrad", rel)


if __name__ == "__main__":
    main()
