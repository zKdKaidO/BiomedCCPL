"""Mandatory lightweight preflight (GPU). Smoke updates are discarded and never saved."""
import csv
from datetime import datetime, timezone
import shutil
import tempfile
from pathlib import Path

import torch

import pe_common as C
from pe_train import (adaptable_identity, build_model, build_optim, encoder_fingerprint, train_condition,
                      trainable_count)

HIST_INIT = {1: C.ROOT / "docs/btmri_gate5_v1/initializations/K1.seed1.json",
             2: C.ROOT / "docs/btmri_gate5_multiseed_v1/initializations/K1.seed2.json",
             3: C.ROOT / "docs/btmri_gate5_multiseed_v1/initializations/K1.seed3.json"}


def numel(module):
    return sum(p.numel() for p in module.parameters())


def grads_ok(params):
    out = {}
    for n, p in params:
        g = p.grad
        out[n] = bool(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0)
    return out


def main():
    from dassl.utils import set_random_seed
    checks, details = {}, {}
    gpu = torch.cuda.get_device_name(0)
    free, total = torch.cuda.mem_get_info()
    disk = shutil.disk_usage(str(C.ROOT))
    details["environment"] = {"cuda": torch.cuda.is_available(), "gpu": gpu, "torch": torch.__version__,
                              "vram_free_mib": free // 2**20, "vram_total_mib": total // 2**20,
                              "disk_free_gib": round(disk.free / 2**30, 1)}
    if not torch.cuda.is_available() or disk.free < 20 * 2**30:
        raise RuntimeError("CUDA or disk precondition failed")
    split = C.load_split()
    support = C.load_support(split, 1, 1)
    cfg = C.build_cfg(1, 1)
    loader = C.make_train_loader(cfg, split, support["records"])
    batch = next(iter(loader))
    img, label = batch["img"].cuda(), batch["label"].cuda()

    models, inits = {}, {}
    for v in C.VARIANTS:
        set_random_seed(1)
        m, ident = build_model(cfg, v)
        models[v], inits[v] = m, adaptable_identity(m)
    details["encoder_identity"] = ident

    # 1. M1 has no non-causal branch / losses
    m1 = models["M1"]
    names = [n for n, _ in m1.named_parameters()]
    m1.train()
    out = m1(img, label)
    checks["1_M1_no_noncausal_branch"] = (not any("non_causal" in n or "crossattention_layer_nc" in n for n in names)
                                         and len(out) == 4 and abs(out[1].item() - (out[2] + out[3]).item()) < 1e-5)
    # 2/3. M2 bottleneck geometry
    m2 = models["M2"]
    att = m2.crossattention_layer[0]
    q = torch.randn(2, 4, 768, device="cuda")
    kv = torch.randn(2, 14, 768, device="cuda")
    o, a = att(q, kv, kv)
    checks["2_M2_attention_io_768"] = (att.q_proj.in_features == att.k_proj.in_features == att.v_proj.in_features == 768
                                       and att.out_proj.out_features == 768 and tuple(o.shape) == (2, 4, 768))
    checks["3_M2_internal_128_two_64d_heads"] = (att.inner_dim == 128 and att.num_heads == 2 and att.head_dim == 64
                                                 and att.q_proj.out_features == 128 and att.out_proj.in_features == 128
                                                 and tuple(a.shape) == (2, 2, 4, 14)
                                                 and torch.allclose(a.sum(-1), torch.ones_like(a.sum(-1))))
    details["M2_attention_module_params"] = [numel(x) for x in m2.crossattention_layer]
    # 4. M3 architecture identical to M2 and identical initial tensors
    sd2, sd3 = m2.state_dict(), models["M3"].state_dict()
    checks["4_M3_architecture_identical_to_M2"] = (
        list(sd2) == list(sd3) and all(sd2[k].shape == sd3[k].shape for k in sd2)
        and inits["M2"]["sha256"] == inits["M3"]["sha256"])
    # M1 shared components reproduce historical M0 initial tensors (seed1)
    hist = C.read(HIST_INIT[1])["tensors"]
    shared = {n: h for n, h in inits["M1"]["tensors"].items()}
    m1_match = all(hist.get(n) == h for n, h in shared.items())
    details["M1_init_equals_historical_M0_init_seed1"] = m1_match
    details["M2_M3_ctx_and_prototype_equal_M0_init_seed1"] = all(
        hist.get(n) == h for n, h in inits["M2"]["tensors"].items() if not n.startswith("crossattention_layer."))

    # 5/6. M3 stage gradients
    m3 = models["M3"]
    fp0 = encoder_fingerprint(m3)
    optim, _ = build_optim(m3, cfg)
    # Throwaway model: use the base LR (not the 1e-5 warmup LR, whose updates to
    # LayerNorm weights of 1.0 fall below fp32 resolution) to test update masks.
    for g in optim.param_groups:
        g["lr"] = cfg.OPTIM.LR
    details["stage_check_lr"] = cfg.OPTIM.LR
    m3.set_stage(1)
    m3.train()
    before = {n: p.detach().clone() for n, p in m3.adaptable_named()}
    optim.zero_grad()
    out = m3(img, label)
    out[1].backward()
    s1_grads = grads_ok(m3.adaptable_named())
    optim.step()
    changed1 = {n: not torch.equal(before[n], p.detach()) for n, p in m3.adaptable_named()}
    stage1_count = trainable_count(m3)
    checks["5_M3_stage1_updates_only_context"] = (
        changed1["ctx_causal"] and not any(v for n, v in changed1.items() if n != "ctx_causal")
        and s1_grads["ctx_causal"] and not m3.grounding_enabled and stage1_count == C.EXPECTED_PARAMS["M3_stage1"])
    m3.set_stage(2)
    before = {n: p.detach().clone() for n, p in m3.adaptable_named()}
    optim.zero_grad()
    out = m3(img, label)
    out[1].backward()
    s2_grads = grads_ok(m3.adaptable_named())
    optim.step()
    changed2 = {n: not torch.equal(before[n], p.detach()) for n, p in m3.adaptable_named()}
    stage2_count = trainable_count(m3)
    checks["6_M3_stage2_context_frozen_grounding_updates"] = (
        not changed2["ctx_causal"] and all(v for n, v in changed2.items() if n != "ctx_causal")
        and all(v for n, v in s2_grads.items() if n != "ctx_causal") and m3.grounding_enabled
        and stage2_count == C.EXPECTED_PARAMS["M3_stage2"])
    fp1 = encoder_fingerprint(m3)
    details["M3_stage_param_counts"] = {"stage1": stage1_count, "stage2": stage2_count}
    m1_count, m2_count = trainable_count(models["M1"]), trainable_count(models["M2"])
    m2_att_each, m2_att_all = numel(m2.crossattention_layer[0]), numel(m2.crossattention_layer)
    m2_proto, m2_ctx = numel(m2.prototype_learner), m2.ctx_causal.numel()
    del models, m1, m2, m3, att, optim, out
    torch.cuda.empty_cache()

    # 7/8/9 + data-stream identity: short real-loop smoke runs (discarded, nothing saved)
    smoke = {}
    scratch = Path(tempfile.mkdtemp(prefix="pe_preflight_"))
    try:
        for v in C.VARIANTS:
            r = train_condition(1, 1, v, lambda msg: None, max_steps=3, save=False, run_dir=scratch / v)
            m = r["model"]
            fin = all(torch.isfinite(p).all().item() for _, p in m.adaptable_named())
            g = grads_ok(m.adaptable_named())
            expected = [n for n, p in m.adaptable_named() if p.requires_grad]
            smoke[v] = {"steps": r["steps"], "first_step": r["first_step"], "params_finite": fin,
                        "grads_reach_all_trainable": all(g[n] for n in expected),
                        "trainable_now": trainable_count(m), "encoder_unchanged": encoder_fingerprint(m) == r["enc_fp_before"],
                        "init_sha256": r["init_identity"]["sha256"], "data_stream_first3": r["stream_partial"]}
            del m, r
            torch.cuda.empty_cache()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    checks["7_frozen_encoder_unchanged"] = fp0 == fp1 == ident["model_fingerprint"] and all(
        s["encoder_unchanged"] for s in smoke.values())
    checks["8_gradients_reach_trainable_components"] = (
        all(s["grads_reach_all_trainable"] for s in smoke.values())
        and s1_grads["ctx_causal"] and all(v for n, v in s2_grads.items() if n != "ctx_causal"))
    checks["9_forward_backward_finite"] = all(
        s["params_finite"] and all(torch.isfinite(torch.tensor(s["first_step"][k])) for k in ("loss_total", "loss_ce", "loss_sar"))
        for s in smoke.values())
    details["smoke"] = smoke
    details["data_stream_identical_across_variants"] = len({s["data_stream_first3"] for s in smoke.values()}) == 1
    details["smoke_init_matches_constructed_init"] = all(smoke[v]["init_sha256"] == inits[v]["sha256"] for v in C.VARIANTS)

    # 10. parameter counts
    counts = {
        "M0 (historical)": (C.EXPECTED_PARAMS["M0"], C.read(HIST_INIT[1])["scalars"]),
        "M1": (C.EXPECTED_PARAMS["M1"], m1_count),
        "M2": (C.EXPECTED_PARAMS["M2"], m2_count),
        "M2 bottleneck module (each)": (C.EXPECTED_PARAMS["bottleneck_module"], m2_att_each),
        "M2 bottleneck modules (3)": (3 * C.EXPECTED_PARAMS["bottleneck_module"], m2_att_all),
        "Prototype learners (3)": (C.EXPECTED_PARAMS["prototype_learners"], m2_proto),
        "Context": (C.EXPECTED_PARAMS["context"], m2_ctx),
        "M3 stage 1": (C.EXPECTED_PARAMS["M3_stage1"], stage1_count),
        "M3 stage 2": (C.EXPECTED_PARAMS["M3_stage2"], stage2_count),
        "M3 total unique adapted": (C.EXPECTED_PARAMS["M3_total"], inits["M3"]["scalars"]),
    }
    checks["10_parameter_counts_match"] = all(a == b for a, b in counts.values())
    with (C.EXP / "PARAMETER_COUNTS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["component", "expected", "actual", "match"])
        for k, (a, b) in counts.items():
            w.writerow([k, a, b, a == b])

    # 11/12. queue
    with C.QUEUE.open(encoding="utf-8") as f:
        q = list(csv.DictReader(f))
    checks["11_all_45_jobs_BTMRI"] = len(q) == 45 and all(r["dataset"] == "BTMRI" for r in q)
    checks["12_M0_jobs_in_queue_zero"] = sum(r["variant"] == "M0" for r in q) == 0
    details["queue_variant_counts"] = {v: sum(r["variant"] == v for r in q) for v in ("M0", "M1", "M2", "M3")}

    critical_extra = details["data_stream_identical_across_variants"] and details["smoke_init_matches_constructed_init"]
    status = "PASS" if all(checks.values()) and critical_extra else "FAIL"
    man = C.read(C.EXP / "EXPERIMENT_MANIFEST.json")
    report = {"status": status, "utc": datetime.now(timezone.utc).isoformat(), "checks": checks, "details": details,
              "parameter_counts": {k: {"expected": a, "actual": b} for k, (a, b) in counts.items()},
              "manifest_content_sha256": man["content_sha256"],
              "smoke_tests_saved_any_state": False, "smoke_counted_as_research_runs": False}
    C.write_json(C.EXP / "PREFLIGHT_REPORT.json", report)
    print(status)
    for k, v in checks.items():
        print(f"  {k}: {v}")
    print({k: details[k] for k in ("M1_init_equals_historical_M0_init_seed1", "data_stream_identical_across_variants",
                                   "smoke_init_matches_constructed_init", "M3_stage_param_counts", "environment")})


if __name__ == "__main__":
    main()
