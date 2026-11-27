"""Minimal M8-specific preflight (GPU). Smoke updates are discarded; nothing is saved as a research run.
No historical model is constructed or executed; M3 is only referenced through saved JSON records.
"""
import csv
from datetime import datetime, timezone
import shutil
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

import m8_common as M
from m8_model import fuse
from m8_train import build_model, train_condition
from pe_train import adaptable_identity, build_optim, encoder_fingerprint, trainable_count


def numel(mod):
    return sum(p.numel() for p in mod.parameters())


def synthetic_tests():
    g = torch.Generator().manual_seed(0)
    s_g = torch.randn(8, 4, generator=g) * 5
    s_v = torch.randn(8, 4, generator=g) * 5
    y = torch.randint(0, 4, (8,), generator=g)
    t = {}
    t["S1_gamma0_equals_global"] = torch.equal(fuse(s_g, s_v, 0.0), s_g)
    t["S2_gamma1_equals_grounded"] = torch.allclose(fuse(s_g, s_v, 1.0), s_v, atol=1e-6, rtol=0)
    t["S3_gamma0.5_exact_arithmetic"] = (torch.equal(fuse(s_g, s_v, 0.5), s_g + 0.5 * (s_v - s_g))
                                         and torch.allclose(fuse(s_g, s_v, 0.5), 0.5 * s_g + 0.5 * s_v, atol=1e-6, rtol=0))
    const = torch.full_like(s_v, 3.7)
    t["S4_constant_grounded_preserves_global_order"] = torch.equal(fuse(s_g, const, 0.5).argsort(-1), s_g.argsort(-1))
    sv = s_v.clone().requires_grad_(True)
    loss = F.cross_entropy(fuse(s_g, sv, 0.5), y)
    loss.backward()
    expected = 0.5 * (F.softmax(fuse(s_g, s_v, 0.5), -1) - F.one_hot(y, 4).float()) / len(y)
    t["S5_combined_CE_gradient_wrt_grounded"] = torch.allclose(sv.grad, expected, atol=1e-7, rtol=1e-5)
    return t, float((sv.grad - expected).abs().max())


def main():
    from dassl.utils import set_random_seed
    checks, details = {}, {}
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    free, total = torch.cuda.mem_get_info()
    disk = shutil.disk_usage(str(M.ROOT))
    details["environment"] = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                              "vram_free_mib": free // 2**20, "vram_total_mib": total // 2**20,
                              "disk_free_gib": round(disk.free / 2**30, 1)}

    # synthetic fusion unit tests
    syn, syn_err = synthetic_tests()
    checks.update(syn)
    details["S5_max_abs_gradient_error"] = syn_err

    # class mapping / supports
    split = M.load_split()
    split_classes = sorted({(r["label"], r["class_name"]) for r in split["partitions"]["train"]})
    checks["01_btmri_class_mapping"] = split_classes == list(enumerate(M.CLASSNAMES))
    man = M.read(M.EXP / "EXPERIMENT_MANIFEST.json")
    sup_ok = []
    for entry in man["supports"]:
        sup = M.load_support(split, entry["K"], entry["seed"])  # seal, counts, leakage, class mapping
        m3c = M.read(M.M3_DIR / "runs" / f"BTMRI.K{entry['K']}.seed{entry['seed']}.M3" / "COMPLETE.json")
        sup_ok.append(sup["content_sha256"] == entry["content_sha256"] == m3c["support_content_sha256"])
    checks["02_support_manifests_compatible_15"] = len(sup_ok) == 15 and all(sup_ok)

    cfg = M.build_cfg(1, 1)
    loader = M.make_train_loader(cfg, split, M.load_support(split, 1, 1)["records"])
    it = iter(loader)
    b1, b2 = next(it), next(it)
    img = torch.cat([b1["img"], b2["img"]]).cuda()
    label = torch.cat([b1["label"], b2["label"]]).cuda()

    set_random_seed(1)
    model, ident = build_model(cfg)
    init = adaptable_identity(model)
    m3c = M.read(M.M3_DIR / "runs" / "BTMRI.K1.seed1.M3" / "COMPLETE.json")
    details["initial_adaptable_sha256_K1_seed1"] = init["sha256"]
    details["initialisation_matches_M3_record_K1_seed1"] = init["sha256"] == m3c["initial_adaptable_sha256"]

    # parameter counts
    counts = {"context": model.ctx_causal.numel(), "prototype_learners": numel(model.prototype_learner),
              "cross_attention": numel(model.crossattention_layer),
              "bottleneck_module": numel(model.crossattention_layer[0]), "total_unique_adapted": init["scalars"]}
    model.set_stage(1)
    counts["stage1_trainable"] = trainable_count(model)
    model.set_stage(2)
    counts["stage2_trainable"] = trainable_count(model)
    checks["03_parameter_counts"] = all(counts[k] == M.EXPECTED_PARAMS[k] for k in counts)
    details["parameter_counts"] = {k: {"expected": M.EXPECTED_PARAMS[k], "actual": v} for k, v in counts.items()}
    checks["03b_no_additional_parameters"] = (sum(p.numel() for p in model.parameters())
                                              == numel(model.biomedclip_model) + init["scalars"])

    # grounded_core == unchanged M3 _forward_grounded (same M8 instance, eval)
    model.eval()
    with torch.no_grad():
        model.build_global_text()
        ref = model._forward_grounded(img)
        s_v, z, t_v = model.grounded_core(img)
    checks["04_grounded_core_identical_to_M3_formula"] = torch.equal(ref, s_v)

    # one-pass / shared embedding / shapes / fusion
    calls = {"patch_embed": 0, "block0": 0}
    h1 = model.biomedclip_model.visual.trunk.patch_embed.register_forward_hook(lambda *a: calls.__setitem__("patch_embed", calls["patch_embed"] + 1))
    h2 = model.biomedclip_model.visual.trunk.blocks[0].register_forward_hook(lambda *a: calls.__setitem__("block0", calls["block0"] + 1))
    model.train()
    out = model(img, label)
    h1.remove(), h2.remove()
    checks["05_single_visual_encoding_pass"] = calls == {"patch_embed": 1, "block0": 1}
    beta = model.logit_scale.exp()
    with torch.no_grad():
        sg_re = beta * out["z"] @ model.t_global.t()
        sv_re = beta * torch.einsum("bd,bcd->bc", out["z"], out["t_V"])
    checks["06_shared_global_image_embedding"] = torch.equal(out["s_G"], sg_re) and torch.allclose(out["s_V"], sv_re, atol=1e-5)
    checks["07_identical_frozen_logit_scale"] = (not model.logit_scale.requires_grad and torch.equal(out["beta"], beta))
    checks["08_logit_shapes_BxC"] = all(tuple(out[k].shape) == (2, 4) for k in ("s_G", "s_V", "s_F"))
    checks["09_raw_logit_fusion"] = torch.equal(out["s_F"], out["s_G"] + 0.5 * (out["s_V"] - out["s_G"])) and not out["s_G"].requires_grad
    checks["09b_loss_is_combined_CE_plus_SAR"] = torch.allclose(
        out["loss_total"], F.cross_entropy(out["s_F"], label) + F.mse_loss(out["t_V"], model.hand_feas.unsqueeze(0).expand_as(out["t_V"])))

    # gradients and freeze under one real SGD step at base LR (throwaway)
    optim, _ = build_optim(model, cfg)
    for g in optim.param_groups:
        g["lr"] = cfg.OPTIM.LR
    fp0 = encoder_fingerprint(model)
    ctx0 = M.tensor_digest(model.ctx_causal)
    before = {n: p.detach().clone() for n, p in model.adaptable_named()}
    optim.zero_grad()
    out["loss_total"].backward()
    grounding = [(n, p) for n, p in model.adaptable_named() if n != "ctx_causal"]
    checks["10_finite_gradients_PL_attention"] = all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for _, p in grounding)
    frozen_named = [(n, p) for n, p in model.named_parameters() if not (n.startswith("prototype_learner.") or n.startswith("crossattention_layer."))]
    checks["11_no_gradients_context_or_encoders"] = all(p.grad is None for _, p in frozen_named)
    optim.step()
    checks["12_context_bit_exact_after_stage2_step"] = (M.tensor_digest(model.ctx_causal) == ctx0
                                                       and all(not torch.equal(before[n], p) for n, p in grounding))
    checks["13_frozen_encoder_unchanged"] = encoder_fingerprint(model) == fp0 == ident["model_fingerprint"]
    del model, optim, out
    torch.cuda.empty_cache()

    # minimal real-loop smoke: 2 stage-1 steps, 2 stage-2 steps (discarded)
    scratch = Path(tempfile.mkdtemp(prefix="m8_preflight_"))
    smoke = {}
    try:
        for st in (1, 2):
            r = train_condition(1, 1, lambda m: None, max_steps=2, save=False, run_dir=scratch / f"s{st}",
                                stage_start=st if st == 2 else None)
            m = r["model"]
            smoke[f"stage{st}"] = {"steps": r["steps"], "first_step": r["first_step"],
                                   "params_finite": all(torch.isfinite(p).all().item() for _, p in m.adaptable_named()),
                                   "trainable": trainable_count(m), "encoder_unchanged": encoder_fingerprint(m) == r["enc_fp_before"],
                                   "init_matches": r["init_identity"]["sha256"] == init["sha256"]}
            del m, r
            torch.cuda.empty_cache()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    checks["14_smoke_two_stage_finite"] = (
        smoke["stage1"]["trainable"] == 3072 and smoke["stage2"]["trainable"] == 1785216
        and all(s["params_finite"] and s["encoder_unchanged"] and s["init_matches"] for s in smoke.values())
        and "acc_F" in smoke["stage2"]["first_step"])
    details["smoke"] = smoke

    with M.QUEUE.open(encoding="utf-8") as f:
        q = list(csv.DictReader(f))
    checks["15_exactly_15_M8_jobs_queued"] = (len(q) == 15 and all(r["variant"] == "M8" and r["dataset"] == "BTMRI" for r in q)
                                              and sum(int(r["total_steps"]) for r in q) == 18600)
    checks["16_manifest_code_hashes_current"] = man["code_sha256"] == M.code_hashes()

    status = "PASS" if all(bool(v) for v in checks.values()) else "FAIL"
    report = {"status": status, "utc": datetime.now(timezone.utc).isoformat(),
              "checks": {k: bool(v) for k, v in checks.items()}, "details": details,
              "manifest_content_sha256": man["content_sha256"], "historical_model_executions": 0,
              "smoke_tests_saved_any_state": False, "smoke_counted_as_research_runs": False,
              "note": "S1-S5 are synthetic unit tests of the fusion operator, not experimental variants."}
    M.write_json(M.EXP / "PREFLIGHT_REPORT.json", report)
    print(status)
    for k, v in report["checks"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
