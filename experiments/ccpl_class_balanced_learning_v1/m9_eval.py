"""Single-pass VAL evaluation of one final M9 checkpoint (identical to M8 inference) (Global, VGAP and Combined from ONE forward).

Validation rows and the deterministic preprocessing are the audited ones used throughout the project
(helpers imported read-only from ccpl_parameter_efficient_v1/evaluation/code/eval_runs.py; only the
pure data functions are used, never its main()). No optimizer, no gradients, no TEST access.
"""
import importlib.util
import time

import torch
from torch.nn import functional as F

import m9_common as M


def _eval_helpers():
    path = M.M3_DIR / "evaluation" / "code" / "eval_runs.py"
    spec = importlib.util.spec_from_file_location("m3_eval_helpers", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, M.sha_file(path)


def load_validation():
    helpers, helper_sha = _eval_helpers()
    split = M.load_split()
    rows, manifest, mhash = helpers.val_rows_and_manifest(split)
    if mhash != M.VAL_MANIFEST_SHA or len(manifest) != M.VAL_COUNT:
        raise ValueError(f"Validation manifest mismatch: {mhash} n={len(manifest)}")
    imgs, labels, sig, bs = helpers.preprocess_validation(split, rows)
    prep = {"transforms_cfg": sig[0], "size": sig[1], "interpolation": sig[2], "mean": sig[3], "std": sig[4],
            "batch_size": sig[5], "test_time_ops": "resize(short side 224) + center_crop 224 + normalize (Dassl is_train=False)"}
    return {"split": split, "manifest": manifest, "manifest_sha256": mhash, "imgs": imgs, "labels": labels,
            "batch_size": bs, "preprocessing": prep, "helper_sha256": helper_sha,
            "image_tensor_sha256": M.tensor_digest(imgs)}


def margin_stats(logits):
    top2 = logits.topk(2, dim=-1).values
    m = top2[:, 0] - top2[:, 1]
    sd = logits.std(dim=-1, correction=0)
    q = torch.quantile(m, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]))
    return {"margin_mean": float(m.mean()), "margin_median": float(m.median()), "margin_sd": float(m.std()),
            "margin_p10": float(q[0]), "margin_p25": float(q[1]), "margin_p75": float(q[3]), "margin_p90": float(q[4]),
            "margin_min": float(m.min()), "frac_margin_lt_0p5": float((m < 0.5).float().mean()),
            "interclass_std_mean": float(sd.mean()), "interclass_std_median": float(sd.median()),
            "logit_range_mean": float((logits.max(-1).values - logits.min(-1).values).mean())}


@torch.no_grad()
def evaluate_condition(k, seed, val, log):
    from tools.full_validation_protocol import metrics_from_predictions
    from dassl.utils import set_random_seed
    from m9_train import build_model
    from pe_train import adaptable_identity, encoder_fingerprint

    rid = M.run_id(k, seed)
    comp = M.read(M.RUNS / rid / "COMPLETE.json")
    if M.seal(comp) != comp or comp["status"] != "COMPLETE":
        raise ValueError(f"{rid}: COMPLETE.json invalid")
    ckpt_path = M.CKPTS / f"{rid}.final.pt"
    ck_sha = M.sha_file(ckpt_path)
    if ck_sha != comp["checkpoint_sha256"]:
        raise ValueError(f"{rid}: checkpoint hash mismatch")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg = M.build_cfg(k, seed)
    set_random_seed(seed)
    model, ident = build_model(cfg)
    init = adaptable_identity(model)
    if init["sha256"] != comp["initial_adaptable_sha256"]:
        raise ValueError(f"{rid}: reconstructed initialisation mismatch")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    named = dict(model.adaptable_named())
    if set(ck["adaptable"]) != set(named):
        raise ValueError(f"{rid}: checkpoint names mismatch")
    for n, t in ck["adaptable"].items():
        named[n].copy_(t.cuda())
    if M.digest({n: M.tensor_digest(t) for n, t in ck["adaptable"].items()}) != comp["final_adaptable_sha256"]:
        raise ValueError(f"{rid}: final adaptable hash mismatch")
    model.set_stage(2)
    for p in model.parameters():
        p.requires_grad_(False)
    tg = model.build_global_text()
    if M.tensor_digest(tg) != comp["global_text_sha256"] or not torch.equal(tg.cpu(), ck["t_global"]):
        raise ValueError(f"{rid}: global text cache not reproduced bit-exactly")
    fp_before = encoder_fingerprint(model)
    model.eval()
    imgs, bs = val["imgs"], val["batch_size"]
    n = len(imgs)
    out = {key: torch.empty(n, 4) for key in ("s_G", "s_V", "s_F")}
    t = time.perf_counter()
    for s in range(0, n, bs):
        r = model.forward_paths(imgs[s:s + bs].cuda())
        for key in out:
            if not torch.isfinite(r[key]).all():
                raise ValueError("Non-finite validation logits")
            out[key][s:s + bs] = r[key].float().cpu()
    torch.cuda.synchronize()
    secs = time.perf_counter() - t
    if encoder_fingerprint(model) != fp_before:
        raise ValueError("Encoder changed during evaluation")
    fused_check = float((M.GAMMA * out["s_V"] + (1 - M.GAMMA) * out["s_G"] - out["s_F"]).abs().max())
    labels_t = torch.tensor(val["labels"])
    paths = {}
    for tag, key in (("global", "s_G"), ("vgap", "s_V"), ("combined", "s_F")):
        preds = out[key].argmax(-1).tolist()
        mt = metrics_from_predictions(val["labels"], preds, 4)
        mt["val_ce"] = float(F.cross_entropy(out[key], labels_t))
        mt["margins"] = margin_stats(out[key])
        mt["predicted_class_counts"] = [preds.count(c) for c in range(4)]
        paths[tag] = mt
    rows = []
    for i, m in enumerate(val["manifest"]):
        rows.append({"image_id": m["image_id"], "file_sha256": m["file_sha256"], "label": m["label"],
                     "global_logits": out["s_G"][i].tolist(), "global_pred": int(out["s_G"][i].argmax()),
                     "vgap_logits": out["s_V"][i].tolist(), "vgap_pred": int(out["s_V"][i].argmax()),
                     "combined_logits": out["s_F"][i].tolist(), "combined_pred": int(out["s_F"][i].argmax())})
    pred_doc = {"run_id": rid, "variant": "M9", "K": k, "seed": seed, "gamma": M.GAMMA,
                "evaluation_manifest_sha256": val["manifest_sha256"], "split": "gate5_clean_validation",
                "class_map": {str(i): c for i, c in enumerate(M.CLASSNAMES)}, "checkpoint": str(ckpt_path),
                "checkpoint_sha256": ck_sha, "image_tensor_sha256": val["image_tensor_sha256"],
                "single_forward_pass": True, "test_access": False, "predictions": rows}
    M.write_json(M.PRED / f"{rid}.json", pred_doc)
    summary = M.seal({"run_id": rid, "K": k, "seed": seed, "checkpoint_sha256": ck_sha, "paths": paths,
                      "evaluation_seconds": secs, "max_abs_fusion_identity_error": fused_check,
                      "encoder_identity": ident, "global_text_sha256": comp["global_text_sha256"],
                      "image_tensor_sha256": val["image_tensor_sha256"], "evaluation_manifest_sha256": val["manifest_sha256"],
                      "predictions_file": str(M.PRED / f"{rid}.json"), "predictions_sha256": M.sha_file(M.PRED / f"{rid}.json"),
                      "evaluations_of_this_checkpoint": 1, "optimizer_constructed": False, "test_access": False,
                      "gpu": torch.cuda.get_device_name(0)})
    M.write_json(M.EVALS / f"{rid}.EVAL.json", summary, new=True)
    log(f"EVAL {rid} combined acc={paths['combined']['accuracy']:.2f} global={paths['global']['accuracy']:.2f} "
        f"vgap={paths['vgap']['accuracy']:.2f} s={secs:.1f}")
    del model, ck
    torch.cuda.empty_cache()
    return summary
