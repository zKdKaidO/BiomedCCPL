"""Inference-only evaluation of the 45 final M1/M2/M3 checkpoints on the audited Gate5 clean
validation split, plus inference-only re-evaluation of the 11 matched historical M0 checkpoints
(provenance check against their stored validation predictions).

No optimizer is constructed, no gradient is computed, no TEST row is read, no checkpoint is written
or modified. Models are evaluated in eval() mode under torch.no_grad().
"""
import json
import sys
import time
from pathlib import Path

EVAL = Path(__file__).resolve().parents[1]
EXP = EVAL.parent
sys.path.insert(0, str(EXP))
import pe_common as C  # noqa: E402  (also sets offline env + repo path)

import torch  # noqa: E402

PRED = EVAL / "predictions"
RAW = EVAL / "raw"
CLASS_MAP = {i: n for i, n in enumerate(C.CLASSNAMES)}


def log(msg):
    print(msg, flush=True)


def val_rows_and_manifest(split):
    rows = split["partitions"]["val"]
    if any(r["split"] != "val" for r in rows if "split" in r):
        raise ValueError("Non-validation row in validation partition")
    manifest = [{"image_id": r["relative_path"], "file_sha256": r["file_sha256"], "label": r["label"],
                 "class_name": r["class_name"]} for r in rows]
    if any(m["class_name"] != C.CLASSNAMES[m["label"]] for m in manifest):
        raise ValueError("Class mapping mismatch in validation rows")
    test_hashes = {r["file_sha256"] for r in split["partitions"]["test"]}
    if test_hashes & {m["file_sha256"] for m in manifest}:
        raise ValueError("Validation/TEST hash overlap")
    return rows, manifest, C.digest(manifest)


def preprocess_validation(split, rows):
    """Deterministic test-time transform (resize + center crop + normalize), built from the
    resolved Gate5 config. The transform pipeline is identical for every K (checked)."""
    from dassl.data.datasets import Datum
    from dassl.data.data_manager import build_data_loader
    from dassl.data.transforms import build_transform
    cfgs = {k: C.build_cfg(k, 1) for k in C.KS}
    sig = {k: (list(c.INPUT.TRANSFORMS), list(c.INPUT.SIZE), c.INPUT.INTERPOLATION, list(c.INPUT.PIXEL_MEAN),
               list(c.INPUT.PIXEL_STD), c.DATALOADER.TEST.BATCH_SIZE) for k, c in cfgs.items()}
    if len({json.dumps(v) for v in sig.values()}) != 1:
        raise ValueError(f"Evaluation preprocessing differs across K: {sig}")
    cfg = cfgs[1]
    source = Path(split["source_root"]) / "BTMRI"
    samples = [Datum(impath=str(source / r["relative_path"]), label=r["label"], classname=r["class_name"]) for r in rows]
    loader = build_data_loader(cfg, sampler_type="SequentialSampler", data_source=samples,
                               batch_size=cfg.DATALOADER.TEST.BATCH_SIZE, tfm=build_transform(cfg, is_train=False),
                               is_train=False)
    imgs, labels, paths = [], [], []
    for b in loader:
        imgs.append(b["img"])
        labels += b["label"].tolist()
        paths += list(b["impath"])
    if [str(Path(p)) for p in paths] != [str(Path(s.impath)) for s in samples]:
        raise ValueError("Validation order changed")
    if labels != [r["label"] for r in rows]:
        raise ValueError("Validation labels changed")
    return torch.cat(imgs), labels, sig[1], cfg.DATALOADER.TEST.BATCH_SIZE


@torch.no_grad()
def infer(model, imgs, bs, order=None):
    model.eval()
    idx = list(range(len(imgs))) if order is None else order
    out = torch.empty(len(imgs), 4)
    for s in range(0, len(idx), bs):
        sel = idx[s:s + bs]
        logits = model(imgs[sel].cuda()).float().cpu()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite validation logits")
        out[sel] = logits
    return out


def save_predictions(path, run_id, manifest, mhash, logits, extra):
    preds = logits.argmax(-1).tolist()
    doc = {"run_id": run_id, "evaluation_manifest_sha256": mhash, "split": "gate5_clean_validation",
           "class_map": CLASS_MAP, "test_access": False, **extra,
           "predictions": [{"image_id": m["image_id"], "file_sha256": m["file_sha256"], "label": m["label"],
                            "prediction": p, "logits": l} for m, p, l in zip(manifest, preds, logits.tolist())]}
    C.write_json(path, doc)
    return preds


def main():
    from tools.full_validation_protocol import metrics_from_predictions
    from pe_train import adaptable_identity, build_model, encoder_fingerprint
    from dassl.utils import set_random_seed

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    PRED.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    split = C.load_split()
    rows, manifest, mhash = val_rows_and_manifest(split)
    t = time.perf_counter()
    imgs, labels, prep_sig, bs = preprocess_validation(split, rows)
    log(f"validation n={len(rows)} manifest={mhash} preprocessing={prep_sig} prep_s={time.perf_counter() - t:.1f}")
    C.write_json(EVAL / "predictions" / "EVALUATION_MANIFEST.json",
                 {"split_content_sha256": split["content_sha256"], "partition": "val", "sample_count": len(manifest),
                  "evaluation_manifest_sha256": mhash, "class_map": CLASS_MAP,
                  "preprocessing": {"transforms_cfg": prep_sig[0], "size": prep_sig[1], "interpolation": prep_sig[2],
                                    "mean": prep_sig[3], "std": prep_sig[4], "batch_size": prep_sig[5],
                                    "test_time_ops": "resize(short side 224) + center_crop 224 + normalize (Dassl is_train=False)"},
                  "rows": manifest, "test_access": False})

    out = {"evaluation_manifest_sha256": mhash, "sample_count": len(manifest), "runs": {}, "m0": {}}
    pinned_fp = None
    for k in C.KS:
        for seed in C.SEEDS:
            for v in C.VARIANTS:
                rid = C.run_id(k, seed, v)
                comp = C.read(C.RUNS / rid / "COMPLETE.json")
                cfg = C.build_cfg(k, seed)
                set_random_seed(seed)  # reproduce construction-time init only (no training)
                model, ident = build_model(cfg, v)
                init = adaptable_identity(model)
                ckpt_path = C.CKPTS / f"{rid}.final.pt"
                ck_sha = C.sha_file(ckpt_path)
                ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                named = dict(model.adaptable_named())
                if set(ck["adaptable"]) != set(named) or any(ck["adaptable"][n].shape != named[n].shape for n in named):
                    raise ValueError(f"{rid}: checkpoint tensor names/shapes mismatch")
                final_digests = {n: C.tensor_digest(t_) for n, t_ in ck["adaptable"].items()}
                with torch.no_grad():
                    for n, t_ in ck["adaptable"].items():
                        named[n].copy_(t_.cuda())
                model.grounding_enabled = True
                for p in model.parameters():
                    p.requires_grad_(False)
                fp_before = encoder_fingerprint(model)
                t = time.perf_counter()
                logits = infer(model, imgs, bs)
                torch.cuda.synchronize()
                secs = time.perf_counter() - t
                fp_after = encoder_fingerprint(model)
                inv = None
                if k == 1 and seed == 1:  # batch/order invariance spot-check per variant
                    rev = list(reversed(range(len(imgs))))
                    alt = infer(model, imgs, 8, rev)
                    inv = {"max_abs_logit_difference": float((alt - logits).abs().max()),
                           "prediction_mismatches": int((alt.argmax(-1) != logits.argmax(-1)).sum()),
                           "alternate": "reversed order, batch 8"}
                preds = save_predictions(PRED / f"{rid}.json", rid, manifest, mhash, logits,
                                         {"checkpoint": str(ckpt_path), "checkpoint_sha256": ck_sha})
                m = metrics_from_predictions(labels, preds, 4)
                pinned_fp = pinned_fp or ident["model_fingerprint"]
                out["runs"][rid] = {
                    "K": k, "seed": seed, "variant": v, "metrics": m, "evaluation_seconds": secs,
                    "checkpoint_sha256": ck_sha, "checkpoint_meta": ck["meta"],
                    "final_adaptable_sha256_recomputed": C.digest(final_digests),
                    "final_tensors_finite": all(bool(torch.isfinite(t_).all()) for t_ in ck["adaptable"].values()),
                    "reconstructed_initial_sha256": init["sha256"], "initial_tensor_digests": init["tensors"],
                    "final_tensor_digests": final_digests,
                    "encoder_fingerprint_loaded": fp_before, "encoder_fingerprint_after_eval": fp_after,
                    "encoder_identity": ident, "batch_invariance": inv,
                    "trainable_during_eval": sum(p.numel() for p in model.parameters() if p.requires_grad),
                }
                log(f"{rid} acc={m['accuracy']:.2f} bacc={m['balanced_accuracy']:.2f} f1={m['macro_f1']:.2f} "
                    f"eval_s={secs:.1f}" + (f" inv={inv}" if inv else ""))
                del model, ck
                torch.cuda.empty_cache()

    # ---- historical M0: inference-only re-evaluation of the existing final checkpoints ----
    from trainers.biomedccpl import CustomCLIP
    from trainers.research_semantic import load_frozen_encoder
    from dassl.config import get_cfg_default
    from train import extend_cfg
    base = C.read(EXP / "BASELINE_REFERENCE.json")
    for pair in base["pairs"]:
        if pair["status"] != "HISTORICAL_MATCHED_PROTOCOL":
            continue
        k, seed = pair["K"], pair["seed"]
        rd = Path(pair["run_dir"])
        prov = C.read(rd / "run-provenance.json")
        cfg = get_cfg_default()
        extend_cfg(cfg)
        cfg.merge_from_file(str(C.ROOT / prov["job"]["config_path"]))
        cfg.freeze()
        if cfg.TRAINER.BIOMEDCCPL.ALPHA != C.ALPHA[k] or cfg.SEED != seed:
            raise ValueError("M0 config mismatch")
        ck_path = Path(pair["checkpoint"])
        ck_sha = C.sha_file(ck_path)
        backbone, _tok, ident = load_frozen_encoder("cpu")
        model = CustomCLIP(cfg, C.CLASSNAMES, backbone)
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        res = model.load_state_dict(ck["state_dict"], strict=False)
        model.to("cuda")
        for p in model.parameters():
            p.requires_grad_(False)
        from trainers.semantic_knowledge import model_fingerprint
        fp = model_fingerprint(model.biomedclip_model)
        t = time.perf_counter()
        logits = infer(model, imgs, bs)
        secs = time.perf_counter() - t
        hist = C.read(rd / "validation-predictions.json")
        hist_ids = [h["image_id"] for h in hist]
        hist_logits = torch.tensor([h["logits"] for h in hist])
        preds = logits.argmax(-1).tolist()
        cmp = {"same_image_order": hist_ids == [m_["image_id"] for m_ in manifest],
               "max_abs_logit_difference_vs_historical": float((hist_logits - logits).abs().max()),
               "prediction_mismatches_vs_historical": int(sum(h["prediction"] != p for h, p in zip(hist, preds))),
               "historical_labels_match": [h["label"] for h in hist] == labels}
        save_predictions(RAW / f"M0.K{k}.seed{seed}.reevaluated.json", f"M0.K{k}.seed{seed}", manifest, mhash, logits,
                         {"checkpoint": str(ck_path), "checkpoint_sha256": ck_sha, "note": "inference-only re-evaluation"})
        out["m0"][f"K{k}.seed{seed}"] = {
            "K": k, "seed": seed, "checkpoint_sha256": ck_sha, "checkpoint_sha256_expected": pair["checkpoint_sha256"],
            "checkpoint_epoch": ck["epoch"], "missing_keys": len(res.missing_keys), "unexpected_keys": len(res.unexpected_keys),
            "missing_key_examples": res.missing_keys[:5], "encoder_fingerprint_after_load": fp,
            "encoder_fingerprint_pinned": ident["model_fingerprint"],
            "reevaluated_metrics": metrics_from_predictions(labels, preds, 4), "comparison": cmp, "evaluation_seconds": secs}
        log(f"M0 K{k} seed{seed} reeval acc={out['m0'][f'K{k}.seed{seed}']['reevaluated_metrics']['accuracy']:.2f} {cmp}")
        del model, ck, backbone
        torch.cuda.empty_cache()

    out["gpu"] = torch.cuda.get_device_name(0)
    out["optimizer_constructed"] = False
    out["test_access"] = False
    C.write_json(RAW / "inference_results.json", out)
    log("DONE")


if __name__ == "__main__":
    main()
