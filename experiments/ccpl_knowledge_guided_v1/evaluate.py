"""Inference-only evaluation of the 15 final M5 checkpoints (plain M3-architecture model; medical bank never loaded) on the audited Gate5 clean
validation split, reusing the established eval helpers unchanged. No optimizer, no gradients,
no TEST rows, no historical model execution. Each checkpoint is evaluated once (an existing
prediction file is never overwritten).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kg_common as G  # noqa: E402
from kg_common import PE  # noqa: E402
sys.path.insert(0, str(G.PE_EXP / "evaluation" / "code"))
import eval_runs as E  # noqa: E402
import torch  # noqa: E402

PRED, RAW = G.EXP / "evaluation" / "predictions", G.EXP / "evaluation" / "raw"
EXPECTED_MANIFEST = "f0ebfa81ab182dc619aa280c519a7f988eb72ca06d56047bd72b9d2c07655be6"


def main():
    from tools.full_validation_protocol import metrics_from_predictions
    from pe_train import build_model as build_m3_arch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    PRED.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    split = PE.load_split()
    rows, manifest, mhash = E.val_rows_and_manifest(split)
    if mhash != EXPECTED_MANIFEST:
        raise ValueError(f"Validation manifest hash {mhash} != audited {EXPECTED_MANIFEST}")
    imgs, labels, sig, bs = E.preprocess_validation(split, rows)
    G.write_json(PRED / "EVALUATION_MANIFEST.json", {"evaluation_manifest_sha256": mhash, "sample_count": len(rows),
                 "class_map": E.CLASS_MAP, "preprocessing_signature": sig, "batch_size": bs, "test_access": False})
    out_path = RAW / "eval_results.json"
    out = G.read(out_path) if out_path.exists() else {"evaluation_manifest_sha256": mhash, "runs": {}}
    for k, seed in G.queue_rows():
        rid = G.run_id(k, seed)
        pf = PRED / f"{rid}.json"
        if pf.exists() and rid in out["runs"]:
            print(f"{rid} already evaluated; skipped", flush=True)
            continue
        comp = G.read(G.RUNS / rid / "COMPLETE.json")
        ckpt = G.CKPTS / f"{rid}.final.pt"
        ck_sha = G.sha_file(ckpt)
        if G.seal(comp) != comp or ck_sha != comp["checkpoint_sha256"]:
            raise ValueError(f"{rid}: COMPLETE seal / checkpoint hash mismatch")
        cfg = PE.build_cfg(k, seed)
        model, ident = build_m3_arch(cfg, "M3")
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        named = dict(model.adaptable_named())
        if set(ck["adaptable"]) != set(named) or any(ck["adaptable"][n].shape != named[n].shape for n in named):
            raise ValueError(f"{rid}: checkpoint names/shapes mismatch")
        with torch.no_grad():
            for n, t in ck["adaptable"].items():
                named[n].copy_(t.cuda())
        model.grounding_enabled = True
        if model.alpha != PE.ALPHA[k] or hasattr(model, "med_bank"):
            raise ValueError("inference must be M3 with fixed alpha and no bank")
        for p in model.parameters():
            p.requires_grad_(False)
        t0 = time.perf_counter()
        logits = E.infer(model, imgs, bs)
        torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        preds = E.save_predictions(pf, rid, manifest, mhash, logits,
                                   {"checkpoint": str(ckpt), "checkpoint_sha256": ck_sha, "alpha_inference": model.alpha, "medical_bank_loaded": False})
        m = metrics_from_predictions(labels, preds, 4)
        out["runs"][rid] = {"K": k, "seed": seed, "metrics": m, "evaluation_seconds": secs, "checkpoint_sha256": ck_sha,
                            "alpha_inference": model.alpha, "grounding_enabled": model.grounding_enabled,
                            "adaptable_parameters": sum(t.numel() for t in ck["adaptable"].values())}
        G.write_json(out_path, out)
        print(f"{rid} acc={m['accuracy']:.2f} f1={m['macro_f1']:.2f} bacc={m['balanced_accuracy']:.2f} eval_s={secs:.1f}",
              flush=True)
        del model, ck
        torch.cuda.empty_cache()
    out.update({"gpu": torch.cuda.get_device_name(0), "optimizer_constructed": False, "test_access": False,
                "historical_models_executed": 0})
    G.write_json(out_path, out)
    print("DONE", len(out["runs"]))


if __name__ == "__main__":
    main()
