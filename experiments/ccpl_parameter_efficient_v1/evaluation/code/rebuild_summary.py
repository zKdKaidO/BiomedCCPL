"""Rebuild raw/inference_results.json from artifacts persisted by the stopped eval_runs.py process.

eval_runs.py was stopped by the user after 45/45 new-checkpoint evaluations and 8/11 M0 parity
re-evaluations; its in-memory summary was never written. This script performs NO inference and NO
model construction: it reads the saved prediction files, hashes/loads checkpoint tensors on CPU, and
parses evaluation timings / invariance checks from raw_eval.log.
"""
import ast
import re
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parents[1]
EXP = EVAL.parent
sys.path.insert(0, str(EXP))
import pe_common as C  # noqa: E402
import torch  # noqa: E402
from tools.full_validation_protocol import metrics_from_predictions  # noqa: E402


def main():
    man = C.read(EVAL / "predictions/EVALUATION_MANIFEST.json")
    mhash = man["evaluation_manifest_sha256"]
    labels = [r["label"] for r in man["rows"]]
    ids = [r["image_id"] for r in man["rows"]]
    logtxt = (EVAL / "raw_eval.log").read_text(encoding="utf-8", errors="replace")
    secs = {m.group(1): float(m.group(2)) for m in re.finditer(r"^(BTMRI\.\S+) acc=.*?eval_s=([\d.]+)", logtxt, re.M)}
    inv = {m.group(1): ast.literal_eval(m.group(2)) for m in re.finditer(r"^(BTMRI\.\S+) acc=.*? inv=(\{.*\})$", logtxt, re.M)}
    out = {"evaluation_manifest_sha256": mhash, "sample_count": len(ids), "runs": {}, "m0": {},
           "rebuilt_from_persisted_artifacts": True, "optimizer_constructed": False, "test_access": False,
           "gpu": "NVIDIA GeForce RTX 5060 Ti"}
    for k in C.KS:
        for seed in C.SEEDS:
            for v in C.VARIANTS:
                rid = C.run_id(k, seed, v)
                p = C.read(EVAL / f"predictions/{rid}.json")
                if p["evaluation_manifest_sha256"] != mhash or [x["image_id"] for x in p["predictions"]] != ids \
                        or [x["label"] for x in p["predictions"]] != labels:
                    raise ValueError(f"{rid}: prediction file does not match evaluation manifest")
                lg = torch.tensor([x["logits"] for x in p["predictions"]])
                preds = [x["prediction"] for x in p["predictions"]]
                if lg.argmax(-1).tolist() != preds or not torch.isfinite(lg).all():
                    raise ValueError(f"{rid}: logits/predictions inconsistent")
                ckpt = C.CKPTS / f"{rid}.final.pt"
                ck = torch.load(ckpt, map_location="cpu", weights_only=False)
                fin = {n: C.tensor_digest(t) for n, t in ck["adaptable"].items()}
                bias_nonzero = None
                if v in ("M2", "M3"):  # bottleneck biases are initialised to exactly zero
                    bias_nonzero = {n: bool(t.abs().sum() > 0) for n, t in ck["adaptable"].items()
                                    if n.startswith("crossattention_layer.") and n.endswith(".bias")}
                out["runs"][rid] = {
                    "K": k, "seed": seed, "variant": v, "metrics": metrics_from_predictions(labels, preds, 4),
                    "evaluation_seconds": secs.get(rid), "checkpoint_sha256": C.sha_file(ckpt),
                    "prediction_file_checkpoint_sha256": p["checkpoint_sha256"], "checkpoint_meta": ck["meta"],
                    "final_adaptable_sha256_recomputed": C.digest(fin), "final_tensor_digests": fin,
                    "final_tensor_shapes": {n: list(t.shape) for n, t in ck["adaptable"].items()},
                    "final_tensors_finite": all(bool(torch.isfinite(t).all()) for t in ck["adaptable"].values()),
                    "bottleneck_bias_nonzero": bias_nonzero, "batch_invariance": inv.get(rid)}
    for f in sorted((EVAL / "raw").glob("M0.K*.seed*.reevaluated.json")):
        p = C.read(f)
        k, seed = map(int, re.match(r"M0\.K(\d+)\.seed(\d+)", f.name).groups())
        pair = next(x for x in C.read(EXP / "BASELINE_REFERENCE.json")["pairs"] if x["K"] == k and x["seed"] == seed)
        hist = C.read(Path(pair["run_dir"]) / "validation-predictions.json")
        lg = torch.tensor([x["logits"] for x in p["predictions"]])
        hl = torch.tensor([x["logits"] for x in hist])
        preds = [x["prediction"] for x in p["predictions"]]
        out["m0"][f"K{k}.seed{seed}"] = {
            "K": k, "seed": seed, "checkpoint_sha256": p["checkpoint_sha256"],
            "reevaluated_metrics": metrics_from_predictions(labels, preds, 4),
            "comparison": {"same_image_order": [x["image_id"] for x in hist] == ids,
                           "historical_labels_match": [x["label"] for x in hist] == labels,
                           "max_abs_logit_difference_vs_historical": float((lg - hl).abs().max()),
                           "prediction_mismatches_vs_historical": int(sum(a != b["prediction"] for a, b in zip(preds, hist)))},
            "encoder": "load_frozen_encoder verified pinned weights sha at load; state_dict loaded strict=False"}
    C.write_json(EVAL / "raw/inference_results.json", out)
    print(len(out["runs"]), "runs;", len(out["m0"]), "M0 parity checks:",
          {k: v["comparison"]["prediction_mismatches_vs_historical"] for k, v in out["m0"].items()})


if __name__ == "__main__":
    main()
