"""Training engine for one M1/M2/M3 condition. No validation/TEST evaluation.

Replicates the Dassl TrainerX loop used by the historical M0 (Gate5 E0) runs:
model.train(); one fresh loader iterator per epoch; zero_grad/backward/step per
batch; epoch-level scheduler step after the last batch. Initialisation and
training RNG are seeded exactly as Gate5 (set_random_seed(seed) before model
construction, again before training).
"""
import gc
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

import pe_common as C


def build_model(cfg, variant, device="cuda"):
    from trainers.research_semantic import load_frozen_encoder
    from pe_model import SingleBranchCCPL

    backbone, _tokenizer, identity = load_frozen_encoder("cpu")
    model = SingleBranchCCPL(cfg, C.CLASSNAMES, backbone, variant)
    model.freeze_all_but_adaptable()
    model.to(device)
    return model, identity


def adaptable_identity(model):
    tensors = {n: C.tensor_digest(p) for n, p in model.adaptable_named()}
    return {"scalars": sum(p.numel() for _, p in model.adaptable_named()), "tensors": tensors, "sha256": C.digest(tensors)}


def trainable_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def encoder_fingerprint(model):
    h = hashlib.sha256()
    for name, t in sorted(model.biomedclip_model.state_dict().items()):
        h.update(name.encode())
        h.update(C.tensor_digest(t).encode())
    return h.hexdigest()


def rng_state():
    return {"torch": torch.random.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
            "numpy": np.random.get_state(), "python": random.getstate()}


def set_rng_state(s):
    torch.random.set_rng_state(s["torch"])
    torch.cuda.set_rng_state_all(s["cuda"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])


def build_optim(model, cfg):
    from dassl.optim import build_optimizer, build_lr_scheduler
    optim = build_optimizer(model, cfg.OPTIM)
    sched = build_lr_scheduler(optim, cfg.OPTIM)
    return optim, sched


def stage_for_epoch(variant, epoch):
    if variant != "M3":
        return None
    return 1 if epoch < C.M3_STAGE1_EPOCHS else 2


def apply_stage(model, variant, stage):
    if variant == "M3":
        model.set_stage(stage)


def train_condition(k, seed, variant, log, on_progress=None, max_steps=None, save=True, run_dir=None):
    """Train one condition. max_steps/save=False are for smoke tests only."""
    from dassl.utils import set_random_seed

    rid = C.run_id(k, seed, variant)
    run_dir = Path(run_dir) if run_dir else C.RUNS / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    split = C.load_split()
    support = C.load_support(split, k, seed)
    cfg = C.build_cfg(k, seed, run_dir)
    device = "cuda"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU training forbidden")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    set_random_seed(seed)
    model, enc_identity = build_model(cfg, variant, device)
    init_identity = adaptable_identity(model)
    enc_fp_before = encoder_fingerprint(model)
    loader = C.make_train_loader(cfg, split, support["records"])
    if len(loader.dataset) != 4 * k or len(loader) != 4 * k:
        raise ValueError("Wrong support loader size")
    optim, sched = build_optim(model, cfg)
    set_random_seed(seed)  # training RNG, separated from initialisation (Gate5 convention)

    resume_path = run_dir / "resume.pt"
    start_epoch, global_step, stream = 0, 0, hashlib.sha256()
    stream_epochs, transitions = [], []
    if save and resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        if ck["init_sha256"] != init_identity["sha256"] or ck["support_sha256"] != support["content_sha256"]:
            raise ValueError("Resume state does not match this condition's initialisation/support")
        named = dict(model.adaptable_named())
        with torch.no_grad():
            for n, t in ck["adaptable"].items():
                named[n].copy_(t.to(device))
        start_epoch, global_step = ck["epoch"], ck["global_step"]
        stream_epochs, transitions = ck["stream_epochs"], ck["transitions"]
        for e in stream_epochs:
            stream.update(e.encode())
        if variant == "M3":
            apply_stage(model, variant, stage_for_epoch(variant, start_epoch - 1))
        optim.load_state_dict(ck["optim"])
        for _ in range(start_epoch):
            sched.step()
        set_rng_state(ck["rng"])
        log(f"RESUME {rid} from epoch {start_epoch} step {global_step}")

    num_batches = len(loader)
    total_steps = C.steps_per_run(k)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    metrics_f = (run_dir / "train_metrics.jsonl").open("a", encoding="utf-8") if save else None
    first_step = None
    try:
        for epoch in range(start_epoch, C.MAX_EPOCH):
            stage = stage_for_epoch(variant, epoch)
            if variant == "M3":
                prev = stage_for_epoch(variant, epoch - 1) if epoch > 0 else None
                apply_stage(model, variant, stage)
                if prev != stage:
                    ev = {"epoch": epoch, "global_step": global_step, "to_stage": stage,
                          "trainable_parameters": trainable_count(model), "lr": optim.param_groups[0]["lr"],
                          "grounding_enabled": model.grounding_enabled}
                    if stage == 2:
                        ev["context_sha256_at_transition"] = C.tensor_digest(model.ctx_causal)
                    transitions.append(ev)
                    log(f"M3_STAGE_TRANSITION {json.dumps(ev)}")
            model.train()
            ep_hash = hashlib.sha256()
            for batch_idx, batch in enumerate(loader):
                img, label = batch["img"], batch["label"]
                ep_hash.update(img.numpy().tobytes())
                ep_hash.update(label.numpy().tobytes())
                img, label = img.to(device), label.to(device)
                logits, total, ce, sar = model(img, label)
                if not torch.isfinite(total):
                    raise FloatingPointError(f"Non-finite loss at step {global_step}")
                optim.zero_grad()
                total.backward()
                optim.step()
                global_step += 1
                lr = optim.param_groups[0]["lr"]
                rec = {"step": global_step, "epoch": epoch + 1, "batch": batch_idx + 1, "stage": stage,
                       "loss_total": total.item(), "loss_ce": ce.item(), "loss_sar": sar.item(), "lr": lr,
                       "acc": float((logits.argmax(-1) == label).float().mean().item() * 100)}
                if first_step is None:
                    first_step = rec
                    log(f"FIRST_OPTIMIZER_STEP {rid} {json.dumps(rec)}")
                if metrics_f:
                    metrics_f.write(json.dumps(rec) + "\n")
                if global_step % 20 == 0 or global_step == total_steps or global_step <= 3:
                    log(f"{rid} ep {epoch + 1}/{C.MAX_EPOCH} step {global_step}/{total_steps} stage {stage} "
                        f"loss {rec['loss_total']:.4f} ce {rec['loss_ce']:.4f} sar {rec['loss_sar']:.5f} lr {lr:.3e}")
                    if metrics_f:
                        metrics_f.flush()
                    if on_progress:
                        on_progress({"run_id": rid, "epoch": epoch + 1, "global_step": global_step,
                                     "total_steps": total_steps, "stage": stage, "last": rec})
                if max_steps and global_step >= max_steps:
                    return {"smoke": True, "steps": global_step, "first_step": first_step, "model": model,
                            "init_identity": init_identity, "enc_fp_before": enc_fp_before,
                            "stream_partial": ep_hash.hexdigest()}
                if batch_idx + 1 == num_batches:
                    sched.step()  # epoch-level, as BIOMEDCCPL_BiomedCLIP.forward_backward
            stream_epochs.append(ep_hash.hexdigest())
            stream.update(stream_epochs[-1].encode())
            if save and ((epoch + 1) % 5 == 0) and (epoch + 1) < C.MAX_EPOCH:
                ck = {"epoch": epoch + 1, "global_step": global_step, "init_sha256": init_identity["sha256"],
                      "support_sha256": support["content_sha256"],
                      "adaptable": {n: p.detach().cpu().clone() for n, p in model.adaptable_named()},
                      "optim": optim.state_dict(), "rng": rng_state(), "stream_epochs": stream_epochs,
                      "transitions": transitions}
                tmp = resume_path.with_suffix(".pt.tmp")
                torch.save(ck, tmp)
                tmp.replace(resume_path)
                log(f"{rid} resume state saved at epoch {epoch + 1}")
    finally:
        if metrics_f:
            metrics_f.close()

    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    if global_step != total_steps and start_epoch == 0:
        raise ValueError(f"Optimizer step count {global_step} != budget {total_steps}")
    if global_step != total_steps:
        raise ValueError(f"Optimizer step count {global_step} != budget {total_steps} after resume")
    enc_fp_after = encoder_fingerprint(model)
    if enc_fp_after != enc_fp_before or enc_fp_before != enc_identity["model_fingerprint"]:
        raise ValueError("Frozen BiomedCLIP weights changed during training")

    adaptable = {n: p.detach().cpu().clone() for n, p in model.adaptable_named()}
    C.CKPTS.mkdir(parents=True, exist_ok=True)
    ckpt_path = C.CKPTS / f"{rid}.final.pt"
    if ckpt_path.exists():
        if (run_dir / "COMPLETE.json").exists():
            raise FileExistsError(f"Refusing to overwrite completed {ckpt_path}")
        # Orphan from this experiment's own interrupted finalisation: keep it, set aside.
        ckpt_path.replace(ckpt_path.with_name(ckpt_path.name + f".orphan-{int(time.time())}"))
    meta = {"run_id": rid, "dataset": C.DATASET, "K": k, "seed": seed, "variant": variant,
            "alpha": cfg.TRAINER.BIOMEDCCPL.ALPHA, "epochs": C.MAX_EPOCH, "optimizer_steps": global_step,
            "encoder_identity": enc_identity, "split_content_sha256": split["content_sha256"],
            "support_content_sha256": support["content_sha256"], "support_path": str(C.support_path(k, seed)),
            "initial_adaptable_sha256": init_identity["sha256"],
            "reconstruction": "pe_model.SingleBranchCCPL(build_cfg(K,seed), CLASSNAMES, load_frozen_encoder(), variant)"
                              "; load 'adaptable' into named parameters; model.grounding_enabled=True for inference",
            "config_source": str(C.BASE_CONFIGS / f"K{k}.E0.yaml")}
    tmp = ckpt_path.with_suffix(".pt.tmp")
    torch.save({"adaptable": adaptable, "meta": meta}, tmp)
    tmp.replace(ckpt_path)
    complete = C.seal({
        **meta, "status": "COMPLETE", "checkpoint": str(ckpt_path), "checkpoint_sha256": C.sha_file(ckpt_path),
        "final_adaptable_sha256": C.digest({n: C.tensor_digest(t) for n, t in adaptable.items()}),
        "adaptable_parameters": sum(t.numel() for t in adaptable.values()),
        "data_stream_sha256": stream.hexdigest(), "data_stream_epochs": len(stream_epochs),
        "m3_stage_transitions": transitions, "training_seconds_this_attempt": seconds,
        "resumed_from_epoch": start_epoch, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "gpu": torch.cuda.get_device_name(0), "test_access": False, "validation_access": False})
    C.write_json(run_dir / "COMPLETE.json", complete, new=True)
    if resume_path.exists():
        resume_path.unlink()
    del model, optim, sched, loader
    gc.collect()
    torch.cuda.empty_cache()
    return complete
