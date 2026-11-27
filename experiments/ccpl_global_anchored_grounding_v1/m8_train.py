"""Training engine for one M8 (GAVG) condition. No validation/TEST access.

Loop identical to M3 (pe_train.train_condition): seeding, loader, one SGD optimizer and one epoch-level
cosine scheduler spanning all 50 epochs (no restart), batch 1, stage switch at epoch 11. The only change
is the stage-2 objective: CE(s_F, y) + SAR with s_F = s_G + 0.5 (s_V - s_G), s_G from the frozen,
cached global text. Diagnostics are computed from the same forward under no_grad; no extra backward.
"""
import gc
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

import m8_common as M
from pe_train import adaptable_identity, build_optim, encoder_fingerprint, rng_state, set_rng_state, trainable_count


def build_model(cfg, device="cuda"):
    from trainers.research_semantic import load_frozen_encoder
    from m8_model import GAVGModel

    backbone, _tok, identity = load_frozen_encoder("cpu")
    model = GAVGModel(cfg, M.CLASSNAMES, backbone)
    model.freeze_all_but_adaptable()
    model.to(device)
    return model, identity


def stage_for_epoch(epoch):
    return 1 if epoch < M.STAGE1_EPOCHS else 2


@torch.no_grad()
def path_stats(logits, label):
    logits = logits.detach().float()
    top2 = logits.topk(2, dim=-1).values
    return {"acc": float((logits.argmax(-1) == label).float().mean() * 100),
            "ce": float(F.cross_entropy(logits, label)),
            "margin": float((top2[:, 0] - top2[:, 1]).mean()),
            "std": float(logits.std(dim=-1, correction=0).mean())}


def train_condition(k, seed, log, on_progress=None, max_steps=None, save=True, run_dir=None, stage_start=None):
    """Train one M8 condition. max_steps/save=False/stage_start are for the preflight smoke test only."""
    from dassl.utils import set_random_seed

    rid = M.run_id(k, seed)
    run_dir = Path(run_dir) if run_dir else M.RUNS / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    split = M.load_split()
    support = M.load_support(split, k, seed)
    cfg = M.build_cfg(k, seed, run_dir)
    device = "cuda"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU training forbidden")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    set_random_seed(seed)
    model, enc_identity = build_model(cfg, device)
    init_identity = adaptable_identity(model)
    enc_fp_before = encoder_fingerprint(model)
    loader = M.make_train_loader(cfg, split, support["records"])
    if len(loader.dataset) != 4 * k or len(loader) != 4 * k:
        raise ValueError("Wrong support loader size")
    optim, sched = build_optim(model, cfg)
    set_random_seed(seed)  # training RNG, separated from initialisation (Gate5/M3 convention)

    resume_path = run_dir / "resume.pt"
    start_epoch, global_step, stream = 0, 0, hashlib.sha256()
    stream_epochs, transitions, ctx_checks = [], [], []
    ctx_at_transition = tg_at_transition = None
    if save and resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        if ck["init_sha256"] != init_identity["sha256"] or ck["support_sha256"] != support["content_sha256"]:
            raise ValueError("Resume state does not match this condition's initialisation/support")
        named = dict(model.adaptable_named())
        with torch.no_grad():
            for n, t in ck["adaptable"].items():
                named[n].copy_(t.to(device))
        start_epoch, global_step = ck["epoch"], ck["global_step"]
        stream_epochs, transitions, ctx_checks = ck["stream_epochs"], ck["transitions"], ck["ctx_checks"]
        ctx_at_transition, tg_at_transition = ck["ctx_at_transition"], ck["tg_at_transition"]
        for e in stream_epochs:
            stream.update(e.encode())
        model.set_stage(stage_for_epoch(start_epoch - 1))
        if model.stage == 2:
            tg = model.build_global_text()
            if M.tensor_digest(tg) != tg_at_transition or M.tensor_digest(model.ctx_causal) != ctx_at_transition:
                raise ValueError("Resumed frozen context / global text cache mismatch")
        optim.load_state_dict(ck["optim"])
        for _ in range(start_epoch):
            sched.step()
        set_rng_state(ck["rng"])
        log(f"RESUME {rid} from epoch {start_epoch} step {global_step}")
    if stage_start == 2:  # smoke only: jump straight to stage 2 (no training claim)
        start_epoch = M.STAGE1_EPOCHS

    num_batches = len(loader)
    budget = M.steps(k)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    metrics_f = None
    if save:
        # Keep only records up to the (re)start step so an interrupted earlier attempt never leaves
        # duplicated / stale step records (amendment A1).
        mp = run_dir / "train_metrics.jsonl"
        kept = []
        if mp.exists():
            kept = [l for l in mp.read_text(encoding="utf-8").splitlines()
                    if l.strip() and json.loads(l)["step"] <= global_step]
        mp.write_text("".join(l + "\n" for l in kept), encoding="utf-8")
        metrics_f = mp.open("a", encoding="utf-8")
    first_step, stage_steps = None, {1: 0, 2: 0}
    try:
        for epoch in range(start_epoch, M.MAX_EPOCH):
            stage = stage_for_epoch(epoch)
            prev = stage_for_epoch(epoch - 1) if epoch > 0 else None
            model.set_stage(stage)
            if prev != stage or (stage == 2 and not model.global_ready):
                ev = {"epoch": epoch, "global_step": global_step, "to_stage": stage,
                      "trainable_parameters": trainable_count(model), "lr": optim.param_groups[0]["lr"],
                      "grounding_enabled": model.grounding_enabled}
                if stage == 2:
                    tg = model.build_global_text()
                    tg2 = model.build_global_text()
                    if not torch.equal(tg, tg2):
                        raise ValueError("Global text cache is not deterministic")
                    ctx_at_transition = M.tensor_digest(model.ctx_causal)
                    tg_at_transition = M.tensor_digest(tg)
                    ev["context_sha256_at_transition"] = ctx_at_transition
                    ev["global_text_sha256"] = tg_at_transition
                    ev["global_text_mode"] = "eval (dropout off), no_grad, cached once"
                if not (stage_start == 2 and prev is None):
                    transitions.append(ev)
                log(f"M8_STAGE_TRANSITION {json.dumps(ev)}")
            model.train()
            ep_hash = hashlib.sha256()
            for batch_idx, batch in enumerate(loader):
                img, label = batch["img"], batch["label"]
                ep_hash.update(img.numpy().tobytes())
                ep_hash.update(label.numpy().tobytes())
                img, label = img.to(device), label.to(device)
                if stage == 1:
                    logits, total, ce, sar = model(img, label)
                    out = None
                else:
                    out = model(img, label)
                    total, ce, sar = out["loss_total"], out["loss_ce"], out["loss_sar"]
                if not torch.isfinite(total):
                    raise FloatingPointError(f"Non-finite loss at step {global_step}")
                optim.zero_grad()
                total.backward()
                optim.step()
                global_step += 1
                stage_steps[stage] += 1
                lr = optim.param_groups[0]["lr"]
                rec = {"step": global_step, "epoch": epoch + 1, "batch": batch_idx + 1, "stage": stage,
                       "label": int(label[0]), "loss_total": total.item(), "loss_ce": ce.item(),
                       "loss_sar": sar.item(), "lr": lr}
                if stage == 1:
                    st = path_stats(logits, label)
                    rec.update({"acc_G": st["acc"], "ce_G": st["ce"], "margin_G": st["margin"], "std_G": st["std"]})
                else:
                    for tag, key in (("F", "s_F"), ("G", "s_G"), ("V", "s_V")):
                        st = path_stats(out[key], label)
                        rec.update({f"acc_{tag}": st["acc"], f"ce_{tag}": st["ce"], f"margin_{tag}": st["margin"],
                                    f"std_{tag}": st["std"]})
                if first_step is None:
                    first_step = rec
                    log(f"FIRST_OPTIMIZER_STEP {rid} {json.dumps(rec)}")
                if metrics_f:
                    metrics_f.write(json.dumps(rec) + "\n")
                if global_step % 40 == 0 or global_step == budget["total"] or global_step <= 2:
                    log(f"{rid} ep {epoch + 1}/{M.MAX_EPOCH} step {global_step}/{budget['total']} stage {stage} "
                        f"loss {rec['loss_total']:.4f} ce {rec['loss_ce']:.4f} sar {rec['loss_sar']:.5f} lr {lr:.3e}")
                    if metrics_f:
                        metrics_f.flush()
                    if on_progress:
                        on_progress({"run_id": rid, "epoch": epoch + 1, "global_step": global_step,
                                     "total_steps": budget["total"], "stage": stage, "last": rec})
                if max_steps and stage_steps[1] + stage_steps[2] >= max_steps:
                    return {"smoke": True, "steps": stage_steps, "first_step": first_step, "model": model,
                            "init_identity": init_identity, "enc_fp_before": enc_fp_before, "last_out": out,
                            "last_label": label, "optim": optim}
                if batch_idx + 1 == num_batches:
                    sched.step()  # epoch-level (original)
            stream_epochs.append(ep_hash.hexdigest())
            stream.update(stream_epochs[-1].encode())
            if stage == 2:
                h = M.tensor_digest(model.ctx_causal)
                ctx_checks.append({"epoch": epoch + 1, "context_sha256": h, "bit_exact": h == ctx_at_transition})
                if h != ctx_at_transition:
                    raise ValueError(f"Frozen context changed during stage 2 at epoch {epoch + 1}")
            if save and ((epoch + 1) % 5 == 0) and (epoch + 1) < M.MAX_EPOCH:
                ck = {"epoch": epoch + 1, "global_step": global_step, "init_sha256": init_identity["sha256"],
                      "support_sha256": support["content_sha256"],
                      "adaptable": {n: p.detach().cpu().clone() for n, p in model.adaptable_named()},
                      "optim": optim.state_dict(), "rng": rng_state(), "stream_epochs": stream_epochs,
                      "transitions": transitions, "ctx_checks": ctx_checks,
                      "ctx_at_transition": ctx_at_transition, "tg_at_transition": tg_at_transition}
                tmp = resume_path.with_suffix(".pt.tmp")
                torch.save(ck, tmp)
                tmp.replace(resume_path)
                log(f"{rid} resume state saved at epoch {epoch + 1}")
    finally:
        if metrics_f:
            metrics_f.close()

    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    if global_step != budget["total"]:
        raise ValueError(f"Optimizer step count {global_step} != budget {budget['total']}")
    enc_fp_after = encoder_fingerprint(model)
    if enc_fp_after != enc_fp_before or enc_fp_before != enc_identity["model_fingerprint"]:
        raise ValueError("Frozen BiomedCLIP weights changed during training")
    if len(ctx_checks) != M.MAX_EPOCH - M.STAGE1_EPOCHS or not all(c["bit_exact"] for c in ctx_checks):
        raise ValueError("Context freeze record incomplete")

    adaptable = {n: p.detach().cpu().clone() for n, p in model.adaptable_named()}
    M.CKPTS.mkdir(parents=True, exist_ok=True)
    ckpt_path = M.CKPTS / f"{rid}.final.pt"
    if ckpt_path.exists():
        if (run_dir / "COMPLETE.json").exists():
            raise FileExistsError(f"Refusing to overwrite completed {ckpt_path}")
        ckpt_path.replace(ckpt_path.with_name(ckpt_path.name + f".orphan-{int(time.time())}"))
    meta = {"run_id": rid, "dataset": M.DATASET, "K": k, "seed": seed, "variant": M.VARIANT, "gamma": M.GAMMA,
            "alpha": cfg.TRAINER.BIOMEDCCPL.ALPHA, "epochs": M.MAX_EPOCH, "optimizer_steps": global_step,
            "stage_steps_this_attempt": stage_steps, "budget": budget,
            "encoder_identity": enc_identity, "split_content_sha256": split["content_sha256"],
            "support_content_sha256": support["content_sha256"], "support_path": str(M.support_path(k, seed)),
            "initial_adaptable_sha256": init_identity["sha256"],
            "context_sha256": ctx_at_transition, "global_text_sha256": tg_at_transition,
            "reconstruction": "m8_model.GAVGModel(build_cfg(K,seed), CLASSNAMES, load_frozen_encoder()); load "
                              "'adaptable'; set_stage(2); build_global_text(); forward_paths()",
            "config_source": str(M.C3.BASE_CONFIGS / f"K{k}.E0.yaml")}
    tmp = ckpt_path.with_suffix(".pt.tmp")
    torch.save({"adaptable": adaptable, "t_global": model.t_global.detach().cpu().clone(), "meta": meta}, tmp)
    tmp.replace(ckpt_path)
    complete = M.seal({
        **meta, "status": "COMPLETE", "checkpoint": str(ckpt_path), "checkpoint_sha256": M.sha_file(ckpt_path),
        "final_adaptable_sha256": M.digest({n: M.tensor_digest(t) for n, t in adaptable.items()}),
        "adaptable_parameters": sum(t.numel() for t in adaptable.values()),
        "data_stream_sha256": stream.hexdigest(), "data_stream_epochs": len(stream_epochs),
        "data_stream_epoch_sha256": stream_epochs,
        "stage_transitions": transitions, "context_freeze_checks": ctx_checks,
        "training_seconds_this_attempt": seconds, "resumed_from_epoch": start_epoch,
        "stage1_route": "EXECUTED_IN_M8_RUN (independent two-stage training from original initialisation)",
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "gpu": torch.cuda.get_device_name(0), "test_access": False, "validation_access": False})
    M.write_json(run_dir / "COMPLETE.json", complete, new=True)
    if resume_path.exists():
        resume_path.unlink()
    del model, optim, sched, loader
    gc.collect()
    torch.cuda.empty_cache()
    return complete
