"""Training engine for one M9 (CBCL) condition. No validation/TEST access.

Stage 1 (epochs 1-10): byte-for-byte the M8 loop (Dassl loader with its RandomSampler, batch 1, one update
per image, CE(s_G)+SAR, train-mode text encoder).
Stage 2 (epochs 11-50): M8 model and objective ell = CE(s_F, y) + SAR per image, but images are presented
in class-balanced groups (one image per class, private-RNG order) with gradient accumulation:
zero_grad once, backward(ell / C) for each of the C images (physical batch 1, graphs freed after each
backward), one optimizer step per group. Same SGD/scheduler objects as M8 (one per run, epoch-level cosine,
no restart, no LR scaling). Images are loaded through the same Dataset/transform (global torch RNG for
augmentation, as in the loader).
"""
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

import m9_common as M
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


def grad_norm(params):
    sq, any_grad = 0.0, False
    for p in params:
        if p.grad is not None:
            any_grad = True
            sq += float(p.grad.detach().float().pow(2).sum())
    return math.sqrt(sq) if any_grad else 0.0


def _truncate(path, key, limit):
    kept = []
    if path.exists():
        kept = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l)[key] <= limit]
    path.write_text("".join(l + "\n" for l in kept), encoding="utf-8")
    return path.open("a", encoding="utf-8")


def stage2_item(dataset, idx):
    item = dataset[idx]
    return item["img"].unsqueeze(0), torch.tensor([item["label"]], dtype=torch.long)


def train_condition(k, seed, log, on_progress=None, max_updates=None, save=True, run_dir=None, stage_start=None):
    """Train one M9 condition. max_updates/save=False/stage_start are for the preflight smoke test only."""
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
    if len(loader.dataset) != M.NUM_CLASSES * k or len(loader) != M.NUM_CLASSES * k:
        raise ValueError("Wrong support loader size")
    dataset = loader.dataset
    labels = [d.label for d in dataset.data_source]
    optim, sched = build_optim(model, cfg)
    set_random_seed(seed)  # training RNG, separated from initialisation (Gate5/M3/M8 convention)

    resume_path = run_dir / "resume.pt"
    start_epoch, n_pres, n_upd, stream = 0, 0, 0, hashlib.sha256()
    stream_epochs, transitions, ctx_checks, order_hashes = [], [], [], []
    ctx_at_transition = tg_at_transition = None
    if save and resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        if ck["init_sha256"] != init_identity["sha256"] or ck["support_sha256"] != support["content_sha256"]:
            raise ValueError("Resume state does not match this condition's initialisation/support")
        named = dict(model.adaptable_named())
        with torch.no_grad():
            for n, t in ck["adaptable"].items():
                named[n].copy_(t.to(device))
        start_epoch, n_pres, n_upd = ck["epoch"], ck["presentations"], ck["updates"]
        stream_epochs, transitions, ctx_checks = ck["stream_epochs"], ck["transitions"], ck["ctx_checks"]
        order_hashes = ck["order_hashes"]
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
        log(f"RESUME {rid} from epoch {start_epoch} presentations {n_pres} updates {n_upd}")
    if stage_start == 2:  # smoke only
        start_epoch = M.STAGE1_EPOCHS

    B = M.budget(k)
    C = M.NUM_CLASSES
    trainable_g = [p for n, p in model.adaptable_named() if n != "ctx_causal"]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pres_f = upd_f = None
    if save:
        pres_f = _truncate(run_dir / "train_presentations.jsonl", "presentation", n_pres)
        upd_f = _truncate(run_dir / "train_updates.jsonl", "update", n_upd)
    first, done_this_attempt = None, {"presentations": 0, "updates": 0}
    smoke_trace = []

    def record_pres(rec):
        nonlocal first
        if first is None:
            first = rec
            log(f"FIRST_PRESENTATION {rid} {json.dumps(rec)}")
        if pres_f:
            pres_f.write(json.dumps(rec) + "\n")

    try:
        for epoch in range(start_epoch, M.MAX_EPOCH):
            stage = stage_for_epoch(epoch)
            prev = stage_for_epoch(epoch - 1) if epoch > 0 else None
            model.set_stage(stage)
            if prev != stage or (stage == 2 and not model.global_ready):
                ev = {"epoch": epoch, "presentations": n_pres, "updates": n_upd, "to_stage": stage,
                      "trainable_parameters": trainable_count(model), "lr": optim.param_groups[0]["lr"],
                      "grounding_enabled": model.grounding_enabled}
                if stage == 2:
                    tg = model.build_global_text()
                    if not torch.equal(tg, model.build_global_text()):
                        raise ValueError("Global text cache is not deterministic")
                    ctx_at_transition = M.tensor_digest(model.ctx_causal)
                    tg_at_transition = M.tensor_digest(tg)
                    ev.update({"context_sha256_at_transition": ctx_at_transition, "global_text_sha256": tg_at_transition,
                               "global_text_mode": "eval (dropout off), no_grad, cached once (M8 procedure)",
                               "sampler": "class-balanced groups, gradient accumulation, one update per group"})
                transitions.append(ev)
                log(f"M9_STAGE_TRANSITION {json.dumps(ev)}")
            model.train()
            ep_hash = hashlib.sha256()
            lr = optim.param_groups[0]["lr"]
            if stage == 1:
                for batch_idx, batch in enumerate(loader):  # unchanged M8 stage 1
                    img, label = batch["img"], batch["label"]
                    ep_hash.update(img.numpy().tobytes())
                    ep_hash.update(label.numpy().tobytes())
                    img, label = img.to(device), label.to(device)
                    logits, total, ce, sar = model(img, label)
                    if not torch.isfinite(total):
                        raise FloatingPointError(f"Non-finite loss at presentation {n_pres}")
                    optim.zero_grad()
                    total.backward()
                    gn = grad_norm(model.context_params())
                    optim.step()
                    n_pres += 1
                    n_upd += 1
                    done_this_attempt["presentations"] += 1
                    done_this_attempt["updates"] += 1
                    st = path_stats(logits, label)
                    record_pres({"presentation": n_pres, "update": n_upd, "epoch": epoch + 1, "stage": 1, "group": batch_idx + 1,
                                 "pos": 1, "label": int(label[0]), "index": int(batch["index"][0]), "loss_total": total.item(),
                                 "loss_ce": ce.item(), "loss_sar": sar.item(), "lr": lr, "acc_G": st["acc"], "ce_G": st["ce"],
                                 "margin_G": st["margin"], "std_G": st["std"]})
                    if upd_f:
                        upd_f.write(json.dumps({"update": n_upd, "epoch": epoch + 1, "stage": 1, "images": 1, "lr": lr,
                                                "grad_norm": gn, "finite": math.isfinite(gn), "zero": gn == 0.0}) + "\n")
                    if max_updates and done_this_attempt["updates"] >= max_updates:
                        return {"smoke": True, "done": done_this_attempt, "first": first, "model": model,
                                "init_identity": init_identity, "enc_fp_before": enc_fp_before, "optim": optim,
                                "stream_partial": ep_hash.hexdigest()}
                    if batch_idx + 1 == len(loader):
                        sched.step()
                order_hashes.append({"epoch": epoch + 1, "stage": 1, "order": "Dassl RandomSampler (global RNG), unchanged"})
            else:
                groups = M.balanced_groups(labels, seed, epoch + 1)
                flat = [i for g in groups for i in g]
                if len(groups) != k or sorted(flat) != list(range(C * k)) or any(
                        sorted(labels[i] for i in g) != list(range(C)) for g in groups):
                    raise ValueError("Balanced grouping invariant violated")
                order_hashes.append({"epoch": epoch + 1, "stage": 2, "order_sha256": M.order_hash(groups),
                                     "sampler_seed": M.sampler_seed(seed, epoch + 1)})
                for gi, grp in enumerate(groups):
                    optim.zero_grad(set_to_none=True)
                    for pos, idx in enumerate(grp):
                        img, label = stage2_item(dataset, idx)
                        ep_hash.update(img.numpy().tobytes())
                        ep_hash.update(label.numpy().tobytes())
                        img, label = img.to(device), label.to(device)
                        out = model(img, label)
                        total = out["loss_total"]
                        if not torch.isfinite(total):
                            raise FloatingPointError(f"Non-finite loss at presentation {n_pres}")
                        (total / C).backward()  # whole per-image objective (CE + SAR) divided by C exactly once
                        n_pres += 1
                        done_this_attempt["presentations"] += 1
                        rec = {"presentation": n_pres, "update": n_upd + 1, "epoch": epoch + 1, "stage": 2, "group": gi + 1,
                               "pos": pos + 1, "label": int(label[0]), "index": idx, "loss_total": total.item(),
                               "loss_ce": out["loss_ce"].item(), "loss_sar": out["loss_sar"].item(), "lr": lr}
                        for tag, key in (("F", "s_F"), ("G", "s_G"), ("V", "s_V")):
                            st = path_stats(out[key], label)
                            rec.update({f"acc_{tag}": st["acc"], f"ce_{tag}": st["ce"], f"margin_{tag}": st["margin"],
                                        f"std_{tag}": st["std"]})
                        record_pres(rec)
                        del out, total
                    gn = grad_norm(trainable_g)
                    finite = math.isfinite(gn)
                    if max_updates:
                        smoke_trace.append({"group": [labels[i] for i in grp], "grad_norm": gn})
                    if not finite:
                        raise FloatingPointError(f"Non-finite accumulated gradient at update {n_upd + 1}")
                    optim.step()
                    n_upd += 1
                    done_this_attempt["updates"] += 1
                    if upd_f:
                        upd_f.write(json.dumps({"update": n_upd, "epoch": epoch + 1, "stage": 2, "group": gi + 1,
                                                "images": len(grp), "labels": [labels[i] for i in grp], "indices": grp,
                                                "lr": lr, "grad_norm": gn, "finite": finite, "zero": gn == 0.0}) + "\n")
                    if max_updates and done_this_attempt["updates"] >= max_updates:
                        return {"smoke": True, "done": done_this_attempt, "first": first, "model": model, "trace": smoke_trace,
                                "init_identity": init_identity, "enc_fp_before": enc_fp_before, "optim": optim}
                sched.step()  # epoch-level, after the last update of the epoch (original)
                h = M.tensor_digest(model.ctx_causal)
                ctx_checks.append({"epoch": epoch + 1, "context_sha256": h, "bit_exact": h == ctx_at_transition})
                if h != ctx_at_transition:
                    raise ValueError(f"Frozen context changed during stage 2 at epoch {epoch + 1}")
            stream_epochs.append(ep_hash.hexdigest())
            stream.update(stream_epochs[-1].encode())
            if pres_f:
                pres_f.flush(), upd_f.flush()
            log(f"{rid} ep {epoch + 1}/{M.MAX_EPOCH} stage {stage} presentations {n_pres}/{B['total_presentations']} "
                f"updates {n_upd}/{B['total_updates']} lr {lr:.3e}")
            if on_progress:
                on_progress({"run_id": rid, "epoch": epoch + 1, "presentations": n_pres, "updates": n_upd,
                             "total_updates": B["total_updates"], "stage": stage})
            if save and ((epoch + 1) % 5 == 0) and (epoch + 1) < M.MAX_EPOCH:
                ck = {"epoch": epoch + 1, "presentations": n_pres, "updates": n_upd, "init_sha256": init_identity["sha256"],
                      "support_sha256": support["content_sha256"],
                      "adaptable": {n: p.detach().cpu().clone() for n, p in model.adaptable_named()},
                      "optim": optim.state_dict(), "rng": rng_state(), "stream_epochs": stream_epochs,
                      "transitions": transitions, "ctx_checks": ctx_checks, "order_hashes": order_hashes,
                      "ctx_at_transition": ctx_at_transition, "tg_at_transition": tg_at_transition}
                tmp = resume_path.with_suffix(".pt.tmp")
                torch.save(ck, tmp)
                tmp.replace(resume_path)
                log(f"{rid} resume state saved at epoch {epoch + 1}")
    finally:
        for f in (pres_f, upd_f):
            if f:
                f.close()

    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    if n_pres != B["total_presentations"] or n_upd != B["total_updates"]:
        raise ValueError(f"Budget mismatch: presentations {n_pres}/{B['total_presentations']} updates {n_upd}/{B['total_updates']}")
    if encoder_fingerprint(model) != enc_fp_before or enc_fp_before != enc_identity["model_fingerprint"]:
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
            "alpha": cfg.TRAINER.BIOMEDCCPL.ALPHA, "epochs": M.MAX_EPOCH, "image_presentations": n_pres,
            "optimizer_updates": n_upd, "budget": B, "done_this_attempt": done_this_attempt,
            "encoder_identity": enc_identity, "split_content_sha256": split["content_sha256"],
            "support_content_sha256": support["content_sha256"], "support_path": str(M.support_path(k, seed)),
            "initial_adaptable_sha256": init_identity["sha256"],
            "context_sha256": ctx_at_transition, "global_text_sha256": tg_at_transition,
            "reconstruction": "m8_model.GAVGModel(build_cfg(K,seed), CLASSNAMES, load_frozen_encoder()); load 'adaptable'; "
                              "set_stage(2); build_global_text(); forward_paths()  (identical to M8 inference)",
            "config_source": str(M.C3.BASE_CONFIGS / f"K{k}.E0.yaml")}
    tmp = ckpt_path.with_suffix(".pt.tmp")
    torch.save({"adaptable": adaptable, "t_global": model.t_global.detach().cpu().clone(), "meta": meta}, tmp)
    tmp.replace(ckpt_path)
    complete = M.seal({
        **meta, "status": "COMPLETE", "checkpoint": str(ckpt_path), "checkpoint_sha256": M.sha_file(ckpt_path),
        "final_adaptable_sha256": M.digest({n: M.tensor_digest(t) for n, t in adaptable.items()}),
        "adaptable_parameters": sum(t.numel() for t in adaptable.values()),
        "data_stream_sha256": stream.hexdigest(), "data_stream_epoch_sha256": stream_epochs,
        "sample_order_hashes": order_hashes, "sampler_policy": M.SAMPLER_POLICY,
        "stage_transitions": transitions, "context_freeze_checks": ctx_checks,
        "context_sha256_before_stage2": ctx_at_transition, "context_sha256_after_stage2": M.tensor_digest(model.ctx_causal),
        "training_seconds_this_attempt": seconds, "resumed_from_epoch": start_epoch,
        "stage1_route": "EXECUTED_IN_M9_RUN (independent two-stage training from original initialisation)",
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "gpu": torch.cuda.get_device_name(0), "test_access": False, "validation_access": False})
    M.write_json(run_dir / "COMPLETE.json", complete, new=True)
    if resume_path.exists():
        resume_path.unlink()
    del model, optim, sched, loader
    gc.collect()
    torch.cuda.empty_cache()
    return complete
