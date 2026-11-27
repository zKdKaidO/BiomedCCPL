"""Training engine for one M5 condition. No validation/TEST evaluation.

Same loop as M3 (ccpl_parameter_efficient_v1/pe_train.py): seeding, loader, SGD, continuous
cosine scheduler stepped per epoch, 5-epoch resume states, final-only checkpoint. The only
intentional difference: in Stage 1 (epochs 1-10) the loss adds 1.0*SCCM + 0.5*KDSP from the
fixed medical bank. Stage 2 (epochs 11-50) is M3 exactly (CE + SAR, fixed alpha, context frozen).
"""
import gc
import hashlib
import json
import time

import torch

import kg_common as G
from kg_common import PE
from pe_train import adaptable_identity, build_optim, encoder_fingerprint, rng_state, set_rng_state, trainable_count


def build_model(cfg, bank, device="cuda"):
    from trainers.research_semantic import load_frozen_encoder
    from kg_model import KnowledgeGuidedCCPL

    backbone, _tok, identity = load_frozen_encoder("cpu")
    model = KnowledgeGuidedCCPL(cfg, PE.CLASSNAMES, backbone, bank)
    model.freeze_all_but_adaptable()
    model.to(device)
    return model, identity


def train_condition(k, seed, log, on_progress=None):
    from dassl.utils import set_random_seed

    rid = G.run_id(k, seed)
    run_dir = G.RUNS / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    split = PE.load_split()
    support = PE.load_support(split, k, seed)
    cfg = PE.build_cfg(k, seed, run_dir)
    bank, bank_man = G.load_bank()
    device = "cuda"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU training forbidden")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    set_random_seed(seed)
    model, enc_identity = build_model(cfg, bank, device)
    bank_digest = G.tensor_digest(model.med_bank)
    init_identity = adaptable_identity(model)
    enc_fp_before = encoder_fingerprint(model)
    loader = PE.make_train_loader(cfg, split, support["records"])
    if len(loader.dataset) != 4 * k or len(loader) != 4 * k:
        raise ValueError("Wrong support loader size")
    optim, sched = build_optim(model, cfg)
    set_random_seed(seed)  # training RNG, separated from initialisation (as M3)

    resume_path = run_dir / "resume.pt"
    start_epoch, global_step, stream = 0, 0, hashlib.sha256()
    stream_epochs, transitions = [], []
    if resume_path.exists():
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
        model.set_stage(G.stage_for_epoch(start_epoch - 1))
        optim.load_state_dict(ck["optim"])
        for _ in range(start_epoch):
            sched.step()
        set_rng_state(ck["rng"])
        log(f"RESUME {rid} from epoch {start_epoch} step {global_step}")

    num_batches = len(loader)
    total_steps = PE.steps_per_run(k)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    metrics_f = (run_dir / "train_metrics.jsonl").open("a", encoding="utf-8")
    try:
        for epoch in range(start_epoch, G.MAX_EPOCH):
            stage = G.stage_for_epoch(epoch)
            prev = G.stage_for_epoch(epoch - 1) if epoch > 0 else None
            model.set_stage(stage)
            if prev != stage:
                ev = {"epoch": epoch + 1, "global_step": global_step, "to_stage": stage,
                      "trainable_parameters": trainable_count(model), "lr": optim.param_groups[0]["lr"],
                      "grounding_enabled": model.grounding_enabled, "knowledge_enabled": model.knowledge_enabled,
                      "alpha": model.alpha}
                if stage == 2:
                    ev["context_sha256_at_transition"] = G.tensor_digest(model.ctx_causal)
                transitions.append(ev)
                log(f"M5_STAGE_TRANSITION {json.dumps(ev)}")
            model.train()
            ep_hash = hashlib.sha256()
            for batch_idx, batch in enumerate(loader):
                img, label = batch["img"], batch["label"]
                ep_hash.update(img.numpy().tobytes())
                ep_hash.update(label.numpy().tobytes())
                img, label = img.to(device), label.to(device)
                model.last = {}
                logits, total, ce, sar = model(img, label)
                if (stage == 1) != bool(model.last):
                    raise RuntimeError("Medical supervision active outside Stage 1 or missing in Stage 1")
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
                if stage == 1:
                    L = model.last
                    rec.update({"loss_sccm": L["loss_sccm"].item(), "loss_kdsp": L["loss_kdsp"].item(),
                                "weighted_sccm": G.LAMBDA_SCCM * L["loss_sccm"].item(),
                                "weighted_kdsp": G.LAMBDA_KDSP * L["loss_kdsp"].item(),
                                "retained_mean": L["retained_mean"], "retained_min": L["retained_min"],
                                "retained_per_class": L["retained_per_class"], "teacher_acc": L["teacher_acc"]})
                    if not all(map(torch.isfinite, (L["loss_sccm"], L["loss_kdsp"]))):
                        raise FloatingPointError("Non-finite medical loss")
                metrics_f.write(json.dumps(rec) + "\n")
                if global_step % 20 == 0 or global_step == total_steps or global_step <= 3:
                    extra = f" sccm {rec['loss_sccm']:.4f} kdsp {rec['loss_kdsp']:.4f}" if stage == 1 else ""
                    log(f"{rid} ep {epoch + 1}/{G.MAX_EPOCH} step {global_step}/{total_steps} stage {stage} "
                        f"loss {rec['loss_total']:.4f} ce {rec['loss_ce']:.4f} sar {rec['loss_sar']:.5f}{extra} lr {lr:.3e}")
                    metrics_f.flush()
                    if on_progress:
                        on_progress({"run_id": rid, "epoch": epoch + 1, "global_step": global_step,
                                     "total_steps": total_steps, "stage": stage, "last": rec})
                if batch_idx + 1 == num_batches:
                    sched.step()  # epoch-level, continuous across stages (never restarted)
            stream_epochs.append(ep_hash.hexdigest())
            stream.update(stream_epochs[-1].encode())
            if ((epoch + 1) % 5 == 0) and (epoch + 1) < G.MAX_EPOCH:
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
        metrics_f.close()

    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    if global_step != total_steps:
        raise ValueError(f"Optimizer step count {global_step} != budget {total_steps}")
    enc_fp_after = encoder_fingerprint(model)
    if enc_fp_after != enc_fp_before or enc_fp_before != enc_identity["model_fingerprint"]:
        raise ValueError("Frozen BiomedCLIP weights changed during training")
    if G.tensor_digest(model.med_bank) != bank_digest or bank_digest != bank_man["embeddings_tensor_sha256"]:
        raise ValueError("Medical bank changed during training")

    adaptable = {n: p.detach().cpu().clone() for n, p in model.adaptable_named()}
    G.CKPTS.mkdir(parents=True, exist_ok=True)
    ckpt_path = G.CKPTS / f"{rid}.final.pt"
    if ckpt_path.exists():
        if (run_dir / "COMPLETE.json").exists():
            raise FileExistsError(f"Refusing to overwrite completed {ckpt_path}")
        ckpt_path.replace(ckpt_path.with_name(ckpt_path.name + f".orphan-{int(time.time())}"))
    meta = {"run_id": rid, "dataset": G.DATASET, "K": k, "seed": seed, "variant": "M5",
            "alpha": cfg.TRAINER.BIOMEDCCPL.ALPHA, "epochs": G.MAX_EPOCH, "optimizer_steps": global_step,
            "encoder_identity": enc_identity, "split_content_sha256": split["content_sha256"],
            "support_content_sha256": support["content_sha256"], "support_path": str(PE.support_path(k, seed)),
            "initial_adaptable_sha256": init_identity["sha256"],
            "medical_bank_embeddings_sha256": bank_digest, "medical_bank_manifest_sha256": bank_man["content_sha256"],
            "stage1_loss": "CE + SAR + 1.0*SCCM + 0.5*KDSP (T=1, MAD 3x1.4826)", "stage2_loss": "CE + SAR",
            "reconstruction": "pe_model.SingleBranchCCPL(build_cfg(K,seed), CLASSNAMES, load_frozen_encoder(), 'M3')"
                              "; load 'adaptable'; grounding_enabled=True (no medical bank at inference)",
            "config_source": str(PE.BASE_CONFIGS / f"K{k}.E0.yaml")}
    tmp = ckpt_path.with_suffix(".pt.tmp")
    torch.save({"adaptable": adaptable, "meta": meta}, tmp)
    tmp.replace(ckpt_path)
    complete = G.seal({
        **meta, "status": "COMPLETE", "checkpoint": str(ckpt_path), "checkpoint_sha256": G.sha_file(ckpt_path),
        "final_adaptable_sha256": G.digest({n: G.tensor_digest(t) for n, t in adaptable.items()}),
        "final_context_sha256": G.tensor_digest(adaptable["ctx_causal"]),
        "adaptable_parameters": sum(t.numel() for t in adaptable.values()),
        "data_stream_sha256": stream.hexdigest(), "data_stream_epochs": len(stream_epochs),
        "stage_transitions": transitions, "training_seconds_this_attempt": seconds,
        "resumed_from_epoch": start_epoch, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "gpu": torch.cuda.get_device_name(0), "test_access": False, "validation_access": False})
    G.write_json(run_dir / "COMPLETE.json", complete, new=True)
    if resume_path.exists():
        resume_path.unlink()
    del model, optim, sched, loader
    gc.collect()
    torch.cuda.empty_cache()
    return complete
