"""Explicit BTMRI research authorization, encoding and cache loading.

No clinical approval is inferred. Default clinical validators never call this module.
"""
from datetime import datetime, timezone
import json
from pathlib import Path

import torch

from trainers.semantic_knowledge import (_encode_validated_classes, encoder_identity, file_digest,
    MODEL_ID, MODEL_REVISION, WEIGHTS_SHA256, seal, seal_cache, save_cache_new)
from tools.record_btmri_research_approval import (ROOT, RECON, RECON_SHA, GATE2, read,
    require, validate_record, validate_manifest)

AUTH_FILE_SHA256 = "393c0772a67b2efaeb5d1433b08a9ab69efd96613108a6bda4acb70aef4d6adf"
AUTH_PATH = ROOT / "knowledge/local/v1/research_approvals/v2/ENCODING_AUTHORIZATION.json"
APPROVAL_PATH = ROOT / "knowledge/local/v1/research_approvals/v1/RESEARCH_APPROVAL.json"


def validate_research_inputs(manifest_path, approval_path, authorization_path, output_path=None):
    """Fail before model creation; hashes are pinned to the human's separate decision."""
    require(bool(authorization_path), "Explicit encoding authorization required")
    auth_path = Path(authorization_path)
    require(auth_path.is_file(), "Missing encoding authorization")
    require(file_digest(auth_path) == AUTH_FILE_SHA256, "Unrecognized or modified encoding authorization")
    auth = read(auth_path)
    require(seal(auth) == auth, "Authorization content hash mismatch")
    require(auth["semantic_cache_authorized"] is True and auth["research_use_only"] is True
            and auth["clinically_verified"] is False and auth["training_authorized"] is False
            and auth["validation_evaluation_authorized"] is False and auth["test_evaluation_authorized"] is False,
            "Invalid research authorization scope")
    confirmation = auth_path.parent / auth["confirmation_file"]
    require(confirmation.is_file() and file_digest(confirmation) == auth["confirmation_sha256"], "Researcher confirmation mismatch")
    record_path = Path(approval_path)
    require(file_digest(record_path) == auth["approval_record_file_sha256"], "Approval record file hash mismatch")
    record = read(record_path)
    require(record["content_sha256"] == auth["approval_record_content_sha256"], "Approval content binding mismatch")
    require(file_digest(RECON) == RECON_SHA, "Historical reconciliation changed")
    require(file_digest(GATE2 / "verified-source-ledger.json") == record["provenance"]["literature_ledger_file_sha256"], "Literature ledger changed")
    validate_record(record, read(RECON))
    manifest_path = Path(manifest_path)
    bank = read(manifest_path)
    job = next((j for j in auth["jobs"] if j["source_model"] == bank.get("source_model")), None)
    require(job is not None, "Source not authorized")
    require(file_digest(manifest_path) == job["manifest_file_sha256"] and bank.get("content_sha256") == job["manifest_content_sha256"], "Manifest authorization binding mismatch")
    validate_manifest(bank, record, read(GATE2 / "verified-source-ledger.json"))
    lineage = [{"class_id": c["id"], "candidate_id": d["candidate_id"], "text_sha256": d["approved_text_sha256"]}
               for c in bank["classes"] for d in c["descriptions"]]
    require(lineage == job["candidate_text_hashes"], "Candidate identity/text binding mismatch")
    if output_path is not None:
        require(Path(output_path).resolve() == (ROOT / job["output_path"]).resolve(), "Unauthorized output cache path")
    return bank, record, auth, job


def base_metadata(bank, record, auth, job):
    return {"schema_version": 1, "artifact_type": "biomedccpl_research_semantic_cache",
        "dataset": "BTMRI", "classes": [{"id": c["id"], "name": c["name"]} for c in bank["classes"]],
        "source_kind": bank["source_model"], "source_model": bank["source_model"], "generator": bank["generator"],
        "research_use_only": True, "clinically_verified": False, "researcher_approved": True,
        "encoding_authorized": True, "training_authorized": False, "validation_evaluation_authorized": False,
        "test_evaluation_authorized": False, "authorization_file_sha256": AUTH_FILE_SHA256,
        "authorization_content_sha256": auth["content_sha256"], "authorization": auth,
        "approval_record_file_sha256": auth["approval_record_file_sha256"],
        "approval_record_content_sha256": record["content_sha256"], "approval_record": record,
        "manifest_file_sha256": job["manifest_file_sha256"], "description_sha256": bank["content_sha256"],
        "approved_manifest": bank, "candidate_text_hashes": job["candidate_text_hashes"],
        "authorized_output_path": job["output_path"], "accepted_counts": job["accepted_counts"],
        "encoder": auth["encoder"], "layers": [3, 7, 11], "hidden_state_indices": [4, 8, 12],
        "pooling": "cls_after_block", "projection": "existing_text_pooler_then_text_proj",
        "aggregation": "raw_mean_then_l2", "dtype": "float32", "deterministic": True,
        "encoding_mode": "eval_no_grad", "no_truncation": True}


def encode_research(bank, record, auth, job, model, tokenizer, identity, batch_size=8):
    trusted = validate_research_inputs(ROOT / job["manifest_path"], APPROVAL_PATH, AUTH_PATH)
    require((bank, record, auth, job) == trusted, "Research encoding inputs not validated against authorization")
    require(identity == auth["encoder"], "Encoder/checkpoint/tokenizer identity differs from authorized historical identity")
    require(not any(p.requires_grad for p in model.parameters()), "Research encoding requires frozen model")
    require(not any(p.grad is not None for p in model.parameters()), "Encoder has unexpected gradients")
    classes = [{"id": c["id"], "name": c["name"], "descriptions": [d["approved_final_text"] for d in c["descriptions"]]}
               for c in bank["classes"]]
    g, t, lengths = _encode_validated_classes(classes, model, tokenizer, [3, 7, 11], batch_size)
    require(not any(p.grad is not None for p in model.parameters()), "Encoding computed gradients")
    meta = base_metadata(bank, record, auth, job)
    meta.update(created_utc=datetime.now(timezone.utc).isoformat(), token_lengths=lengths,
        token_context_length=tokenizer.context_length, device=str(next(model.parameters()).device),
        batch_size=batch_size, code_sha256={p: file_digest(ROOT / p) for p in (
            "trainers/research_semantic.py", "trainers/semantic_knowledge.py", "tools/prepare_semantic_knowledge.py")},
        frozen_parameter_count=sum(p.numel() for p in model.parameters()), gradients_computed=False)
    cache = seal_cache(meta, g, t)
    check_cache(cache, bank, record, auth, job, identity)
    return cache


def check_cache(cache, bank, record, auth, job, identity):
    require(isinstance(cache, dict) and set(cache) == {"metadata", "G", "t"}, "Invalid research cache structure")
    meta, g, t = cache["metadata"], cache["G"], cache["t"]
    require(identity == auth["encoder"], "Active encoder identity mismatch")
    expected = base_metadata(bank, record, auth, job)
    require(all(meta.get(k) == v for k, v in expected.items()), "Research cache source/authorization/provenance mismatch")
    require(torch.is_tensor(g) and torch.is_tensor(t) and tuple(g.shape) == (3, 4, 768)
            and tuple(t.shape) == (4, 512), "Research tensor dimensions mismatch")
    for tensor in (g, t):
        require(tensor.dtype == torch.float32 and not tensor.requires_grad and bool(torch.isfinite(tensor).all()), "Invalid research tensor dtype/gradient/finiteness")
        require(torch.allclose(tensor.norm(dim=-1), torch.ones_like(tensor[..., 0]), atol=1e-5, rtol=1e-5), "Research vectors not unit normalized")
    lengths = meta.get("token_lengths", [])
    require(len(lengths) == sum(job["accepted_counts"]) and all(type(n) is int and 1 <= n <= meta.get("token_context_length", 0) for n in lengths), "Token length/truncation provenance mismatch")
    require(meta.get("gradients_computed") is False and meta.get("frozen_parameter_count", 0) > 0, "Frozen encoding provenance missing")
    require(seal_cache(meta, g, t)["metadata"] == meta, "Research tensor/content hash mismatch")
    return cache


def load_research_cache(path, manifest_path, approval_path, authorization_path, dataset, classnames,
                        layers, identity, *, allow_research=False):
    require(allow_research is True, "Research cache requires explicit opt-in")
    bank, record, auth, job = validate_research_inputs(manifest_path, approval_path, authorization_path)
    require(dataset == "BTMRI" and list(classnames) == [c["name"] for c in bank["classes"]]
            and list(layers) == [3, 7, 11], "Research dataset/class order/layer mismatch")
    return check_cache(torch.load(path, map_location="cpu", weights_only=True), bank, record, auth, job, identity)


def load_frozen_encoder(device="cpu"):
    from huggingface_hub import hf_hub_download
    from open_clip import create_model_from_pretrained, get_tokenizer
    from open_clip.factory import load_checkpoint
    pinned = hf_hub_download(MODEL_ID, "open_clip_pytorch_model.bin", revision=MODEL_REVISION, local_files_only=True)
    require(file_digest(pinned) == WEIGHTS_SHA256, "Pinned checkpoint file hash mismatch")
    model, _ = create_model_from_pretrained("hf-hub:" + MODEL_ID)
    load_checkpoint(model, pinned)
    model = model.float().to(device).eval().requires_grad_(False)
    tokenizer = get_tokenizer("hf-hub:" + MODEL_ID)
    return model, tokenizer, encoder_identity(model, tokenizer)


def encode_research_file(args):
    bank, record, auth, job = validate_research_inputs(args.input, args.approval_record, args.authorization, args.output)
    require(list(args.layers) == [3, 7, 11] and args.batch_size >= 1, "Unauthorized encoding convention")
    require(not Path(args.output).exists(), "Refusing to overwrite research cache")
    model, tokenizer, identity = load_frozen_encoder(args.device)
    cache = encode_research(bank, record, auth, job, model, tokenizer, identity, args.batch_size)
    save_cache_new(args.output, cache)
    loaded = load_research_cache(args.output, args.input, args.approval_record, args.authorization,
        "BTMRI", [c["name"] for c in bank["classes"]], [3, 7, 11], identity, allow_research=True)
    return {"status": "ENCODED_RESEARCH_ONLY", "source": bank["source_model"], "cache_path": args.output,
        "G_shape": list(loaded["G"].shape), "t_shape": list(loaded["t"].shape),
        "file_sha256": file_digest(args.output), "cache_content_sha256": loaded["metadata"]["cache_sha256"],
        "token_lengths": loaded["metadata"]["token_lengths"], "context_length": tokenizer.context_length,
        "encoder": identity, "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "gradients_computed": False, "research_use_only": True, "clinically_verified": False}
