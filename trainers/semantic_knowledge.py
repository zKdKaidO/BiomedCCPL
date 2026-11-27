"""Offline, fixed semantic caches and parameter-free query guidance.

No API client or network operation is used by cache loading or inference.
Encoder assets must already exist locally. Original model weights are untouched.
"""
import copy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

MODEL_ID = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
MODEL_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
WEIGHTS_SHA256 = "52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be"
GPT4_MODELS = ("gpt-4", "gpt-4-0613", "gpt-4-0314")
CACHE_VERSION = 1


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seal(document):
    document = copy.deepcopy(document)
    document.pop("content_sha256", None)
    document["content_sha256"] = digest(document)
    return document


def write_json_new(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def validate_classes(classes):
    if not isinstance(classes, list) or not classes:
        raise ValueError("A nonempty ordered class list is required")
    names = []
    for index, item in enumerate(classes):
        if type(item.get("id")) is not int or item["id"] != index:
            raise ValueError("Class IDs must be consecutive integers in label order")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError("Class names must be nonempty and preserve official spelling")
        names.append(name)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate class names")
    return names


def validate_descriptions(document, allow_synthetic=False, require_review=True):
    version = document.get("schema_version")
    if version not in (1, 2) or document.get("artifact_type") != "biomedccpl_descriptions":
        raise ValueError("Unsupported description schema")
    if seal(document)["content_sha256"] != document.get("content_sha256"):
        raise ValueError("Description content hash mismatch")
    names = validate_classes(document["classes"])
    if not document.get("dataset") or not document.get("modality"):
        raise ValueError("Dataset and modality are required")
    n = document.get("num_descriptions")
    if version == 1 and (type(n) is not int or not 5 <= n <= 10):
        raise ValueError("Use 5–10 descriptions per class")
    if version == 2 and (type(document.get("max_descriptions")) is not int
                         or not 1 <= document["max_descriptions"] <= 10):
        raise ValueError("A positive maximum description count is required")
    for item in document["classes"]:
        texts = item.get("descriptions", [])
        if not isinstance(texts, list) or (version == 1 and len(texts) != n):
            raise ValueError("Wrong description count")
        if version == 2 and not 1 <= len(texts) <= document["max_descriptions"]:
            raise ValueError("Zero usable approved descriptions or excessive count")
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Empty or invalid description")
        if len(set(t.strip().casefold() for t in texts)) != len(texts):
            raise ValueError("Duplicate descriptions within a class")
    source = document.get("source_kind")
    review = document.get("review", {})
    if review.get("held_out_inputs_used") is not False:
        raise ValueError("Description provenance must exclude held-out inputs")
    if source == "synthetic_fixture":
        if not allow_synthetic or review.get("status") != "synthetic_fixture":
            raise ValueError("Synthetic fixtures are allowed only for explicit mechanical tests")
    elif source in ("QWEN35_9B", "MEDGEMMA15_4B"):
        if version != 2:
            raise ValueError("Local sources require the candidate-level v2 schema")
        from tools.local_semantic_knowledge import validate_approved_bank
        validate_approved_bank(document, require_review=require_review)
    elif source == "gpt4":
        generator = document.get("generator", {})
        requested = generator.get("requested_model")
        returned = generator.get("returned_models", [])
        if requested not in GPT4_MODELS or not returned or any(m not in GPT4_MODELS for m in returned):
            raise ValueError("Exact GPT-4 family identity required; no GPT-4o/Turbo/other substitution")
        if requested != "gpt-4" and any(m != requested for m in returned):
            raise ValueError("Returned GPT-4 snapshot differs from requested snapshot")
        generation = document.get("generation", {})
        if not generation.get("request_bundle_sha256") or not generation.get("responses"):
            raise ValueError("Missing GPT-4 request/response provenance")
        if require_review and (review.get("status") != "approved" or not review.get("reviewer")):
            raise ValueError("Human content review is required before encoding/training")
    else:
        raise ValueError("Unknown description provenance")
    return names


def guidance_beta(shots, beta1=0.1, gamma=0.5, schedule="adaptive"):
    if type(shots) is not int or shots < 1:
        raise ValueError("Guidance K must be the positive official support count per class")
    if not math.isfinite(beta1) or beta1 < 0 or not math.isfinite(gamma) or gamma < 0:
        raise ValueError("beta1 and gamma must be finite and nonnegative")
    if schedule not in ("adaptive", "constant"):
        raise ValueError("Schedule must be adaptive or constant")
    return beta1 / (shots ** gamma) if schedule == "adaptive" else beta1


def tensor_digest(tensor):
    tensor = tensor.detach().cpu().contiguous()
    header = {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
    return hashlib.sha256(digest(header).encode() + tensor.numpy().tobytes()).hexdigest()


def model_fingerprint(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor_digest(tensor).encode())
    return h.hexdigest()


def encoder_identity(model, tokenizer, revision=MODEL_REVISION):
    """Resolve local pinned assets and fingerprint actual weights/tokenization once."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    path = Path(hf_hub_download(MODEL_ID, "open_clip_pytorch_model.bin",
                               revision=revision, local_files_only=True))
    weights_hash = file_digest(path)
    if revision == MODEL_REVISION and weights_hash != WEIGHTS_SHA256:
        raise ValueError("Pinned BiomedCLIP checkpoint hash mismatch")
    raw = tokenizer.tokenizer
    tokenizer_file = try_to_load_from_cache(raw.name_or_path, "tokenizer_config.json")
    tokenizer_revision = Path(tokenizer_file).parent.name if isinstance(tokenizer_file, str) else "content-addressed"
    backend = json.loads(raw.backend_tokenizer.to_str()) if hasattr(raw, "backend_tokenizer") else None
    if backend is not None:
        # HF mutates these fields on every encode; they are not tokenizer identity.
        backend.pop("truncation", None)
        backend.pop("padding", None)
    tokenization = {"vocab": raw.get_vocab(), "special_tokens": raw.special_tokens_map,
                    "padding_side": raw.padding_side, "truncation_side": raw.truncation_side,
                    "context_length": tokenizer.context_length,
                    "clean_fn": tokenizer.clean_fn.__name__,
                    "backend": backend}
    return {"model_id": MODEL_ID, "model_revision": revision,
            "weights_sha256": weights_hash, "model_fingerprint": model_fingerprint(model),
            "tokenizer_id": raw.name_or_path, "tokenizer_revision": tokenizer_revision,
            "tokenizer_sha256": digest(tokenization),
            "libraries": {p: importlib.metadata.version(p) for p in
                          ("torch", "open_clip_torch", "transformers", "timm")}}


def normalize_mean(features):
    mean = features.float().mean(dim=1)
    if not torch.isfinite(mean).all() or (mean.norm(dim=-1) <= 1e-12).any():
        raise ValueError("Cannot normalize nonfinite/zero semantic mean")
    return F.normalize(mean, dim=-1)


def _encode_validated_classes(classes, model, tokenizer, layers=(3, 7, 11), batch_size=16):
    """Numerical core for separately validated clinical or research inputs."""
    layers = list(layers)
    depth = len(model.text.transformer.encoder.layer)
    if layers != sorted(set(layers)) or not layers or min(layers) < 0 or max(layers) >= depth:
        raise ValueError("Invalid zero-based BERT layer indices")
    if batch_size < 1:
        raise ValueError("Encoding batch size must be positive")
    texts = [t for item in classes for t in item["descriptions"]]
    lengths = tokenizer.tokenizer([tokenizer.clean_fn(t) for t in texts],
                                  padding=False, truncation=False)["input_ids"]
    if any(len(tokens) > tokenizer.context_length for tokens in lengths):
        raise ValueError("Description exceeds text context; truncation is forbidden")
    states, projected = {l: [] for l in layers}, []
    modes = [(m, m.training) for m in model.modules()]
    device = next(model.parameters()).device
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn_benchmark, cudnn_deterministic = torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic
    try:
        model.eval()
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                tokens = tokenizer(texts[start:start + batch_size]).to(device)
                mask = (tokens != tokenizer.tokenizer.pad_token_id).long()
                out = model.text.transformer(tokens, attention_mask=mask, output_hidden_states=True,
                                             return_dict=True)
                for layer in layers:
                    # hidden_states[0] = embedding output, [l+1] = after block l.
                    states[layer].append(out.hidden_states[layer + 1][:, 0].float().cpu())
                pooled = model.text.pooler(out, mask)
                projected.append(model.text.proj(pooled).float().cpu())
    finally:
        for module, training in modes:
            module.training = training
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.backends.cudnn.benchmark = cudnn_benchmark
        torch.backends.cudnn.deterministic = cudnn_deterministic
    counts = [len(item["descriptions"]) for item in classes]
    def class_means(flat):
        # Split on actual accepted counts; never duplicate/pad descriptions.
        return torch.cat([normalize_mean(part.unsqueeze(0)) for part in flat.split(counts)])
    g = torch.stack([class_means(torch.cat(states[l])) for l in layers])
    t = class_means(torch.cat(projected))
    return g, t, [len(tokens) for tokens in lengths]


def encode_descriptions(document, model, tokenizer, identity, layers=(3, 7, 11),
                        batch_size=16, allow_synthetic=False):
    """Mean raw description CLS/features, then normalize; no per-description norm."""
    validate_descriptions(document, allow_synthetic=allow_synthetic)
    layers = list(layers)
    g, t, _ = _encode_validated_classes(document["classes"], model, tokenizer, layers, batch_size)
    counts = [len(item["descriptions"]) for item in document["classes"]]
    metadata = {"schema_version": CACHE_VERSION, "dataset": document["dataset"],
                "classes": [{"id": x["id"], "name": x["name"]} for x in document["classes"]],
                "description_sha256": document["content_sha256"],
                "source_kind": document["source_kind"], "encoder": identity,
                "layers": layers, "hidden_state_indices": [l + 1 for l in layers],
                "pooling": "cls_after_block", "aggregation": "raw_mean_then_l2",
                "dtype": "float32", "deterministic": True, "encoding_mode": "eval_no_grad"}
    if document["schema_version"] == 2:
        metadata["accepted_counts"] = counts
        metadata["source_model"] = document["generator"]
    return seal_cache(metadata, g, t)


def seal_cache(metadata, g, t):
    metadata = copy.deepcopy(metadata)
    metadata.pop("cache_sha256", None)
    metadata["G_sha256"], metadata["t_sha256"] = tensor_digest(g), tensor_digest(t)
    metadata["cache_sha256"] = digest(metadata)
    return {"metadata": metadata, "G": g.detach().cpu().contiguous(),
            "t": t.detach().cpu().contiguous()}


def save_cache_new(path, cache):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(cache, stream)


def load_semantic_cache(path, description_path, dataset, classnames, layers, identity,
                         allow_synthetic=False):
    if not path or not description_path:
        raise ValueError("Both semantic cache and description JSON paths are required")
    document = json.loads(Path(description_path).read_text(encoding="utf-8"))
    names = validate_descriptions(document, allow_synthetic=allow_synthetic)
    cache = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(cache, dict) or set(cache) != {"metadata", "G", "t"}:
        raise ValueError("Invalid semantic cache structure")
    meta, g, t = cache["metadata"], cache["G"], cache["t"]
    if not isinstance(meta, dict):
        raise ValueError("Semantic cache metadata must be a mapping")
    c = len(classnames)
    if not torch.is_tensor(g) or not torch.is_tensor(t):
        raise ValueError("Semantic cache tensors are required")
    if g.shape != (len(layers), c, 768) or t.shape != (c, 512):
        raise ValueError("Wrong semantic cache class count or dimensions")
    for tensor in (g, t):
        if tensor.dtype != torch.float32 or tensor.requires_grad or not torch.isfinite(tensor).all():
            raise ValueError("Cache must contain finite, fixed float32 tensors")
        if not torch.allclose(tensor.norm(dim=-1), torch.ones_like(tensor[..., 0]), atol=1e-5, rtol=1e-5):
            raise ValueError("Semantic cache vectors must be unit normalized")
    expected_classes = [{"id": i, "name": name} for i, name in enumerate(classnames)]
    if names != list(classnames) or meta.get("classes") != expected_classes:
        raise ValueError("Misordered or stale semantic class IDs/names")
    expected = {"schema_version": CACHE_VERSION, "dataset": dataset, "layers": list(layers),
                "hidden_state_indices": [l + 1 for l in layers], "encoder": identity,
                "description_sha256": document["content_sha256"],
                "source_kind": document["source_kind"], "pooling": "cls_after_block",
                "aggregation": "raw_mean_then_l2", "dtype": "float32",
                "deterministic": True, "encoding_mode": "eval_no_grad"}
    if document["schema_version"] == 2:
        expected["accepted_counts"] = [len(x["descriptions"]) for x in document["classes"]]
        expected["source_model"] = document["generator"]
    if document["dataset"] != dataset or any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("Stale semantic cache: dataset, encoder, descriptions or extraction settings differ")
    sealed = seal_cache(meta, g, t)["metadata"]
    if sealed != meta:
        raise ValueError("Semantic tensor/content hash mismatch")
    return cache


def semantic_control(g, control="correct", seed=17):
    if control not in ("correct", "permuted", "random"):
        raise ValueError("Unknown semantic control")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    permutation = list(range(g.shape[1]))
    if control == "permuted":
        c = g.shape[1]
        if c < 2:
            raise ValueError("Class permutation needs at least two classes")
        for _ in range(128):
            p = torch.randperm(c, generator=generator)
            if (p != torch.arange(c)).all():
                break
        else:
            p = torch.arange(c).roll(1)
        permutation = p.tolist()
        result = g[:, p].clone()
    elif control == "random":
        result = F.normalize(torch.randn(g.shape, generator=generator), dim=-1)
        result = result * g.cpu().norm(dim=-1, keepdim=True)
    else:
        result = g.clone()
    return result, permutation


class SemanticGuidance(nn.Module):
    """Fixed buffers only; metadata is persisted and checked on checkpoint load."""

    def __init__(self, cache, *, mode, shots, beta1=0.1, gamma=0.5,
                 schedule="adaptive", control="correct", control_seed=17):
        super().__init__()
        if mode not in ("query", "sar"):
            raise ValueError("Semantic mode must be query or sar")
        if mode == "sar" and control != "correct":
            raise ValueError("A2 SAR replacement is independent of query controls")
        beta = guidance_beta(shots, beta1, gamma, schedule)
        g, permutation = semantic_control(cache["G"], control, control_seed)
        self.mode, self.beta = mode, beta
        self.register_buffer("G", g, persistent=False)
        self.register_buffer("t", cache["t"].clone(), persistent=False)
        self.metadata = {"schema_version": 1, "mode": mode, "shots": shots,
                         "beta1": beta1, "gamma": gamma, "schedule": schedule,
                         "effective_beta": beta, "control": control,
                         "control_seed": control_seed, "permutation": permutation,
                         "cache_sha256": cache["metadata"]["cache_sha256"],
                         "description_sha256": cache["metadata"]["description_sha256"],
                         "source_kind": cache["metadata"]["source_kind"],
                         "layers": cache["metadata"]["layers"],
                         "classes": cache["metadata"]["classes"],
                         "encoder": cache["metadata"]["encoder"],
                         "control_G_sha256": tensor_digest(g)}
        if cache["metadata"].get("artifact_type") == "biomedccpl_research_semantic_cache":
            self.metadata["research_provenance"] = {k: copy.deepcopy(cache["metadata"][k]) for k in (
                "research_use_only", "clinically_verified", "authorization_file_sha256",
                "authorization_content_sha256", "approval_record_file_sha256", "manifest_file_sha256", "source_model")}

    def guide(self, query, layer_index):
        if self.mode != "query" or self.beta == 0:
            return query  # Exact original operation and RNG consumption at beta=0.
        return query + self.beta * query.detach().norm(dim=-1, keepdim=True) * self.G[layer_index].to(query)

    def get_extra_state(self):
        return copy.deepcopy(self.metadata)

    def set_extra_state(self, state):
        if state != self.metadata:
            raise ValueError("Semantic checkpoint metadata mismatch (K/schedule/control/cache/model)")


def build_semantic_guidance(cfg, classnames, backbone, tokenizer):
    options = cfg.TRAINER.BIOMEDCCPL.get("SEMANTIC", {})
    mode = options.get("MODE", "none")
    if mode == "none":
        return None
    if mode not in ("query", "sar"):
        raise ValueError("SEMANTIC.MODE must be none, sar or query")
    if cfg.DATASET.SUBSAMPLE_CLASSES != "all":
        raise ValueError("Initial semantic experiments require all classes with official IDs")
    identity = encoder_identity(backbone, tokenizer, options.MODEL_REVISION)
    if options.get("ALLOW_RESEARCH", False):
        from trainers.research_semantic import load_research_cache
        cache = load_research_cache(options.CACHE_PATH, options.DESCRIPTIONS_PATH,
            options.RESEARCH_APPROVAL_PATH, options.RESEARCH_AUTHORIZATION_PATH,
            cfg.DATASET.NAME, classnames, cfg.TRAINER.BIOMEDCCPL.CROSSLAYERS, identity,
            allow_research=True)
    else:
        cache = load_semantic_cache(options.CACHE_PATH, options.DESCRIPTIONS_PATH, cfg.DATASET.NAME,
                                    classnames, cfg.TRAINER.BIOMEDCCPL.CROSSLAYERS, identity,
                                    allow_synthetic=options.ALLOW_SYNTHETIC)
    return SemanticGuidance(cache, mode=mode, shots=cfg.DATASET.NUM_SHOTS,
                            beta1=options.BETA1, gamma=options.GAMMA,
                            schedule=options.SCHEDULE, control=options.CONTROL,
                            control_seed=options.CONTROL_SEED)
