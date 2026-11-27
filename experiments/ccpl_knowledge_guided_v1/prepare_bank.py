"""Recover the existing approved BTMRI class-specific bank and encode it with the frozen
BiomedCLIP text encoder (same encode_text + L2 convention as M3's SAR anchor). No LLM call,
no new or rewritten text. Agreement with the bank's existing 512D cache is recorded.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kg_common as G  # noqa: E402
from kg_common import PE  # noqa: E402
import torch  # noqa: E402


def main():
    from open_clip import get_tokenizer
    from pe_model import MODEL_HUB
    from trainers.research_semantic import load_frozen_encoder

    src = G.read(G.BANK_SOURCE_JSON)
    cache = torch.load(G.BANK_SOURCE_CACHE, map_location="cpu", weights_only=False)
    if cache["class_names"] != PE.CLASSNAMES:
        raise ValueError("Source cache class order mismatch")
    pool = src["diagnostic"]
    excluded, selected = [], {c: [] for c in range(4)}
    seen = set()
    for x in pool:
        reason = None
        if not (x.get("accepted") is True and x.get("primary_eligible") is True):
            reason = "not accepted/primary-eligible"
        elif x.get("knowledge_level") != "S_specific" or len(x.get("applicable_classes", [])) != 1:
            reason = "not class-specific"
        elif x["description"].strip() in seen:
            reason = "exact duplicate"
        if reason:
            excluded.append({"concept_id": x["concept_id"], "reason": reason})
            continue
        seen.add(x["description"].strip())
        selected[x["applicable_classes"][0]].append(x)
    if any(len(v) == 0 for v in selected.values()):
        raise RuntimeError("BLOCKER: a class has no approved class-specific description")
    J = len(selected[0])
    if any(len(v) != J for v in selected.values()):
        raise RuntimeError("Unequal per-class counts; padding not implemented")

    backbone, _tok, ident = load_frozen_encoder("cpu")
    model = backbone.float().eval().cuda()
    tok = get_tokenizer(MODEL_HUB)
    emb = torch.zeros(4, J, 512)
    with torch.no_grad():
        for c in range(4):
            t = torch.cat([tok(x["description"]) for x in selected[c]]).cuda()
            f = model.encode_text(t).float().cpu()
            emb[c] = f / f.norm(dim=-1, keepdim=True)
    # agreement with the bank's existing cache (same concept order)
    cache_ids = cache["selected_ids"]["diagnostic"]
    ours = [x["concept_id"] for c in range(4) for x in selected[c]]
    cos = None
    if ours == cache_ids:
        cos = (emb.reshape(-1, 512) * cache["diagnostic"].reshape(-1, 512)).sum(-1)
    G.BANK_PT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"embeddings": emb, "class_names": PE.CLASSNAMES, "concept_ids": [[x["concept_id"] for x in selected[c]] for c in range(4)]},
               G.BANK_PT)
    man = G.seal({
        "dataset": "BTMRI", "modality": "brain MRI", "class_map": {i: n for i, n in enumerate(PE.CLASSNAMES)},
        "source": {"selected_knowledge_json": str(G.BANK_SOURCE_JSON), "sha256": G.sha_file(G.BANK_SOURCE_JSON),
                   "existing_cache": str(G.BANK_SOURCE_CACHE), "existing_cache_sha256": G.sha_file(G.BANK_SOURCE_CACHE),
                   "existing_cache_bank_sha256": cache["bank_sha256"], "origin_experiment": "dual_teacher_ccpl_v1 (accepted v2 bank)"},
        "selection_rule": "diagnostic pool; accepted=True and primary_eligible=True; knowledge_level S_specific with exactly one "
                          "applicable class; exact-duplicate removal; no validation/TEST input; text used verbatim",
        "shared_knowledge_excluded": {k: len(v) for k, v in src.items() if k != "diagnostic"},
        "excluded_from_diagnostic": excluded,
        "description_counts_per_class": {PE.CLASSNAMES[c]: len(selected[c]) for c in range(4)},
        "descriptions": {PE.CLASSNAMES[c]: [{"concept_id": x["concept_id"], "text": x["description"],
                                              "verification_status": x["verification_status"]} for x in selected[c]] for c in range(4)},
        "clinically_verified": False,
        "encoding": {"encoder": "frozen BiomedCLIP text encoder (load_frozen_encoder), encode_text, fp32, L2-normalized; "
                                "same convention as M3 SAR anchor hand_feas", "tokenizer": MODEL_HUB, "encoder_identity": ident,
                     "shape": list(emb.shape)},
        "existing_cache_agreement": None if cos is None else {"min_cosine": float(cos.min()), "mean_cosine": float(cos.mean())},
        "bank_pt": str(G.BANK_PT), "bank_pt_sha256": G.sha_file(G.BANK_PT), "embeddings_tensor_sha256": G.tensor_digest(emb),
        "llm_calls": 0, "used_at_inference": False})
    G.write_json(G.BANK_MANIFEST, man)
    print(man["description_counts_per_class"], man["existing_cache_agreement"], len(excluded))


if __name__ == "__main__":
    main()
