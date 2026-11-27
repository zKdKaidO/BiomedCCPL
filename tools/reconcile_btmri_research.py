"""Validate the external BTMRI review handoff without rewriting any inputs."""
from collections import Counter
import csv
from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REVIEWS = ROOT / "knowledge/external_reviews/BTMRI"
EVIDENCE = ROOT / "docs/btmri_gate2_reconciliation_v1"
OUT = ROOT / "knowledge/local/v1/research_proposals/v1"
SOURCES = {"Q": "QWEN35_9B", "M": "MEDGEMMA15_4B"}
KEEP = {"KEEP_ORIGINAL_PROPOSED", "KEEP_REVISED_PROPOSED"}
DISPOSITIONS = KEEP | {"HOLD_UNVERIFIED", "EXCLUDE_PROPOSED"}
CLAUDE_MAP = {"S1": "M1", "S5": "P2", "S17": "G1", "S11": "CONTEXT_S11",
              "S12": "CONTEXT_S12", "S14": "CONTEXT_S14", "S15": "CONTEXT_S15", "S16": "CONTEXT_S16"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal(value):
    from tools.local_semantic_knowledge import seal as seal_document
    return seal_document(value)


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        if isinstance(value, str):
            stream.write(value)
        else:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")


def verify_inputs():
    manifest = read(REVIEWS / "MANIFEST_SHA256.json")
    errors, hashes = [], {}
    required = [f"{s}_review.{ext}" for s in ("chatgpt", "claude") for ext in ("md", "json")]
    required += [f"cross_review_comparison.{ext}" for ext in ("md", "json", "csv")]
    for name in required:
        path = REVIEWS/name
        if not path.is_file() or name not in manifest:
            errors.append({"file": name, "issue": "missing file or manifest entry"})
            continue
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        hashes[name] = sha
        if sha != manifest[name]["sha256"] or len(raw) != manifest[name]["bytes"]:
            errors.append({"file": name, "issue": "manifest hash/size mismatch"})
    if errors:
        return {"status": "FAIL", "errors": errors}
    originals = {}
    comparison = (ROOT / "knowledge/local/v1/GATE2_COMPARISON.md").read_text(encoding="utf-8")
    for source in ("QWEN35_9B", "MEDGEMMA15_4B"):
        bank = read(ROOT/f"knowledge/local/v1/{source}/candidates.json")
        if seal(bank) != bank:
            errors.append({"source": source, "issue": "original bank content hash mismatch"})
        originals.update({c["candidate_id"]: c for c in bank["candidates"]})
        journal = read(ROOT/f"knowledge/local/v1/{source}/review-initial.json")
        if journal["events"]:
            errors.append({"source": source, "issue": "initial journal has unexpected events"})
        if seal(journal) != journal or journal["bank_sha256"] != bank["content_sha256"]:
            errors.append({"source": source, "issue": "initial journal provenance mismatch"})
        for c in bank["candidates"]:
            if c["candidate_id"] not in comparison or c["original_text"] not in comparison:
                errors.append({"id": c["candidate_id"], "issue": "original comparison differs from candidate bank"})
    if len(originals) != 40:
        errors.append({"issue": "original candidate count differs from 40"})
    jsons, markdown_checks = {}, {}
    for reviewer, key in (("chatgpt", "reviews"), ("claude", "candidates")):
        data = read(REVIEWS/f"{reviewer}_review.json")[key]
        jsons[reviewer] = data
        if set(data) != set(originals) or len(data) != 40:
            errors.append({"reviewer": reviewer, "issue": "JSON candidate ID set mismatch"})
            continue
        md = (REVIEWS/f"{reviewer}_review.md").read_text(encoding="utf-8")
        pattern = (r"^### `([^`]+)` — class (\d): (\w+)\s*$" if reviewer == "chatgpt"
                   else r"^#### \d+\. ([A-Za-z0-9_.]+) — (\w+)\s*$")
        matches = list(re.finditer(pattern, md, re.M))
        if len(matches) != 40 or {m[1] for m in matches} != set(originals):
            errors.append({"reviewer": reviewer, "issue": "Markdown candidate ID set mismatch"})
        for index, match in enumerate(matches):
            cid = match[1]
            section = md[match.end():matches[index+1].start() if index+1 < len(matches) else len(md)]
            decision = match[3] if reviewer == "chatgpt" else match[2]
            record = data[cid]
            if record["decision"] != decision:
                errors.append({"reviewer": reviewer, "id": cid, "issue": "Markdown/JSON decision mismatch"})
            if originals[cid]["original_text"] not in section:
                errors.append({"reviewer": reviewer, "id": cid, "issue": "Markdown original text mismatch"})
            if reviewer == "chatgpt" and record["original_description"] != originals[cid]["original_text"]:
                errors.append({"reviewer": reviewer, "id": cid, "issue": "JSON original text mismatch"})
            original = originals[cid]
            if reviewer == "chatgpt":
                if record["class_id"] != original["class_id"] or record["class_name"] != original["class_name"]:
                    errors.append({"reviewer": reviewer, "id": cid, "issue": "class mapping mismatch"})
                for field in ("atomic_claim_assessment", "mri_applicability", "discriminative_value", "rationale"):
                    if record[field] not in section:
                        errors.append({"reviewer": reviewer, "id": cid, "issue": "JSON/Markdown field mismatch", "field": field})
            elif record["class"] != f'{original["class_id"]}: {original["class_name"]}':
                errors.append({"reviewer": reviewer, "id": cid, "issue": "class mapping mismatch"})
            revision = record.get("corrected_description" if reviewer == "chatgpt" else "revised_text")
            if revision and revision not in section:
                errors.append({"reviewer": reviewer, "id": cid, "issue": "Markdown/JSON revision mismatch",
                               "json_revision": revision})
            for source in record.get("source_ids" if reviewer == "chatgpt" else "sources", []):
                if not re.search(r"\b"+source+r"\b", section):
                    errors.append({"reviewer": reviewer, "id": cid, "issue": "JSON citation absent from Markdown", "citation": source})
        markdown_checks[reviewer] = {"detailed_sections": len(matches), "compared": [
            "candidate IDs", "verbatim originals", "primary decisions", "proposed revisions", "citation keys"]}
    counts = {s: dict(Counter(x["decision"] for x in data.values())) for s, data in jsons.items()}
    joint = Counter((jsons["chatgpt"][cid]["decision"], jsons["claude"][cid]["decision"]) for cid in originals)
    agreement = sum(n for (a, b), n in joint.items() if a == b)
    derived = read(REVIEWS / "cross_review_comparison.json")
    with (REVIEWS / "cross_review_comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    for name, rows in (("derived_json", derived["candidates"]), ("derived_csv", csv_rows)):
        if len(rows) != 40 or {r["candidate_id"] for r in rows} != set(originals):
            errors.append({"issue": "derived ID set mismatch", "file": name})
            continue
        for row in rows:
            cid = row["candidate_id"]
            for reviewer in ("chatgpt", "claude"):
                if row[f"{reviewer}_decision"] != jsons[reviewer][cid]["decision"]:
                    errors.append({"issue": "derived decision mismatch", "file": name, "id": cid})
            if row["source_model"] != originals[cid]["source"] or int(row["class_id"]) != originals[cid]["class_id"]:
                errors.append({"issue": "derived source/class mismatch", "file": name, "id": cid})
    derived_md = (REVIEWS/"cross_review_comparison.md").read_text(encoding="utf-8")
    decision_rows = [line for line in derived_md.splitlines() if line.startswith("| QWEN35_") or line.startswith("| MEDGEMMA")]
    if len(decision_rows) != 40:
        errors.append({"issue": "derived Markdown row count mismatch"})
    for line in decision_rows:
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if cells[1:3] != [jsons[s][cells[0]]["decision"] for s in ("chatgpt", "claude")]:
            errors.append({"issue": "derived Markdown decisions mismatch", "id": cells[0]})
    if derived["match_count"] != agreement or derived["mismatch_count"] != 40-agreement:
        errors.append({"issue": "derived agreement counts mismatch"})
    return {"status": "FAIL" if errors else "PASS", "errors": errors, "manifest_files_verified": len(hashes),
            "hashes": hashes, "markdown_checks": markdown_checks, "candidate_count": len(originals),
            "recomputed_counts": counts, "agreement": agreement, "disagreement": 40-agreement,
            "joint_decisions": [{"chatgpt": a, "claude": b, "count": n} for (a, b), n in joint.items()]}


def build_ledger():
    appraisals = read(EVIDENCE/"source_appraisals.json")
    ledger = {}
    for key, appraisal in appraisals.items():
        record_key = "S21_PMID" if key == "S21" else key
        if key == "S20":
            raw = read(EVIDENCE/"retrieved/S20.crossref.json")
            record = raw["response"]["message"]
            metadata = {"title": record["title"][0], "authors": [x.get("given", "")+" "+x["family"] for x in record["author"]],
                        "journal": record["container-title"][0], "year": record["published"]["date-parts"][0][0],
                        "doi": record["DOI"], "pmid": None, "pmcid": None}
            record_path = EVIDENCE/"retrieved/S20.crossref.json"
        else:
            record_path = EVIDENCE/f"retrieved/{record_key}.json"
            raw = read(record_path)
            results = raw["response"]["resultList"]["result"]
            # Keep the original Kono study, not the editorial returned by title search.
            target_id = {"S4": "11415902", "S6": "PMC8332035"}.get(key)
            chosen = [r for r in results if r["id"] == target_id] if target_id else results
            if len(chosen) != 1:
                raise ValueError(f"Ambiguous publication identity for {key}")
            r = chosen[0]
            metadata = {"title": r["title"], "authors": r.get("authorList", {}).get("author", []) or r.get("authorString"),
                        "journal": r["journalInfo"]["journal"]["title"], "year": int(r["pubYear"]),
                        "doi": r.get("doi"), "pmid": r.get("pmid"), "pmcid": r.get("pmcid")}
        ledger[key] = {"source_id": key, **metadata, "verification": appraisal,
                       "retrieval_snapshot": record_path.relative_to(ROOT).as_posix(),
                       "retrieval_snapshot_sha256": sha_file(record_path),
                       "retrieval_url": raw["url"], "retrieved_utc": raw["retrieved_utc"],
                       "identifier_status": "RESOLVED",
                       "clinical_assertion_status": "NOT_VERIFIED_FROM_METADATA" if appraisal["level"] == "METADATA_ONLY" else "LIMITED_TO_EXAMINED_CONTENT"}
    # Preserve every Claude bibliography entry as supplied. Context-only sources
    # are not silently promoted to peer-reviewed medical evidence.
    md_text = (REVIEWS/"claude_review.md").read_text(encoding="utf-8")
    supplied = {}
    for line in md_text.splitlines():
        if re.match(r"\| S\d+ \|", line):
            fields = [f.strip() for f in line.split("|")[1:-1]]
            supplied[fields[0]] = {"reference_as_supplied": fields[1], "identifiers_as_supplied": fields[2],
                                    "level_claimed_by_external_reviewer": fields[3], "use_claimed": fields[4]}
    for key in ("S11", "S12", "S14", "S15", "S16"):
        normal = CLAUDE_MAP[key]
        ledger[normal] = {"source_id": normal, **supplied[key], "identifier_status": "CONTEXT_NOT_INDEPENDENTLY_VERIFIED",
            "verification": {"level": "NOT_USED_AS_SCIENTIFIC_EVIDENCE", "url": None,
                "supports": "No retained medical claim relies on this source.",
                "limits": "Supplementary educational source or external dataset record. Local dataset identity/protocol unverified; no inference transferred to BTMRI."}}
    for key, row in supplied.items():
        ledger[CLAUDE_MAP.get(key, key)]["claude_bibliography_as_supplied"] = row
    return ledger


def original_candidates():
    banks = {s: read(ROOT/f"knowledge/local/v1/{s}/candidates.json") for s in SOURCES.values()}
    short, by_id = {}, {}
    for prefix, source in SOURCES.items():
        for c in banks[source]["candidates"]:
            match = re.search(r"\.c(\d)\.n(\d+)\.", c["candidate_id"])
            key = f"{prefix}{match[1]}.{match[2]}"
            short[key], by_id[c["candidate_id"]] = c, c
    return banks, short, by_id


def source_assessments(record, reviewer, ledger):
    keys = record["source_ids"] if reviewer == "chatgpt" else record["sources"]
    return [{"external_source_key": key, "normalized_source_id": CLAUDE_MAP.get(key, key) if reviewer == "claude" else key,
             "independent_examination": ledger[CLAUDE_MAP.get(key, key) if reviewer == "claude" else key]["verification"]["level"],
             "evidence_limit": ledger[CLAUDE_MAP.get(key, key) if reviewer == "claude" else key]["verification"]["limits"]}
            for key in keys]


def reconciliation_records(ledger):
    banks, short, by_id = original_candidates()
    proposals = read(EVIDENCE/"curator_proposals.json")["proposals"]
    if len(proposals) != 40 or {p["key"] for p in proposals} != set(short):
        raise ValueError("All 40 original candidates must be retained in the proposal audit")
    reviews = {"chatgpt": read(REVIEWS/"chatgpt_review.json")["reviews"],
               "claude": read(REVIEWS/"claude_review.json")["candidates"]}
    records = []
    for p in proposals:
        original = short[p["key"]]
        cid, source = original["candidate_id"], original["source"]
        judgments = {r: reviews[r][cid] for r in reviews}
        disagreement = judgments["chatgpt"]["decision"] != judgments["claude"]["decision"]
        final = p["text"]
        records.append({"candidate_id": cid, "curation_key": p["key"], "dataset": original["dataset"],
            "class_id": original["class_id"], "class_name": original["class_name"],
            "source_model": source, "generator": banks[source]["generator"],
            "original_text": original["original_text"], "original_text_sha256": original["original_text_sha256"],
            "raw_output_sha256": original["raw_output_sha256"], "raw_output_file": original["raw_output_file"],
            "prompt_sha256": original["prompt_sha256"], "source_bank_sha256": banks[source]["content_sha256"],
            "ai_assessments": judgments,
            "ai_evidence_assessment": {r: source_assessments(judgments[r], r, ledger) for r in judgments},
            "primary_decision_disagreement": disagreement,
            "both_revise": all(j["decision"] == "REVISE" for j in judgments.values()),
            "proposed_disposition": p["disposition"], "proposed_final_text": final,
            "proposed_text_sha256": hashlib.sha256(final.encode()).hexdigest() if final else None,
            "rationale": p["reason"], "revision_comparison": p["revision_comparison"],
            "evidence_reconciliation": p.get("evidence_comparison", "The mapped sources were appraised against the original claims; publication identity and review agreement alone are not proof. " + p["revision_comparison"]),
            "material_claim_screen": [{"claim": c, "literature_status": status, "evidence_ids": ids,
                "dataset_applicability": "Not image-verified; assess against documented MRI-only constraints.",
                "basis": "independently examined literature, qualified by source ledger" if ids else "source-text/metadata/curation reasoning; no direct scientific verification claimed"}
                for c, status, ids in p["claims"]],
            "retained_claim_assessment": None if not final else {
                "text": final, "evidence_ids": p["sources"],
                "evidence_status": "OPERATIONAL_RESEARCH_DESCRIPTION_NOT_OBSERVED_OR_DIAGNOSTICALLY_VALIDATED" if original["class_id"] == 3 else "LITERATURE_SUPPORTED_CONDITIONAL_TENDENCY",
                "applicability_status": "CONDITIONAL_ON_VISIBLE_ANATOMY_NOT_ESTABLISHED_FOR_LOCAL_IMAGES"},
            "literature_references": p["sources"], "feature_focus": p["feature"],
            "semantic_overlap_candidate_ids": [short[k]["candidate_id"] for k in p["overlap"]],
            "remaining_uncertainty": p["remaining"],
            "revision_history": [{"actor_type": "original_local_generator", "text_sha256": original["original_text_sha256"]},
                {"actor_type": "ChatGPT_AI_literature_assessment", "decision": judgments["chatgpt"]["decision"],
                 "proposed_text": judgments["chatgpt"].get("corrected_description")},
                {"actor_type": "Claude_AI_literature_assessment", "decision": judgments["claude"]["decision"],
                 "proposed_text": judgments["claude"].get("revised_text")},
                {"actor_type": "AI_assisted_evidence_reconciler", "action": "UNAPPROVED_PROPOSAL", "changes": p["changes"],
                 "text_sha256": hashlib.sha256(final.encode()).hexdigest() if final else None}],
            "token_edit_operations": [] if not final else [
                {"operation": op, "original_tokens": original["original_text"].split()[i:j], "proposed_tokens": final.split()[k:l]}
                for op, i, j, k, l in difflib.SequenceMatcher(None, original["original_text"].split(), final.split(), autojunk=False).get_opcodes() if op != "equal"],
            "status": "DRAFT", "verification_status": "LITERATURE_SCREENED_RESEARCH_ONLY",
            "human_approval_status": "PENDING_RESEARCHER", "clinically_verified": False,
            "cache_input_allowed": False})
    return records


def normalized(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def duplicate_report(records):
    exact, lexical = [], []
    for i, a in enumerate(records):
        if not a["proposed_final_text"]:
            continue
        for b in records[i+1:]:
            if not b["proposed_final_text"] or (a["source_model"], a["class_id"]) != (b["source_model"], b["class_id"]):
                continue
            x, y = normalized(a["proposed_final_text"]), normalized(b["proposed_final_text"])
            pair = [a["candidate_id"], b["candidate_id"]]
            if x == y:
                exact.append(pair)
            u, v = set(x.split()), set(y.split())
            score = len(u & v)/max(1, len(u | v))
            if score >= 0.35:
                lexical.append({"candidate_ids": pair, "word_set_jaccard": score})
    return {"exact_retained_duplicates": exact, "lexical_retained_overlap": lexical,
            "curator_semantic_overlap": [{"candidate_id": r["candidate_id"], "overlap_with": r["semantic_overlap_candidate_ids"],
                                           "proposed_disposition": r["proposed_disposition"]}
                                          for r in records if r["semantic_overlap_candidate_ids"]],
            "note": "Lexical overlap is not semantic equivalence or evidence of truth; no automatic cross-source merging or performance-driven filtering."}


def draft_bank(source, records, reconciliation_hash):
    candidates = [r for r in records if r["source_model"] == source]
    classes, blockers = [], ["researcher_wording_and_dispositions_not_approved", "research_cache_creation_not_authorized"]
    for label, name in enumerate(("glioma tumor", "meningioma tumor", "pituitary tumor", "normal brain")):
        kept = [r for r in candidates if r["class_id"] == label and r["proposed_disposition"] in KEEP]
        if not kept:
            blockers.append(f"class_{label}_zero_proposed_descriptions")
        classes.append({"id": label, "name": name, "proposed_count": len(kept),
                        "proposed_descriptions": [{"candidate_id": r["candidate_id"], "original_text": r["original_text"],
                            "text": r["proposed_final_text"], "proposed_text_sha256": r["proposed_text_sha256"],
                            "literature_references": r["literature_references"],
                            "record_in_candidate_audit": r["candidate_id"], "human_approval_status": "PENDING_RESEARCHER",
                            "clinically_verified": False} for r in kept]})
    return seal({"schema_version": 1, "artifact_type": "biomedccpl_research_proposal", "artifact_version": "v1",
        "status": "DRAFT", "verification_status": "LITERATURE_SCREENED_RESEARCH_ONLY", "clinically_verified": False,
        "human_approval_status": "PENDING_RESEARCHER", "cache_input_allowed": False,
        "dataset": "BTMRI", "modality": "brain MRI (sequence unspecified)", "source_model": source,
        "generator": candidates[0]["generator"], "classes": classes, "candidate_audit": candidates,
        "reconciliation_sha256": reconciliation_hash, "future_encoding_blockers": blockers,
        "images_or_predictions_used": False, "clinical_authority": "none; AI literature assessments are supporting judgments only"})


def validate_draft(bank, ledger, originals):
    if seal(bank) != bank:
        raise ValueError("Draft content hash mismatch")
    required = {"artifact_type": "biomedccpl_research_proposal", "status": "DRAFT",
                "verification_status": "LITERATURE_SCREENED_RESEARCH_ONLY", "clinically_verified": False,
                "human_approval_status": "PENDING_RESEARCHER", "cache_input_allowed": False}
    for key, value in required.items():
        if type(bank.get(key)) != type(value) or bank[key] != value:
            raise ValueError(f"Research draft cannot masquerade as approved/clinical: {key}")
    source = bank["source_model"]
    rows = bank["candidate_audit"]
    expected_ids = {k for k, c in originals.items() if c["source"] == source}
    if len(rows) != len(expected_ids) or {r["candidate_id"] for r in rows} != expected_ids:
        raise ValueError("Candidate audit coverage/source mismatch")
    selected = set()
    expected_classes = ["glioma tumor", "meningioma tumor", "pituitary tumor", "normal brain"]
    if [(c["id"], c["name"]) for c in bank["classes"]] != list(enumerate(expected_classes)):
        raise ValueError("Draft class mapping differs from official labels")
    for c in bank["classes"]:
        proposed = [r for r in rows if r["class_id"] == c["id"] and r["proposed_disposition"] in KEEP]
        entries = c["proposed_descriptions"]
        if c["proposed_count"] != len(entries) or [e["candidate_id"] for e in entries] != [r["candidate_id"] for r in proposed]:
            raise ValueError("Unequal class counts must match actual retained candidates")
        if not entries and f'class_{c["id"]}_zero_proposed_descriptions' not in bank["future_encoding_blockers"]:
            raise ValueError("Zero-count class must explicitly block future encoding")
        for e, r in zip(entries, proposed):
            if (e["text"] != r["proposed_final_text"] or e["original_text"] != r["original_text"]
                    or e["proposed_text_sha256"] != r["proposed_text_sha256"]
                    or e["literature_references"] != r["literature_references"]
                    or e["clinically_verified"] is not False or e["human_approval_status"] != "PENDING_RESEARCHER"):
                raise ValueError("Proposed text/status differs from candidate audit")
            selected.add(e["candidate_id"])
    for r in rows:
        original = originals[r["candidate_id"]]
        if (r["original_text"] != original["original_text"] or r["original_text_sha256"] != original["original_text_sha256"]
                or r["source_model"] != source or r["class_id"] != original["class_id"]
                or r["class_name"] != original["class_name"] or r["generator"]["digest"] != original["model_digest"]
                or r["generator"]["model"] != original["model"]
                or r["raw_output_sha256"] != original["raw_output_sha256"]
                or r["raw_output_file"] != original["raw_output_file"]
                or r["prompt_sha256"] != original["prompt_sha256"]):
            raise ValueError("Original text, model identity or class provenance differs")
        for key in ("status", "verification_status", "clinically_verified", "human_approval_status", "cache_input_allowed"):
            if type(r.get(key)) != type(required[key]) or r[key] != required[key]:
                raise ValueError("Candidate cannot masquerade as clinically verified/approved")
        if r["proposed_disposition"] not in DISPOSITIONS or not r["material_claim_screen"]:
            raise ValueError("Disposition and material claim evidence status required")
        final = r["proposed_final_text"]
        if r["proposed_disposition"] in KEEP:
            if not isinstance(final, str) or not final.strip() or len(final.split()) > 70 or r["candidate_id"] not in selected:
                raise ValueError("Retained proposal needs nonempty bounded English text")
            if r["proposed_text_sha256"] != hashlib.sha256(final.encode()).hexdigest():
                raise ValueError("Proposed-text hash mismatch")
            if r["proposed_disposition"] == "KEEP_ORIGINAL_PROPOSED" and final != r["original_text"]:
                raise ValueError("Original-keep disposition silently changed wording")
            if r["proposed_disposition"] == "KEEP_REVISED_PROPOSED" and (final == r["original_text"] or not r["token_edit_operations"]):
                raise ValueError("Revision must actually change text and record changes")
            assessment = r.get("retained_claim_assessment")
            if (not isinstance(assessment, dict) or assessment.get("text") != final
                    or assessment.get("evidence_ids") != r["literature_references"]
                    or assessment.get("evidence_status") not in (
                        "OPERATIONAL_RESEARCH_DESCRIPTION_NOT_OBSERVED_OR_DIAGNOSTICALLY_VALIDATED",
                        "LITERATURE_SUPPORTED_CONDITIONAL_TENDENCY")
                    or assessment.get("applicability_status") != "CONDITIONAL_ON_VISIBLE_ANATOMY_NOT_ESTABLISHED_FOR_LOCAL_IMAGES"):
                raise ValueError("Retained claim needs an explicit limited evidence/applicability assessment")
        elif final is not None or r["retained_claim_assessment"] is not None:
            raise ValueError("Held/excluded candidate must not silently receive usable final text")
        for claim in r["material_claim_screen"]:
            if not claim.get("claim") or not claim.get("literature_status"):
                raise ValueError("Every material claim needs an evidence status")
        used = set(r["literature_references"]) | {s for c in r["material_claim_screen"] for s in c["evidence_ids"]}
        if not used <= ledger.keys():
            raise ValueError("Unresolved citation identifier")
        if final and any(ledger[s]["identifier_status"] != "RESOLVED" or ledger[s]["verification"]["level"] in ("METADATA_ONLY", "NOT_USED_AS_SCIENTIFIC_EVIDENCE") for s in r["literature_references"]):
            raise ValueError("Retained medical text cannot rely on unexamined/context-only sources")
        if any(originals[k]["source"] != source for k in r["semantic_overlap_candidate_ids"]):
            raise ValueError("Source banks must remain separate")
    if duplicate_report(rows)["exact_retained_duplicates"]:
        raise ValueError("Duplicate proposed descriptions require resolution")
    return {"status": "PASS", "source": source, "counts": [c["proposed_count"] for c in bank["classes"]],
            "zero_count_blockers": [x for x in bank["future_encoding_blockers"] if "zero_proposed" in x]}


def markdown_cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def references(ids, ledger):
    return ", ".join(f'[{s}]({ledger[s]["verification"]["url"]})' for s in ids if ledger[s]["verification"].get("url"))


def approval_packet(records, ledger):
    lines = ["# BTMRI proposed wording — researcher approval packet", "",
        "**DRAFT — LITERATURE_SCREENED_RESEARCH_ONLY — all 40 decisions and 15 retained texts are unapproved.**", "",
        "This is a proposal, not a clinical review journal. Original texts are reproduced for traceability and may contain incorrect claims. "
        "An empty final-text cell means HOLD or EXCLUDE; it must not be encoded. Source banks remain separate. "
        "Publication links support only the limited claim appraisals in the reconciliation/ledger, not the original text wholesale.", "",
        "| Candidate ID | Class / source | Original description | Proposed corrected description | Proposed disposition | Evidence | Remaining uncertainty |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in records:
        values = [r["candidate_id"], f'{r["class_id"]}: {r["class_name"]} / {r["source_model"]}', r["original_text"],
                  r["proposed_final_text"] or "— no text proposed for use", r["proposed_disposition"],
                  references(r["literature_references"], ledger), r["remaining_uncertainty"]]
        lines.append("| " + " | ".join(markdown_cell(x) for x in values) + " |")
    lines += ["", "## Exact human decisions still required", "",
        "Inspect each candidate's original wording, proposed disposition, final text (where present), citation mapping and uncertainty. "
        "Approve, amend, or decline each actual proposal and state which HOLD cases should remain held or require more evidence/metadata. "
        "Record researcher identity, date, purpose restricted to preliminary ML research, exact text/hash and rationale in a NEW artifact. "
        "Do not enter fake radiologist roles or use the old clinical-approval command.", "",
        "A later research-only approval artifact must retain clinically_verified=false and separate literature status from human authorization. "
        "Approval of wording is not authorization to encode a cache or train. Those steps need subsequent explicit authorization and a separately reviewed research-only workflow.", "",
        "No radiologist verification, clinical diagnosis claim, encoder/cache operation, new LLM call, benchmark or held-out evaluation occurred.", ""]
    return "\n".join(lines)


def report(document, ledger, banks):
    rows, counts = document["candidates"], document["summary"]
    lines = ["# BTMRI Gate 2 — scientific evidence reconciliation", "",
        "**DRAFT v1 — STOP: RESEARCHER APPROVAL REQUIRED. LITERATURE_SCREENED_RESEARCH_ONLY.**", "",
        "All original generation artifacts, external assessments and review journals remain unchanged. "
        "This report proposes wording and dispositions for preliminary machine-learning research. "
        "It is not expert radiology verification, does not validate any actual image, and grants no cache/training authorization.", "",
        "## Verified input integrity and agreement", "",
        "All seven files match their package manifest SHA-256 and byte sizes. Each independent JSON contains exactly the same 40 original IDs. "
        "Markdown detailed sections match original text, primary decisions, proposed revision text and citation keys; ChatGPT's full rationale/claim fields also match. "
        "Original bank/journal seals and source/class mappings were checked. Derived JSON/CSV/Markdown comparison decisions were rechecked as convenience data, not evidence. "
        "A package checksum proves consistency with its supplied manifest, not scientific correctness or independent reviewer provenance.", "",
        "| Assessment | ACCEPT | REVISE | REJECT | UNVERIFIABLE |",
        "| --- | ---: | ---: | ---: | ---: |",
        "| ChatGPT | 8 | 24 | 4 | 4 |", "| Claude | 4 | 28 | 7 | 1 |", "",
        "Recomputed agreement: **24/40**; disagreement: **16/40**. Joint decisions: **2 both ACCEPT, 20 both REVISE, 2 both REJECT**. "
        "The matching counts do not establish medical correctness. The AI reviews cite overlapping literature; their independence is supplied provenance, not an independently audited empirical fact.", "",
        "## Proposed research-bank counts", "",
        "| Source | Glioma | Meningioma | Pituitary | Normal brain | Total |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for source, bank in banks.items():
        ns = [c["proposed_count"] for c in bank["classes"]]
        lines.append(f'| {source} | '+" | ".join(str(n) for n in ns)+f' | {sum(ns)} |')
    lines += ["", "**2 KEEP_ORIGINAL_PROPOSED; 13 KEEP_REVISED_PROPOSED; 9 HOLD_UNVERIFIED; 16 EXCLUDE_PROPOSED.** "
        "Both banks have at least one provisional description for every class. Approved counts are still zero. "
        "All 40 proposed dispositions require researcher review, including 15 actual texts proposed for retention; nine scientific/metadata holds remain. "
        "Counts are curation outcomes, not model-quality scores, quotas or evidence that one generator is better.", "",
        "## Evidence policy and consequential corrections", "",
        "Brain MRI is the only locally verified modality. Sequence, contrast, plane, field of view, grade/subtype and patient context remain undocumented. "
        "Anatomical features are conditional on adequate depiction, not guaranteed sequence-independent observations. "
        "No local dataset identity or protocol was inferred from Kaggle/figshare resemblance. "
        "No images, predictions, support selection, validation scores or TEST labels informed curation.", "",
        "The reviews sometimes conflate medical possibility, visibility and usefulness. These axes are separated in every candidate's material_claim_screen. "
        "UNVERIFIABLE means evidence/applicability is not established, not necessarily that a phenomenon is false. "
        "Exclusion for redundancy/nonspecificity is a qualitative research-design judgment, not measured predictive utility.", "",
        "- DWI/ADC-only and postcontrast-tail/enhancement-only candidates remain held. Claude's asserted acquisition absence is not established locally. "
        "A conditional reference to an unavailable protocol does not make it a currently usable prior. [Kono et al.](https://pubmed.ncbi.nlm.nih.gov/11415902/), "
        "[Filippi et al.](https://pubmed.ncbi.nlm.nih.gov/11158890/), [Goldsher et al.](https://doi.org/10.1148/radiology.176.2.2367659).",
        "- Vascular encasement, cavernous invasion, lumen compression and arterial-wall invasion are distinct. "
        "The selected cohort in [Molitch et al.](https://doi.org/10.1007/s11102-012-0375-y) cannot establish prevalence for all pituitary tumors. "
        "The unsupported original carotid differential is excluded, not replaced with an opposite diagnostic classifier.",
        "- A new peer-reviewed source, [Tsukamoto and Miki (2023)](https://doi.org/10.1007/s11604-023-01400-7), "
        "was added for direct micro/macroadenoma and chiasmal imaging support. The [publisher correction](https://doi.org/10.1007/s11604-023-01414-1) "
        "was examined. General pituitary imaging references and educational summaries are not sole evidence for every detailed anatomical comparison.",
        "- Normal-class proposals are limited operational no-apparent-mass/no-deformation descriptions, not empirical truths about the local labels. "
        "[Yue et al.](https://doi.org/10.1148/radiology.202.1.8988189) supports age-related variation; "
        "[Vernooij et al.](https://doi.org/10.1056/NEJMoa070972) supports caution about incidental findings in an older population. "
        "Neither establishes a disease-free normal-labeled dataset or validates these negative priors.",
        "- Metadata resolves incomplete citation identities: S7 DOI/PMID, S9 authors/exact title, and S19's exact title/year (2022). "
        "S6 has distinct AJNR and related AJR records; the latter's abstract is not represented as full AJNR verification. "
        "S20 clinical content and S23 full article remain unexamined; neither is a retained-text basis.", "",
        "## All 40 proposed dispositions", "",
        "Full originals, both AI judgments/revisions and proposed texts are preserved in the "
        "[machine draft](../knowledge/local/v1/BTMRI_RECONCILIATION_DRAFT.json) and "
        "[researcher wording packet](../knowledge/local/v1/research_proposals/v1/RESEARCHER_APPROVAL_PACKET.md).", "",
        "| Candidate ID | Class | ChatGPT / Claude | Proposal | Reason | Evidence |",
        "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        values = [r["candidate_id"], f'{r["class_id"]}: {r["class_name"]}',
                  r["ai_assessments"]["chatgpt"]["decision"]+" / "+r["ai_assessments"]["claude"]["decision"],
                  r["proposed_disposition"], r["rationale"], references(r["literature_references"], ledger)]
        lines.append("| "+" | ".join(markdown_cell(x) for x in values)+" |")
    lines += ["", "## The 16 disagreements, prioritized", ""]
    for r in rows:
        if not r["primary_decision_disagreement"]:
            continue
        g, c = r["ai_assessments"]["chatgpt"], r["ai_assessments"]["claude"]
        lines += [f'### {r["candidate_id"]}', "",
            f'ChatGPT: **{g["decision"]}** — {g["rationale"]} Claude: **{c["decision"]}** — '+"; ".join(c["issues"])+".", "",
            r["revision_comparison"], "", r["evidence_reconciliation"], "",
            f'Proposal: **{r["proposed_disposition"]}**. {r["rationale"]} Remaining uncertainty: {r["remaining_uncertainty"]} '
            +references(r["literature_references"], ledger)+".", ""]
    lines += ["## The 20 mutually revised candidates", "",
        "The two exact proposed revisions remain in ai_assessments and revision_history in the machine draft; "
        "the comparison below explains the selected core or why no text is retained. No concatenation was performed.", "",
        "| Candidate ID | Revision reconciliation | Proposal |", "| --- | --- | --- |"]
    for r in rows:
        if r["both_revise"]:
            lines.append("| "+" | ".join(markdown_cell(x) for x in [r["candidate_id"], r["revision_comparison"], r["proposed_disposition"]])+" |")
    lines += ["", "## Verified source ledger and access limitations", "",
        "[Machine source ledger](btmri_gate2_reconciliation_v1/verified-source-ledger.json) contains exact titles, authors, journal/year, "
        "DOI/PMID/PMCID, retrieval URLs/hashes, specific support, acquisition/subtype limits and source-key crosswalks. "
        "Relevant full-text sections were examined for G1/M1/M2/P1/P3; this does not mean every reference or figure was read. "
        "Other levels below are recorded explicitly. Eleven key records were additionally verified from direct NCBI PubMed XML; "
        "Europe PMC snapshots preserve indexed abstracts/metadata. Failed or empty retrievals remain in the evidence directory. "
        "Only metadata was verified for S20/S23; educational resources and external datasets are context-only, never sole scientific support.", "",
        "| ID | Exact publication / authors / journal / year | DOI / PMID | Examined level | Specific support and limitations |",
        "| --- | --- | --- | --- | --- |"]
    for key, entry in ledger.items():
        if key.startswith("CONTEXT_"):
            continue
        authors = entry["authors"]
        if isinstance(authors, list):
            authors = "; ".join(a.get("fullName", str(a)) if isinstance(a, dict) else str(a) for a in authors)
        label = f'{entry["title"]} {authors} {entry["journal"]}, {entry["year"]}.'
        identifiers = references([key], ledger)+f' DOI: {entry.get("doi") or "not available"}; PMID: {entry.get("pmid") or "not available"}'
        lines.append("| "+" | ".join(markdown_cell(x) for x in [key, label, identifiers, entry["verification"]["level"],
            entry["verification"]["supports"]+" "+entry["verification"]["limits"]])+" |")
    lines += ["", "## Methodological and workflow limits", "",
        "No qualified radiologist/neuroradiologist is currently available. All verification remains literature-screened and research-only; "
        "clinically_verified is false everywhere. Neither AI reviewer is a clinical authority. Evidence is heterogeneous: "
        "pictorial reviews, small cohorts, older protocols, grade-specific studies and older normal-population studies have limited transportability. "
        "The broad class names do not establish histology. Medical plausibility is distinct from local visibility and experimental utility.", "",
        "The source banks remain separate and every original ID is retained in the audit. Reconciliation edits may make the banks more similar "
        "and change their lengths/counts; a future source comparison would compare curated, literature-assisted banks rather than untouched generator knowledge. "
        "Report that confound, edit histories and count/length distributions. No model winner is selected. "
        "[Duplicate/overlap audit](../knowledge/local/v1/research_proposals/v1/duplicate-and-overlap-audit.json) distinguishes exact duplicate checks, "
        "lexical cues and curator-identified semantic overlap; none uses outcomes.", "",
        "The existing clinical approval and encoding validators were left unchanged. Drafts use a distinct artifact type, proposed_descriptions fields, "
        "PENDING_RESEARCHER state and cache_input_allowed=false, and are rejected by the current cache-input validator. "
        "A future research-only workflow would require a new, separately reviewed schema/validator: exact candidate/text hashes, researcher identity/date, "
        "purpose limited to ML research, evidence ledger/hash, documented holds/exclusions, nonzero actual per-class counts and explicit authorization. "
        "It must preserve clinically_verified=false and research-only status in any later cache/checkpoint, without pretending a radiologist signed. "
        "No such approval/encoding bypass was implemented here.", "",
        "## Researcher decision required", "",
        "Review all 40 proposed dispositions and the exact 15 retained texts, decide on the nine holds and any exclusions/redundancy choices, "
        "and approve or amend wording/status in a NEW explicit response/artifact. If a class loses all retained candidates, future encoding is blocked. "
        "Then separately authorize any research-cache implementation/construction. No cache, BiomedCCPL training, validation or TEST evaluation is authorized by this report.", "",
        "Reproduce the offline audit with `python tools/reconcile_btmri_research.py`; build mode refuses existing output paths. "
        "Only focused data/provenance tests are used; no model inference or mechanism/benchmark reruns occur.", ""]
    return "\n".join(lines)


def build():
    preflight = verify_inputs()
    if preflight["status"] != "PASS":
        raise ValueError(json.dumps(preflight["errors"]))
    ledger = build_ledger()
    rows = reconciliation_records(ledger)
    document = seal({"schema_version": 1, "artifact_type": "btmri_evidence_reconciliation_proposal", "artifact_version": "v1",
        "created_utc": datetime.now(timezone.utc).isoformat(), "status": "DRAFT",
        "verification_status": "LITERATURE_SCREENED_RESEARCH_ONLY", "clinically_verified": False,
        "human_approval_status": "PENDING_RESEARCHER", "cache_input_allowed": False,
        "input_validation": preflight, "source_ledger": ledger,
        "candidates": rows, "summary": {"candidate_count": 40,
            "proposed_dispositions": dict(Counter(r["proposed_disposition"] for r in rows)),
            "researcher_decisions_pending": 40, "clinical_approvals": 0,
            "disagreements": sum(r["primary_decision_disagreement"] for r in rows),
            "both_revise": sum(r["both_revise"] for r in rows)},
        "provenance": {"curator_proposals_sha256": sha_file(EVIDENCE/"curator_proposals.json"),
            "source_appraisals_sha256": sha_file(EVIDENCE/"source_appraisals.json"),
            "original_review_journals_modified": False, "images_or_predictions_used": False,
            "new_model_generation_calls": 0, "caches_encoded": 0, "training_or_benchmark_runs": 0},
        "review_policy": "AI-assisted literature screening for research only; no expert certification. Current pipeline clinical checks remain unchanged. "
                         "Researcher must inspect/approve exact wording before separate cache authorization."})
    banks = {source: draft_bank(source, rows, document["content_sha256"]) for source in SOURCES.values()}
    _, _, originals = original_candidates()
    checks = [validate_draft(bank, ledger, originals) for bank in banks.values()]
    duplicates = duplicate_report(rows)
    targets = {ROOT/"knowledge/local/v1/BTMRI_RECONCILIATION_DRAFT.json": document,
               EVIDENCE/"input-validation-complete.json": preflight,
               EVIDENCE/"verified-source-ledger.json": ledger,
               OUT/"duplicate-and-overlap-audit.json": duplicates,
               OUT/"RESEARCHER_APPROVAL_PACKET.md": approval_packet(rows, ledger),
               ROOT/"docs/BTMRI_GATE2_EVIDENCE_RECONCILIATION.md": report(document, ledger, banks)}
    targets.update({OUT/f"{source}.BTMRI.DRAFT.json": bank for source, bank in banks.items()})
    if any(p.exists() for p in targets):
        raise FileExistsError("Refusing to overwrite a draft/evidence artifact; use a new version")
    for path, value in targets.items():
        write_new(path, value)
    print(json.dumps({"status": "DRAFT_CREATED_NOT_APPROVED", "validation": checks, "summary": document["summary"]}, indent=2))


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    else:
        print(json.dumps(verify_inputs(), indent=2))
