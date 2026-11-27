"""Gate 3 records and offline verification only; no model or benchmark execution."""
import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.reconcile_btmri_research import (KEEP, original_candidates, read,
    seal, sha_file, validate_draft, verify_inputs, write_new)

OUT = ROOT / "knowledge/local/v1/research_approvals/v1"
EVIDENCE = ROOT / "docs/btmri_gate3_readiness_v1"
GATE2 = ROOT / "docs/btmri_gate2_reconciliation_v1"
PROPOSALS = ROOT / "knowledge/local/v1/research_proposals/v1"
RECON = ROOT / "knowledge/local/v1/BTMRI_RECONCILIATION_DRAFT.json"
PACKET = PROPOSALS / "RESEARCHER_APPROVAL_PACKET.md"
APPROVAL_INPUT = Path("C:/Users/Admin/.codex/attachments/cad0e030-df53-4c0d-87d1-0282426050be/Pasted text.txt")
SOURCES = {"QWEN35_9B": [2, 3, 1, 2], "MEDGEMMA15_4B": [1, 2, 2, 2]}
NAMES = ["glioma tumor", "meningioma tumor", "pituitary tumor", "normal brain"]
FLAGS = dict(researcher_approved=True, research_use_only=True, clinically_verified=False,
             semantic_cache_authorized=False, training_authorized=False,
             validation_evaluation_authorized=False, test_evaluation_authorized=False)
DECISIONS = {"KEEP_ORIGINAL_PROPOSED": 2, "KEEP_REVISED_PROPOSED": 13,
             "HOLD_UNVERIFIED": 9, "EXCLUDE_PROPOSED": 16}
PACKET_SHA = "746e1618ece6951b1e8ee0a500ce07632011825e0a73cfecea48f214cf07ae0b"
RECON_SHA = "3f157720dc95d204eaaa5759f29bc0205193b66ccf3d1270eeeeb1be5bba1329"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def packet_rows():
    rows = {}
    for line in PACKET.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if cells and cells[0].startswith(tuple(SOURCES)):
            require(len(cells) == 7 and cells[0] not in rows, "Malformed/duplicate packet row")
            rows[cells[0]] = cells
    require(len(rows) == 40, "Packet must contain all 40 unique rows")
    return rows


def preflight():
    require(sha_file(PACKET) == PACKET_SHA, "Approval packet changed: STOP")
    require(sha_file(RECON) == RECON_SHA, "Reconciliation changed: STOP")
    old = read(GATE2 / "validation-results.json")
    protected = read(GATE2 / "protected-input-manifest.json")
    protected.update(old["output_sha256"])
    for path, expected in protected.items():
        require(sha_file(ROOT / path) == expected, f"Historical hash mismatch: {path}")
    check = verify_inputs()
    require(check["status"] == "PASS", f"Gate 2 handoff failed: {check['errors']}")
    document = read(RECON)
    require(seal(document) == document, "Invalid reconciliation seal")
    ledger = read(GATE2 / "verified-source-ledger.json")
    originals = original_candidates()[2]
    for source in SOURCES:
        validate_draft(read(PROPOSALS / f"{source}.BTMRI.DRAFT.json"), ledger, originals)
    packet = packet_rows()
    require(set(packet) == {r["candidate_id"] for r in document["candidates"]}, "Packet ID mismatch")
    for row in document["candidates"]:
        cells = packet[row["candidate_id"]]
        require(cells[1] == f"{row['class_id']}: {row['class_name']} / {row['source_model']}", "Packet source/class mismatch")
        require(cells[2] == row["original_text"], "Original text differs from packet")
        require(cells[4] == row["proposed_disposition"], "Packet disposition mismatch")
        if row["proposed_disposition"] in KEEP:
            require(cells[3] == row["proposed_final_text"], "Approved wording mismatch: STOP")
            require(text_hash(cells[3]) == row["proposed_text_sha256"], "Approved text hash mismatch")
        else:
            require(row["proposed_final_text"] is None, "Held/excluded record has usable text")
    require(dict(Counter(r["proposed_disposition"] for r in document["candidates"])) == DECISIONS, "Decision counts mismatch")
    # Include every existing Gate 2 evidence file, code/config and knowledge input.
    for folder in (GATE2, ROOT / "knowledge/local/v1", ROOT / "knowledge/external_reviews/BTMRI"):
        for path in folder.rglob("*"):
            if path.is_file() and OUT not in path.parents:
                protected[path.relative_to(ROOT).as_posix()] = sha_file(path)
    for folder in (ROOT / "tools", ROOT / "tests", ROOT / "configs/experiments"):
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix in (".py", ".yaml", ".ps1") and path.name not in (
                    "record_btmri_research_approval.py", "test_btmri_research_approval.py"):
                protected[path.relative_to(ROOT).as_posix()] = sha_file(path)
    protected["docs/SHOT_ADAPTIVE_SEMANTIC_IMPLEMENTATION.md"] = sha_file(ROOT / "docs/SHOT_ADAPTIVE_SEMANTIC_IMPLEMENTATION.md")
    for k in (1, 2):
        path = f"configs/trainers/BiomedCCPL/few_shot/{k}/BTMRI.yaml"
        protected[path] = sha_file(ROOT / path)
    return document, ledger, protected


def stats(texts):
    words, chars = [len(t.split()) for t in texts], [len(t) for t in texts]
    return {"count": len(texts), "words_total": sum(words), "words_min": min(words),
            "words_max": max(words), "words_mean": sum(words) / len(words),
            "characters_total": sum(chars), "characters_min": min(chars),
            "characters_max": max(chars), "characters_mean": sum(chars) / len(chars)}


def build_record(document, timestamp):
    rows = []
    for original in document["candidates"]:
        keep = original["proposed_disposition"] in KEEP
        rows.append({"candidate_id": original["candidate_id"], "dataset": original["dataset"],
            "class_id": original["class_id"], "class_name": original["class_name"],
            "source_model": original["source_model"], "generator": copy.deepcopy(original["generator"]),
            "original_text": original["original_text"], "original_text_sha256": original["original_text_sha256"],
            "approved_disposition": original["proposed_disposition"], "retained_for_research": keep,
            "approved_final_text": original["proposed_final_text"] if keep else None,
            "approved_text_sha256": original["proposed_text_sha256"] if keep else None,
            "wording_status": ("ORIGINAL" if original["proposed_disposition"] == "KEEP_ORIGINAL_PROPOSED" else "REVISED") if keep else None,
            "literature_references": original["literature_references"],
            "ai_assessments": copy.deepcopy(original["ai_assessments"]),
            "gate2_historical_record": copy.deepcopy(original),
            "research_approval_status": "APPROVED_FOR_PRELIMINARY_MACHINE_LEARNING_RESEARCH_ONLY",
            **FLAGS})
    return seal({"schema_version": 1, "artifact_type": "btmri_research_approval_record", "artifact_version": "v1",
        "recorded_utc": timestamp, "dataset": "BTMRI", **FLAGS,
        "approval": {"channel": "researcher confirmation in the current conversation",
            "decision": "APPROVED FOR PRELIMINARY MACHINE-LEARNING RESEARCH ONLY",
            "identity": {"legal_name": None, "signature": None, "medical_qualification": None,
                         "cryptographic_attestation": None, "availability": "unavailable; not inferred"},
            "confirmation_copy": "RESEARCHER_CONFIRMATION.txt", "confirmation_sha256": sha_file(APPROVAL_INPUT),
            "scope": "15 exact retained texts and all 25 non-retained dispositions; no encoding, training or evaluation",
            "event_time": None, "event_time_note": "Exact human confirmation timestamp unavailable; recorded_utc is artifact creation time"},
        "provenance": {"approval_packet_path": str(PACKET.relative_to(ROOT).as_posix()),
            "approval_packet_file_sha256": PACKET_SHA, "reconciliation_file_sha256": RECON_SHA,
            "reconciliation_content_sha256": document["content_sha256"],
            "literature_ledger_file_sha256": sha_file(GATE2 / "verified-source-ledger.json"),
            "ai_review_files": document["input_validation"]["hashes"],
            "gate2_provenance": document["provenance"], "clinical_journals_modified": False},
        "summary": {"candidate_count": 40, "retained_count": 15, "approved_dispositions": DECISIONS,
            "retained_counts": SOURCES, "clinical_approvals": 0},
        "candidates": rows})


def build_manifest(record, source):
    classes = []
    for cid, name in enumerate(NAMES):
        rows = [r for r in record["candidates"] if r["source_model"] == source and r["class_id"] == cid and r["retained_for_research"]]
        descriptions = [{key: copy.deepcopy(r[key]) for key in ("candidate_id", "source_model", "original_text",
            "original_text_sha256", "approved_final_text", "approved_text_sha256", "wording_status", "literature_references")}
            for r in rows]
        classes.append({"id": cid, "name": name, "approved_count": len(rows), "descriptions": descriptions,
                        "text_lengths": stats([r["approved_final_text"] for r in rows])})
    return seal({"schema_version": 1, "artifact_type": "biomedccpl_research_approved_manifest", "artifact_version": "v1",
        "dataset": "BTMRI", "source_model": source, "generator": next(r["generator"] for r in record["candidates"] if r["source_model"] == source),
        "approval_record": "RESEARCH_APPROVAL.json", "approval_record_content_sha256": record["content_sha256"],
        "approval_packet_file_sha256": PACKET_SHA, **FLAGS,
        "length_definition": "Words = Python str.split whitespace-delimited items; characters = Unicode code points including spaces and punctuation; not encoder tokens",
        "classes": classes, "text_lengths": stats([d["approved_final_text"] for c in classes for d in c["descriptions"]])})


def validate_record(record, document):
    require(seal(record) == record, "Approval record seal mismatch")
    require(record == build_record(document, record["recorded_utc"]), "Approval record differs from authorized decision/provenance")
    require(record["artifact_type"] == "btmri_research_approval_record", "Wrong approval schema")
    require(all(record.get(k) is v for k, v in FLAGS.items()), "Research restrictions mismatch")
    require(record["approval"]["channel"] == "researcher confirmation in the current conversation", "Approval channel mismatch")
    require(all(record["approval"]["identity"][k] is None for k in ("legal_name", "signature", "medical_qualification", "cryptographic_attestation")), "Invented identity")
    require(record["provenance"]["reconciliation_file_sha256"] == RECON_SHA and record["provenance"]["approval_packet_file_sha256"] == PACKET_SHA, "Approval provenance mismatch")
    originals = {r["candidate_id"]: r for r in document["candidates"]}
    rows = record["candidates"]
    require(len(rows) == 40 and {r["candidate_id"] for r in rows} == set(originals), "All 40 decisions required")
    require(dict(Counter(r["approved_disposition"] for r in rows)) == DECISIONS, "Approval disposition counts mismatch")
    for r in rows:
        o = originals[r["candidate_id"]]
        require(r["gate2_historical_record"] == o, "Historical reconciliation record changed")
        for k in ("dataset", "class_id", "class_name", "source_model", "generator", "original_text", "original_text_sha256", "ai_assessments", "literature_references"):
            require(r[k] == o[k], f"Original/review provenance changed: {k}")
        require(all(r.get(k) is v for k, v in FLAGS.items()), "Candidate restrictions mismatch")
        require(r["approved_disposition"] == o["proposed_disposition"], "Unapproved disposition change")
        keep = o["proposed_disposition"] in KEEP
        require(r["retained_for_research"] is keep, "Retained disposition mismatch")
        require(r["approved_final_text"] == (o["proposed_final_text"] if keep else None), "Approved text mismatch: STOP")
        require(r["approved_text_sha256"] == (o["proposed_text_sha256"] if keep else None), "Approved text hash mismatch")
        require(text_hash(r["original_text"]) == r["original_text_sha256"], "Original hash mismatch")
        expected = ("ORIGINAL" if o["proposed_disposition"] == "KEEP_ORIGINAL_PROPOSED" else "REVISED") if keep else None
        require(r["wording_status"] == expected, "Wording status mismatch")
    return True


def validate_manifest(bank, record, ledger):
    require(seal(bank) == bank, "Manifest seal mismatch")
    source = bank.get("source_model")
    require(source in SOURCES, "Unknown source")
    require(bank == build_manifest(record, source), "Manifest differs from exact approved source bank")
    require([c["approved_count"] for c in bank["classes"]] == SOURCES[source], "Count mismatch")
    ids, texts = [], []
    for c in bank["classes"]:
        require(len(c["descriptions"]) >= 1, "Empty class")
        for d in c["descriptions"]:
            ids.append(d["candidate_id"])
            text = d["approved_final_text"]
            texts.append(text)
            require(text_hash(text) == d["approved_text_sha256"], "Text hash mismatch")
            require(d["source_model"] == source, "Mixed source")
            require(d["literature_references"] and all(k in ledger for k in d["literature_references"]), "Invalid evidence reference")
    require(len(ids) == len(set(ids)) and len(texts) == len(set(texts)), "Duplicate or padded candidate")
    return {"source": source, "counts": SOURCES[source], "text_lengths": bank["text_lengths"]}


def manifest_markdown(bank):
    lines = [f"# {bank['source_model']} BTMRI approved research bank v1", "",
        "Researcher approved; preliminary ML research only. Clinically verified: false. Encoding/training/evaluation authorized: false.", "",
        f"Approval record content SHA-256: `{bank['approval_record_content_sha256']}`.", "",
        "Words use whitespace splitting; characters include spaces/punctuation. Counts below are not tokenizer lengths.", "",
        "| Class | Count | Words total (min–max) | Characters total (min–max) |",
        "|---|---:|---:|---:|"]
    for c in bank["classes"]:
        s = c["text_lengths"]
        lines.append(f"| {c['id']}: {c['name']} | {s['count']} | {s['words_total']} ({s['words_min']}–{s['words_max']}) | {s['characters_total']} ({s['characters_min']}–{s['characters_max']}) |")
    lines += ["", f"Source totals: {json.dumps(bank['text_lengths'], sort_keys=True)}", ""]
    ledger = read(GATE2 / "verified-source-ledger.json")
    for c in bank["classes"]:
        lines += [f"## {c['id']}: {c['name']}", ""]
        for d in c["descriptions"]:
            refs = ", ".join(f"[{k}]({ledger[k]['verification']['url']})" for k in d["literature_references"])
            lines += [f"### {d['candidate_id']}", "", d["approved_final_text"], "",
                f"Wording: {d['wording_status']}. SHA-256: `{d['approved_text_sha256']}`. Evidence: {refs}.", ""]
    return "\n".join(lines)


def build():
    document, ledger, protected = preflight()
    record = build_record(document, datetime.now(timezone.utc).isoformat())
    validate_record(record, document)
    banks = {s: build_manifest(record, s) for s in SOURCES}
    for bank in banks.values():
        validate_manifest(bank, record, ledger)
    texts = [d["approved_final_text"] for b in banks.values() for c in b["classes"] for d in c["descriptions"]]
    require(len(set(texts)) == 15, "Cross-source duplicate approved text")
    targets = {OUT / "RESEARCH_APPROVAL.json": record, EVIDENCE / "protected-input-manifest.json": protected}
    for source, bank in banks.items():
        targets[OUT / f"{source}.BTMRI.APPROVED_RESEARCH.json"] = bank
        targets[OUT / f"{source}.BTMRI.APPROVED_RESEARCH.md"] = manifest_markdown(bank)
    require(not any(p.exists() for p in [*targets, OUT / "RESEARCHER_CONFIRMATION.txt"]), "Refusing overwrite; use a new version")
    for path, value in targets.items():
        write_new(path, value)
    with (OUT / "RESEARCHER_CONFIRMATION.txt").open("xb") as stream:
        stream.write(APPROVAL_INPUT.read_bytes())
    return verify()


def verify():
    document, ledger, _ = preflight()
    protected = read(EVIDENCE / "protected-input-manifest.json")
    for path, expected in protected.items():
        require(sha_file(ROOT / path) == expected, f"Protected input changed: {path}")
    record = read(OUT / "RESEARCH_APPROVAL.json")
    validate_record(record, document)
    require(sha_file(OUT / "RESEARCHER_CONFIRMATION.txt") == record["approval"]["confirmation_sha256"], "Confirmation copy mismatch")
    require(sha_file(APPROVAL_INPUT) == record["approval"]["confirmation_sha256"], "Conversation attachment changed")
    checks, texts = [], []
    for source in SOURCES:
        bank = read(OUT / f"{source}.BTMRI.APPROVED_RESEARCH.json")
        checks.append(validate_manifest(bank, record, ledger))
        require((OUT / f"{source}.BTMRI.APPROVED_RESEARCH.md").read_text(encoding="utf-8") == manifest_markdown(bank), "Human/machine manifest mismatch")
        texts += [d["approved_final_text"] for c in bank["classes"] for d in c["descriptions"]]
    require(len(texts) == len(set(texts)) == 15, "Cross-source duplication")
    return {"status": "PASS", "candidate_count": 40, "retained_count": 15, "approved_dispositions": DECISIONS,
        "protected_files_verified": len(protected), "banks": checks, "failures": [], **FLAGS,
        "production_encoder_loads": 0, "research_caches_encoded": 0, "training_runs": 0, "benchmark_evaluations": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("record", "verify"))
    args = parser.parse_args()
    print(json.dumps(build() if args.command == "record" else verify(), indent=2))
