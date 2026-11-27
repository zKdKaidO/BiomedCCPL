"""Local-only knowledge preparation. No training, image IO, cloud fallback or auto-pull.

Raw responses and review snapshots are immutable. Clinical approval is a human
attestation, never a consequence of parsing or agreement between generators.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"QWEN35_9B": "qwen3.5:9b", "MEDGEMMA15_4B": "medgemma1.5:4b"}
PINNED_DIGESTS = {
    "QWEN35_9B": "6488c96fa5faab64bb65cbd30d4289e20e6130ef535a93ef9a49f42eda893ea7",
    "MEDGEMMA15_4B": "433252621ab154668b5d8be6aff6c1b771bacba045e46e6193da8d6ad1630f2c"}
APPROVED_V2_SHA256 = "47acc449d8892c0505ed2ecb5cce664bbff3eb305d8e35f01250553e23bc7fd5"
CLASSES = ["glioma tumor", "meningioma tumor", "pituitary tumor", "normal brain"]
CLINICAL_ROLES = ("radiologist", "neuroradiologist")
OPTIONS = {"temperature": 0.2, "seed": 17, "num_ctx": 4096,
           "num_predict": 1600, "top_k": 40, "top_p": 0.9,
           "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}
ARRAY_SCHEMA = {"type": "array", "minItems": 0, "maxItems": 5,
                "items": {"type": "string"}}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def seal(value):
    value = copy.deepcopy(value)
    value.pop("content_sha256", None)
    value["content_sha256"] = digest(value)
    return value


def checked(value):
    if seal(value) != value:
        raise ValueError("Artifact content hash mismatch")
    return value


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Redirects forbidden for local inference")


class OllamaLocal:
    """Pinned loopback API; ignores proxies and OLLAMA_HOST. No retry or pull API."""
    endpoint = "http://127.0.0.1:11434"

    def __init__(self):
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def call(self, route, payload=None):
        if route not in ("version", "tags", "show", "ps", "chat", "generate"):
            raise ValueError("Non-approved local API route")
        data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
        req = urllib.request.Request(self.endpoint + "/api/" + route, data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(req, timeout=600) as response:
                body = response.read()
                return json.loads(body), body, response.status
        except urllib.error.HTTPError as error:
            body = error.read()
            return {"error": body.decode("utf-8", errors="replace")}, body, error.code

    def identity(self, source):
        model = SOURCES[source]
        tags = self.call("tags")[0]["models"]
        matches = [x for x in tags if x["name"] == model]
        if len(matches) != 1:
            raise ValueError(f"Required local model absent: {model}; no automatic installation")
        if matches[0]["digest"] != PINNED_DIGESTS[source]:
            raise ValueError("Model tag now points to a different digest; explicit version decision required")
        show, _, code = self.call("show", {"model": model})
        if code != 200 or show.get("details", {}).get("quantization_level") != "Q4_K_M":
            raise ValueError("Unexpected model quantization or show failure")
        return {"source": source, "model": model, "digest": matches[0]["digest"],
                "tag": matches[0], "show": show,
                "runtime": self.call("version")[0], "endpoint": self.endpoint}


def resources(client):
    result = {"recorded_utc": now(), "loaded_models": client.call("ps")[0]}
    try:
        result["nvidia_smi"] = subprocess.run([
            "nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free",
            "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        result["nvidia_smi_error"] = str(error)
    return result


def prompt_bundle():
    original = checked(read(ROOT / "knowledge/requests/v2/BTMRI.gpt4.requests.json"))
    if ([x["name"] for x in original["classes"]] != CLASSES
            or original["content_sha256"] != APPROVED_V2_SHA256
            or original["dataset"] != "BTMRI" or original["num_descriptions"] != 5
            or original["held_out_inputs_used"] is not False):
        raise ValueError("Approved BTMRI v2 metadata mismatch")
    return seal({"schema_version": 1, "artifact_type": "local_prompt_bundle",
                 "dataset": "BTMRI", "modality": original["modality"],
                 "classes": original["classes"], "target_count": 5,
                 "original_v2_bundle_sha256": original["content_sha256"],
                 "requests": [{"class_id": x["class_id"], "messages": x["body"]["messages"]}
                              for x in original["requests"]],
                 "held_out_inputs_used": False, "images_used": False})


def prepare(run, authorization):
    if run.exists():
        raise FileExistsError("Use a new versioned run directory")
    auth = Path(authorization).read_bytes()
    client = OllamaLocal()
    identities = {s: client.identity(s) for s in SOURCES}
    for source, identity in identities.items():
        if not re.fullmatch(r"[0-9a-f]{64}", identity["digest"]):
            raise ValueError("Full local model digest required")
    run.mkdir(parents=True)
    write_new(run / "prompts.json", prompt_bundle())
    write_new(run / "models.json", seal({"created_utc": now(), "models": identities,
        "authorization_path": str(Path(authorization).resolve()),
        "authorization_file_sha256": hashlib.sha256(auth).hexdigest(),
        "options": OPTIONS, "format": ARRAY_SCHEMA, "resource_snapshot": resources(client),
        "sequential_only": True, "clinical_review_status": "PENDING"}))


def request_body(source, messages, identity, smoke=False):
    if source not in SOURCES or identity["model"] != SOURCES[source]:
        raise ValueError("Unauthorized model substitution")
    body = {"model": SOURCES[source], "messages": copy.deepcopy(messages), "stream": False,
            "format": ARRAY_SCHEMA, "keep_alive": "5m", "options": dict(OPTIONS)}
    if smoke:
        body["options"]["num_predict"] = 64
    if source == "QWEN35_9B":
        values = identity["show"].get("thinking", {}).get("values", [])
        if not any(v is False for v in values):
            raise ValueError("Qwen think=false support not advertised; stop rather than fallback")
        body["think"] = False
    return body


def parse_response(response, expected_model):
    """No stripping fences/tags, no repairs, and no ingestion of a thinking field."""
    if response.get("model") != expected_model:
        raise ValueError("Returned model identity differs from pinned request")
    if response.get("done") is not True or response.get("done_reason") != "stop":
        raise ValueError("Incomplete/truncated/non-stop response")
    text = response.get("message", {}).get("content")
    if not isinstance(text, str):
        raise ValueError("Final answer content missing")
    texts = json.loads(text)
    if not isinstance(texts, list) or len(texts) > 5:
        raise ValueError("Expected JSON array of zero to five descriptions")
    if any(not isinstance(t, str) or not t.strip() or len(t.split()) > 70 for t in texts):
        raise ValueError("Description must be nonempty and at most 70 words")
    return texts


def execute_request(client, run, source, label, body, pinned):
    folder = run / source
    folder.mkdir(exist_ok=True)
    # An attempted request cannot be silently repeated, even after interruption.
    request_path = folder / f"{label}.request.json"
    write_new(request_path, body)
    before = resources(client)
    started = now()
    start = time.perf_counter()
    record = {"source": source, "label": label, "model": pinned["model"],
              "model_digest": pinned["digest"], "runtime": pinned["runtime"],
              "prompt_sha256": digest(body["messages"]), "request_sha256": digest(body),
              "request_file": request_path.relative_to(run).as_posix(),
              "started_utc": started, "before": before, "status": "ERROR", "parsed": None}
    try:
        response, raw, code = client.call("chat", body)
        raw_path = folder / f"{label}.response.raw.json"
        with raw_path.open("xb") as stream:
            stream.write(raw)
        record.update(raw_file=raw_path.relative_to(run).as_posix(),
                      raw_sha256=hashlib.sha256(raw).hexdigest(), http_status=code,
                      response_model=response.get("model"), done_reason=response.get("done_reason"),
                      response_metrics={k: v for k, v in response.items()
                                        if k.endswith("duration") or k.endswith("count")},
                      thinking_field_nonempty=bool(response.get("message", {}).get("thinking")))
        if code != 200:
            raise ValueError(f"Local API error: HTTP {code}; see preserved raw response")
        record["parsed"] = parse_response(response, pinned["model"])
        if body.get("think") is False and record["thinking_field_nonempty"]:
            raise ValueError("Runtime returned thinking despite think=false")
        if client.identity(source)["digest"] != pinned["digest"]:
            raise ValueError("Installed model digest changed during execution")
        record["status"] = "VALID_JSON"
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
    record.update(elapsed_seconds=time.perf_counter() - start, finished_utc=now(),
                  after=resources(client))
    write_new(folder / f"{label}.result.json", seal(record))
    print(json.dumps({k: record.get(k) for k in ("source", "label", "status", "elapsed_seconds", "error")}), flush=True)
    return record


def generate(run, source):
    config = checked(read(run / "models.json"))
    bundle = checked(read(run / "prompts.json"))
    client = OllamaLocal()
    pinned = config["models"][source]
    if client.identity(source)["digest"] != pinned["digest"]:
        raise ValueError("Installed model differs from run's pinned identity")
    if client.call("ps")[0].get("models"):
        raise ValueError("Models already loaded; sequential execution requires an idle runtime")
    try:
        smoke = execute_request(client, run, source, "smoke", request_body(source,
            [{"role": "user", "content": 'Return only this JSON array: ["local smoke ok"]'}],
            pinned, smoke=True), pinned)
        if smoke["status"] != "VALID_JSON" or smoke["parsed"] != ["local smoke ok"]:
            raise ValueError("Loading/JSON/thinking smoke test failed; inspect preserved evidence")
        for item in bundle["requests"]:
            execute_request(client, run, source, f'class-{item["class_id"]}',
                            request_body(source, item["messages"], pinned), pinned)
    finally:
        response, raw, code = client.call("generate", {"model": pinned["model"], "keep_alive": 0})
        write_new(run / source / "unload.json", {"response": response, "http_status": code,
                                                "after": resources(client)})
        if code != 200 or client.call("ps")[0].get("models"):
            raise ValueError("Runtime did not unload; stop before another model or encoder")


def quality_flags(text):
    patterns = {
        "acquisition_or_signal_terms_require_expert_check": r"\b(T1|T2|FLAIR|contrast|enhanc\w*|hyperintens\w*|hypointens\w*|signal|axial|coronal|sagittal)\b",
        "nonvisual_or_clinical_terms_require_expert_check": r"\b(symptom\w*|treat\w*|prognos\w*|survival|headache|seizure\w*)\b",
        "absolute_language": r"\b(always|never|diagnostic|pathognomonic|definitive|excludes|proves)\b",
        "attenuation_terms_in_MRI_context": r"\b(hyperdense|hypodense|density|attenuation)\b",
        "strong_confinement_or_universal_appearance": r"\b(confined|restricted|any sequence|all sequences|without evidence|no space.occupying)\b",
        "unprovided_grade_or_behavior": r"\b(high.grade|low.grade|benign|malignant)\b",
        "uncertainty_or_visibility_language": r"\b(may|can|could|overlap|uncertain\w*|visible|if|when|not reliably|limited)\b",
        "anatomical_visibility_needs_review": r"\b(sella\w*|sellar|pituitary|dura\w*|extra.axial|intra.axial|cortex|ventric\w*)\b"
    }
    return {k: sorted(set(m.group(0) for m in re.finditer(p, text, re.I)))
            for k, p in patterns.items()}


def make_candidate(source, item, index, text, record):
    text_hash = hashlib.sha256(text.encode()).hexdigest()
    flags = quality_flags(text)
    return {"candidate_id": f'{source}.BTMRI.c{item["id"]}.n{index+1}.{text_hash[:12]}',
            "source": source, "model": SOURCES[source], "model_digest": record["model_digest"],
            "dataset": "BTMRI", "class_id": item["id"], "class_name": item["name"],
            "original_text": text, "original_text_sha256": text_hash,
            "raw_output_sha256": record["raw_sha256"], "raw_output_file": record["raw_file"],
            "request_file": record["request_file"], "request_sha256": record["request_sha256"],
            "prompt_sha256": record["prompt_sha256"], "word_count": len(text.split()),
            "intended_discriminative_feature": "PENDING: reviewer must identify/confirm the intended visible distinction",
            "potential_acquisition_assumptions": flags["acquisition_or_signal_terms_require_expert_check"],
            "automated_flags": flags, "review_status": "PENDING", "reviewer": None,
            "reviewer_role": None, "revision_history": [], "clinically_verified": False}


def packet(run):
    bundle = checked(read(run / "prompts.json"))
    config = checked(read(run / "models.json"))
    banks = []
    for source in SOURCES:
        candidates, generation = [], []
        for item in bundle["classes"]:
            record = checked(read(run / source / f'class-{item["id"]}.result.json'))
            raw_path = run / record["raw_file"]
            if hashlib.sha256(raw_path.read_bytes()).hexdigest() != record["raw_sha256"]:
                raise ValueError("Raw output hash mismatch")
            if record["model_digest"] != config["models"][source]["digest"]:
                raise ValueError("Model provenance mismatch")
            generation.append(record)
            if record["status"] == "VALID_JSON":
                response = read(raw_path)
                texts = parse_response(response, SOURCES[source])
                if texts != record["parsed"]:
                    raise ValueError("Parsed content differs from raw final response")
                candidates.extend(make_candidate(source, item, i, text, record)
                                  for i, text in enumerate(texts))
        bank = seal({"schema_version": 1, "artifact_type": "local_candidate_bank",
                     "source": source, "dataset": "BTMRI", "modality": bundle["modality"],
                     "classes": bundle["classes"], "prompt_bundle_sha256": bundle["content_sha256"],
                     "generator": {"source": source, "model": SOURCES[source],
                                   "digest": config["models"][source]["digest"],
                                   "runtime": config["models"][source]["runtime"],
                                   "quantization": "Q4_K_M"},
                     "generation": generation, "candidates": candidates,
                     "held_out_inputs_used": False, "images_used": False,
                     "clinical_review_status": "PENDING", "created_utc": now()})
        write_new(run / source / "candidates.json", bank)
        write_new(run / source / "review-initial.json", seal({"schema_version": 1,
            "artifact_type": "candidate_review_journal", "bank_sha256": bank["content_sha256"],
            "events": [], "clinical_review_status": "PENDING"}))
        banks.append(bank)
    comparison_report(run, banks)


def tokens(text):
    return set(re.findall(r"[a-z]{4,}", text.lower())) - {"with", "that", "this", "than", "from", "when", "which", "tumor", "brain"}


def similarity(a, b):
    a, b = tokens(a), tokens(b)
    return len(a & b) / max(1, len(a | b))


def md(text):
    return text.replace("|", "\\|").replace("\n", "<br>").replace("<", "&lt;").replace(">", "&gt;")


def comparison_report(run, banks):
    lines = ["# BTMRI independent local knowledge: Gate 2 review packet", "",
        "**STOP — HUMAN-IN-THE-LOOP GATE 2. All candidates are PENDING and clinically unverified.**", "",
        "QWEN35_9B is Qwen3.5 9B, not Qwen3 8B. No model saw the other model's responses or any image. "
        "Rows below align output order for reading; they do not imply semantic equivalence. "
        "Parsing, lexical overlap, and agreement cannot establish medical correctness.", "",
        "## Actual generation results", "",
        "| Source | Class | Count | JSON status | Seconds | Raw SHA-256 | Raw file |",
        "| --- | --- | ---: | --- | ---: | --- | --- |"]
    for bank in banks:
        for record in bank["generation"]:
            label = int(record["label"].split("-")[1])
            lines.append(f'| {bank["source"]} | {label}: {CLASSES[label]} | '
                f'{len(record["parsed"]) if record["status"] == "VALID_JSON" else 0} | {record["status"]} | '
                f'{record["elapsed_seconds"]:.2f} | `{record["raw_sha256"]}` | [{record["raw_file"]}]({record["raw_file"]}) |')
    pairs = []
    for i, name in enumerate(CLASSES):
        groups = [[c for c in bank["candidates"] if c["class_id"] == i] for bank in banks]
        lines += ["", f"## Class {i}: {name}", "", "| Qwen3.5 9B | MedGemma 1.5 4B |", "| --- | --- |"]
        for j in range(max(map(len, groups), default=0)):
            cells = []
            for group in groups:
                if j >= len(group):
                    cells.append("No candidate returned at this index")
                else:
                    c = group[j]
                    cells.append(f'**{c["candidate_id"]}**<br>{md(c["original_text"])}')
            lines.append("| " + " | ".join(cells) + " |")
        for source_index, group in enumerate(groups):
            for c in group:
                flags = {k: v for k, v in c["automated_flags"].items() if v}
                lines += ["", f'- `{c["candidate_id"]}` ({c["word_count"]} words): automatic review cues: {md(json.dumps(flags, ensure_ascii=False))}.']
                if groups[1-source_index]:
                    other = max(groups[1-source_index], key=lambda d: similarity(c["original_text"], d["original_text"]))
                    pairs.append({"candidate_id": c["candidate_id"], "nearest_other_source": other["candidate_id"],
                        "word_set_jaccard": similarity(c["original_text"], other["original_text"]),
                        "shared_words": sorted(tokens(c["original_text"]) & tokens(other["original_text"]))})
        for bank, group in zip(banks, groups):
            redundancies = [(a["candidate_id"], b["candidate_id"], similarity(a["original_text"], b["original_text"]))
                            for j, a in enumerate(group) for b in group[j+1:]
                            if similarity(a["original_text"], b["original_text"]) >= 0.35]
            lines += ["", f'{bank["source"]} lexical redundancy pairs (Jaccard >= 0.35): {md(json.dumps(redundancies))}.']
    write_new(run / "lexical-comparison.json", {"method": "word-set Jaccard; not clinical or embedding equivalence", "pairs": pairs})
    lines += ["", "## Required human decisions", "",
        "The researcher and qualified radiologist/neuroradiologist must review EVERY candidate, including unflagged text. "
        "Identify its intended visible discriminative feature, check anatomical visibility, acquisition/signal assumptions, "
        "overlap, redundancy and uncertainty. Metadata alone cannot confirm actual lesion location, dural attachment, "
        "sellar visibility, sequence/contrast appearance, or absence of disease in any image. No scores or predictions may guide acceptance.", "",
        "Use ACCEPT, REVISE or REJECT for each stable candidate ID. REVISE preserves original text and requires a later explicit ACCEPT "
        "of that exact revision. Record reviewer identity, role, feature and rationale. Empty class banks block encoding. "
        "Automatic flags are broad lexical cues: even a negated or properly qualified statement may be flagged; unflagged claims can still be wrong.", "",
        "Review inputs: each source's candidates.json and review-initial.json, all original raw responses and request/result records, "
        "and this comparison. Use the review CLI to write a NEW journal snapshot for each decision; never edit an earlier snapshot.", "",
        "Required subsequent authorization: candidate-level qualified clinical review plus researcher approval of the final texts/counts, "
        "then explicit permission for final cache creation. Training, validation measurements, additional datasets and full benchmarks remain unauthorized.", "",
        "## Predefined count sensitivity policy (future, no execution)", "",
        "Primary analyses retain all accepted descriptions and report per-class counts, word/token lengths, truncation checks and "
        "embedding distributions. If counts differ, a sensitivity analysis uses the smaller accepted count for each class in both sources, "
        "taking candidates in ascending stable candidate-ID order, without access to validation/test outcomes. "
        "Zero usable descriptions for either source/class blocks that class-complete comparison. "
        "This deterministic subset may have order bias and is a sensitivity analysis, not a replacement for the primary comparison.", "",
        "No approved cache, real-data training/validation run, clinical certification or source superiority claim was produced.", ""]
    with (run / "GATE2_COMPARISON.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def replay(bank, journal):
    checked(bank)
    checked(journal)
    candidates = bank.get("candidates", [])
    if len({c["candidate_id"] for c in candidates}) != len(candidates):
        raise ValueError("Duplicate candidate IDs")
    for c in candidates:
        if (hashlib.sha256(c["original_text"].encode()).hexdigest() != c["original_text_sha256"]
                or c["source"] != bank["source"] or c["model"] != SOURCES.get(bank["source"])
                or c["model_digest"] != bank["generator"]["digest"]
                or c["dataset"] != bank["dataset"]
                or not any(x["id"] == c["class_id"] and x["name"] == c["class_name"] for x in bank["classes"])):
            raise ValueError("Candidate original-text, model, or class provenance mismatch")
    if journal.get("bank_sha256") != bank["content_sha256"]:
        raise ValueError("Review refers to another candidate bank")
    states = {c["candidate_id"]: {"text": c["original_text"], "status": "PENDING", "events": []}
              for c in bank["candidates"]}
    previous = bank["content_sha256"]
    for event in journal["events"]:
        checked(event)
        if event["previous_sha256"] != previous or event["candidate_id"] not in states:
            raise ValueError("Broken review chain or unknown candidate")
        state = states[event["candidate_id"]]
        if (event["decision"] not in ("ACCEPT", "REVISE", "REJECT")
                or not all(isinstance(event.get(k), str) and event[k].strip()
                           for k in ("reviewer", "role", "note", "reviewed_utc"))):
            raise ValueError("Explicit human review decision and identity/role/rationale required")
        if event["input_text_sha256"] != hashlib.sha256(state["text"].encode()).hexdigest():
            raise ValueError("Review decision applies to a different revision")
        if event["decision"] == "REVISE":
            text = event.get("revised_text")
            if not isinstance(text, str) or not text.strip() or len(text.split()) > 70 or text == state["text"]:
                raise ValueError("Revision must be changed, nonempty and <=70 words")
            state["text"] = text
        elif event.get("revised_text") is not None:
            raise ValueError("Only REVISE may change text")
        if event["decision"] == "ACCEPT" and not (isinstance(event.get("intended_feature"), str)
                                                   and event["intended_feature"].strip()):
            raise ValueError("Acceptance requires a reviewer-confirmed intended feature")
        state.update(status=event["decision"], reviewer=event["reviewer"], role=event["role"])
        state["events"].append(event)
        previous = event["content_sha256"]
    return states


def review_event(bank, journal, candidate, decision, reviewer, role, note, revised_text=None, feature=None):
    states = replay(bank, journal)
    if candidate not in states:
        raise ValueError("Unknown stable candidate ID")
    event = seal({"candidate_id": candidate, "decision": decision, "reviewer": reviewer,
                  "role": role, "note": note, "intended_feature": feature, "reviewed_utc": now(),
                  "revised_text": revised_text,
                  "input_text_sha256": hashlib.sha256(states[candidate]["text"].encode()).hexdigest(),
                  "previous_sha256": journal["events"][-1]["content_sha256"] if journal["events"] else bank["content_sha256"]})
    result = seal({**journal, "events": journal["events"] + [event]})
    replay(bank, result)
    return result


def validate_approved_bank(document, require_review=True):
    source = document["source_kind"]
    bank = document.get("candidate_bank", {})
    journal = document.get("candidate_review", {})
    states = replay(bank, journal)
    if (document.get("dataset") != bank.get("dataset") or document.get("modality") != bank.get("modality")
            or [{"id": c["id"], "name": c["name"]} for c in document["classes"]] != bank["classes"]):
        raise ValueError("Approved metadata differs from original candidate bank")
    expected = {"source": source, "model": SOURCES.get(source), "digest": bank.get("generator", {}).get("digest"),
                "runtime": bank.get("generator", {}).get("runtime"), "quantization": "Q4_K_M"}
    if (source not in SOURCES or bank.get("source") != source or document.get("generator") != expected
            or not re.fullmatch(r"[0-9a-f]{64}", str(expected["digest"]))
            or bank.get("held_out_inputs_used") is not False or bank.get("images_used") is not False):
        raise ValueError("Missing local source provenance")
    for item in document["classes"]:
        accepted = [(c, states[c["candidate_id"]]) for c in bank["candidates"]
                    if c["class_id"] == item["id"] and states[c["candidate_id"]]["status"] == "ACCEPT"]
        if item.get("accepted_candidate_ids") != [c["candidate_id"] for c, _ in accepted]:
            raise ValueError("Accepted candidate IDs differ from reviewed selections")
        if item["descriptions"] != [s["text"] for _, s in accepted] or not accepted:
            raise ValueError("Descriptions must equal actual accepted revisions; zero usable class blocks encoding")
        if require_review and any(s["role"].strip().lower() not in CLINICAL_ROLES for _, s in accepted):
            raise ValueError("Qualified radiology/neuroradiology acceptance required")
    if any(s["status"] not in ("ACCEPT", "REJECT") for s in states.values()):
        raise ValueError("Unresolved PENDING/REVISE candidates remain")
    review = document.get("review", {})
    if require_review and (review.get("status") != "approved" or review.get("clinically_verified") is not True
                           or not review.get("researcher") or not review.get("authorization_note")):
        raise ValueError("Explicit researcher and clinical approval attestations required")


def assemble_reviewed(bank, journal, researcher, authorization_note):
    """Future use ONLY after explicit subsequent Gate 2 authorization."""
    states = replay(bank, journal)
    classes = []
    for item in bank["classes"]:
        accepted = [c for c in bank["candidates"] if c["class_id"] == item["id"]
                    and states[c["candidate_id"]]["status"] == "ACCEPT"]
        classes.append({**item, "accepted_candidate_ids": [c["candidate_id"] for c in accepted],
                        "descriptions": [states[c["candidate_id"]]["text"] for c in accepted]})
    document = seal({"schema_version": 2, "artifact_type": "biomedccpl_descriptions",
        "source_kind": bank["source"], "dataset": bank["dataset"], "modality": bank["modality"],
        "max_descriptions": 5, "classes": classes, "generator": bank["generator"],
        "candidate_bank": bank, "candidate_review": journal,
        "review": {"status": "approved", "clinically_verified": True,
                   "researcher": researcher, "authorization_note": authorization_note,
                   "held_out_inputs_used": False, "approved_utc": now()}})
    validate_approved_bank(document)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--authorization", required=True)
    p = sub.add_parser("generate")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--source", choices=SOURCES, required=True)
    p = sub.add_parser("packet")
    p.add_argument("--run", type=Path, required=True)
    for command in ("review", "assemble-reviewed"):
        p = sub.add_parser(command)
        p.add_argument("--bank", required=True)
        p.add_argument("--journal", required=True)
        p.add_argument("--output", required=True)
        if command == "review":
            p.add_argument("--candidate", required=True)
            p.add_argument("--decision", choices=("ACCEPT", "REVISE", "REJECT"), required=True)
            p.add_argument("--reviewer", required=True)
            p.add_argument("--role", required=True)
            p.add_argument("--note", required=True)
            p.add_argument("--revised-text-file")
            p.add_argument("--feature")
        else:
            p.add_argument("--researcher", required=True)
            p.add_argument("--authorization-note", required=True)
            p.add_argument("--subsequent-gate2-authorization", action="store_true", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.run, args.authorization)
    elif args.command == "generate":
        generate(args.run, args.source)
    elif args.command == "packet":
        packet(args.run)
    else:
        if Path(args.output).exists():
            raise FileExistsError("Refusing to overwrite a review artifact")
        bank, journal = read(args.bank), read(args.journal)
        if args.command == "review":
            revision = Path(args.revised_text_file).read_text(encoding="utf-8") if args.revised_text_file else None
            result = review_event(bank, journal, args.candidate, args.decision, args.reviewer,
                                  args.role, args.note, revision, args.feature)
        else:
            result = assemble_reviewed(bank, journal, args.researcher, args.authorization_note)
        write_new(args.output, result)


if __name__ == "__main__":
    main()
