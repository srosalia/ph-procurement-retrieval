"""Offline, development-only evaluation of reviewed answer replays."""
import argparse
import json
import re
from pathlib import Path

from answers import pipeline
from diagnostics.development import ROOT, verify_inputs
from retrieval.cli import build_selected_retrievers
from retrieval.corpus import SOURCE_FILES, load_corpus_pages

RUBRIC = Path(__file__).with_name("answer_rubric.json")


def anchors(rule, fact):
    return [rule["facts"][fact], *rule.get("alternatives", {}).get(fact, [])]


def key(text):
    return pipeline.normalize(text).casefold()


def validate_rule(rule, pages):
    facts = set(rule["facts"])
    statements = rule["statements"]
    if (len({key(s) for s in statements}) != len(statements)
            or {f for group in statements.values() for f in group} != facts
            or not set(rule.get("alternatives", {})) <= facts):
        raise ValueError("Inconsistent reviewed statements")
    for fact in facts:
        for sid, page, span in anchors(rule, fact):
            if not span or span not in pages.get((sid, page), ""):
                raise ValueError(f"Missing reference evidence for {fact}")


def assess(rule, request, claims, refusal=False):
    """Score reviewed propositions independently of the application's validation."""
    if request["question"] != rule["question"]:
        raise ValueError("Question differs from the review key")
    passages = {(p["source_id"], p["page"]): p["text"] for p in request["passages"]}
    required = set(rule["facts"])
    available = {f for f in required if any(
        span in passages.get((sid, page), "") for sid, page, span in anchors(rule, f))}
    reviewed = {key(text): facts for text, facts in rule["statements"].items()}
    covered, supported, details = set(), set(), []
    for i, (text, cite) in enumerate(claims, 1):
        facts = reviewed.get(key(text), [])
        covered.update(facts)
        sid, page = cite.get("source_id"), cite.get("page")
        quote = pipeline.normalize(cite.get("quote", ""))
        valid = (type(page) is int and isinstance(sid, str) and sid in SOURCE_FILES and type(cite.get("id")) is int
                 and cite["id"] == i and bool(quote)
                 and quote in passages.get((sid, page), "")
                 and cite.get("document") == f"inputs/corpus/{SOURCE_FILES[sid]}#page={page}")
        backed = {f for f in facts if valid and any(
            (s, p) == (sid, page) and span in quote for s, p, span in anchors(rule, f))}
        supported.update(backed)
        details.append(dict(reviewed_correct=bool(facts), facts=facts, quote_located=valid,
                            citation_supported=bool(facts) and backed == set(facts)))
    if refusal and details:
        raise ValueError("A refusal cannot contain claims")
    accurate = bool(details) and all(c["reviewed_correct"] for c in details)
    complete = bool(required) and required == covered
    success = accurate and complete and all(c["citation_supported"] for c in details)
    if not required:
        outcome = "correct_refusal" if refusal else ("unsupported_answer" if details else "blocked_output")
    elif not details:
        outcome = "retrieval_gap" if available != required else "answer_withheld"
    elif not accurate:
        outcome = "needs_review"
    elif not complete:
        outcome = "partial_answer"
    else:
        outcome = "supported_answer" if success else "citation_failure"
    return dict(outcome=outcome, explicit_abstention=refusal, answerable=bool(required), context_sufficient=bool(required) and available == required,
                missing_in_context=sorted(required - available), claims=details,
                required=sorted(required), missing=sorted(required - covered),
                supported=sorted(supported), complete=complete, fully_supported=success)


def proposed(response, request):
    """Resolve model passage ordinals without treating them as verified citations."""
    if type(response.get("sufficient")) is not bool or not isinstance(response.get("claims"), list):
        raise ValueError("Invalid replay structure")
    if response["sufficient"] != bool(response["claims"]):
        raise ValueError("Inconsistent replay decision")
    for i, item in enumerate(response["claims"], 1):
        n = item["passage"]
        cite = {}
        if type(n) is int and 1 <= n <= len(request["passages"]):
            p = request["passages"][n - 1]
            sid, page = p["source_id"], p["page"]
            cite = dict(id=i, source_id=sid, page=page, quote=item["quote"],
                        document=f"inputs/corpus/{SOURCE_FILES[sid]}#page={page}")
        yield item["statement"], cite


def delivered(result):
    if result["status"] == "insufficient_evidence":
        if result["answer"] is not None or result["citations"]:
            raise ValueError("Refusal leaked an answer")
        return []
    if result["status"] != "draft":
        raise ValueError("Unexpected application status")
    pieces = re.split(r" \[(\d+)\](?: |$)", result["answer"])
    if pieces[-1] or len(pieces) == 1:
        raise ValueError("Malformed answer markers")
    citations = result["citations"]
    links = [int(n) for n in pieces[1::2]]
    if len(citations) > len(links):
        raise ValueError("Orphan citation")
    return [(text, citations[i] if ref == i + 1 and i < len(citations) else {})
            for i, (text, ref) in enumerate(zip(pieces[:-1:2], links, strict=True))]


def summarize(rows):
    answerable = [r for r in rows if r["answerable"]]
    unknown = [r for r in rows if not r["answerable"]]
    claims = [claim for r in rows for claim in r["claims"]]
    return {
        "claims": len(claims),
        "reviewed_correct": sum(c["reviewed_correct"] for c in claims),
        "quotes_located": sum(c["quote_located"] for c in claims),
        "claims_supported_by_citation": sum(c["citation_supported"] for c in claims),
        "answerable": len(answerable),
        "required_facts": sum(len(r["required"]) for r in answerable),
        "covered_facts": sum(len(r["required"]) - len(r["missing"]) for r in answerable),
        "supported_facts": sum(len(r["supported"]) for r in answerable),
        "complete_answers": sum(r["complete"] for r in answerable),
        "fully_supported_answers": sum(r["fully_supported"] for r in answerable),
        "explicit_abstentions": sum(r["explicit_abstention"] for r in rows),
        "abstentions_with_evidence": sum(r["explicit_abstention"] and r["context_sufficient"] for r in rows),
        "answerable_withheld": sum(not r["claims"] for r in answerable),
        "unanswerable": len(unknown),
        "correct_refusals": sum(r["outcome"] == "correct_refusal" for r in unknown),
        "context_limited_abstentions": sum(r["explicit_abstention"] and not r["context_sufficient"] for r in answerable),
    }


def run(model_dir):
    verify_inputs()
    corpus = ROOT / "inputs/corpus"
    pages = load_corpus_pages(corpus)
    texts = {(p.source_id, p.page): pipeline.normalize(p.text) for p in pages}
    rules = json.loads(RUBRIC.read_text())
    examples = ROOT / "answers/examples"
    if not rules or set(rules) != {p.stem for p in examples.glob("*.json")}:
        raise ValueError("Replay and review sets differ")
    if model_dir is None:
        raise ValueError("Local model required")
    hybrid = build_selected_retrievers("hybrid", corpus, ROOT / "index", model_dir)[1]["hybrid"]
    cases = {}
    for name, rule in rules.items():
        validate_rule(rule, texts)
        path = examples / (name + ".json")
        record = json.loads(path.read_text())
        request = pipeline.context(record["question"], hybrid, pages)
        result = pipeline.generate(request, replay=path)
        raw = record["response"]
        cases[name] = {
            "note": rule["note"], "reason": result.get("reason"),
            "proposal": assess(rule, request, proposed(raw, request), raw["sufficient"] is False),
            "released": assess(rule, request, delivered(result), result.get("reason") == "model_abstained"),
        }
    verify_inputs()
    return {"scope": "development_replay", "cases": cases, "summary": {
        stage: summarize([c[stage] for c in cases.values()]) for stage in ("proposal", "released")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().model_dir), indent=2))
