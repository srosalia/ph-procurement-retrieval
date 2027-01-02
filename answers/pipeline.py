"""Offline answer drafts over the accepted top three pages. No network provider."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from retrieval.bm25 import BM25Retriever, tokenize
from retrieval.corpus import SOURCE_FILES, load_corpus_pages
from retrieval.hybrid import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
STOP = set("what which who is are was were will be a an the for on to with in of this that and from by how".split())


def normalize(text):
    return " ".join(text.split())


def passage(text, question, limit=1500):
    """Bound context within each ranked page. Keep one contiguous window."""
    text = normalize(text)
    if len(text) <= limit:
        return text
    terms = set(tokenize(question)) - STOP
    starts = list(range(0, len(text) - limit, limit // 3)) + [len(text) - limit]
    windows = [text[i:i + limit] for i in starts]
    return max(windows, key=lambda w: len(terms.intersection(tokenize(w))))


def context(question, retriever, pages):
    if not question.strip() or len(question) > 600:
        raise ValueError("Use a question of 1–600 characters.")
    lookup = {(p.source_id, p.page): p.text for p in pages}
    passages = []
    for source_id, page, _ in retriever.retrieve(question, top_k=3):
        text = passage(lookup[source_id, page], question)
        if text:
            passages.append(dict(passage=len(passages) + 1, source_id=source_id, page=page, text=text))
    return {"question": question, "passages": passages}


def request_id(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def insufficient(reason):
    return {"status": "insufficient_evidence", "answer": None, "citations": [], "reason": reason}


def numbers(text):
    return set(re.findall(r"\d+(?:[.,]\d+)*", text))


def negated(text):
    text = re.sub(r"\bNo\.\s*(?=\d)", "", text, flags=re.I)
    return bool(set(tokenize(text)) & {"no", "not", "never", "prohibited", "forbidden", "cannot"})


def validate(request, response):
    """Check the whole response before releasing any answer or quotation."""
    if not isinstance(response, dict) or set(response) != {"sufficient", "claims"}:
        return insufficient("invalid_response")
    if response["sufficient"] is False:
        return insufficient("model_abstained")
    claims = response["claims"]
    if (response["sufficient"] is not True or not isinstance(claims, list)
            or not 1 <= len(claims) <= 3):
        return insufficient("invalid_response")

    sentences, citations = [], []
    for item in claims:
        if not isinstance(item, dict) or set(item) != {"statement", "passage", "quote"}:
            return insufficient("invalid_claim")
        ref = item["passage"]
        if type(ref) is not int or not 1 <= ref <= len(request["passages"]):
            return insufficient("unknown_passage")
        src = request["passages"][ref - 1]
        if not isinstance(item["statement"], str) or not isinstance(item["quote"], str):
            return insufficient("invalid_claim")
        statement, quote = normalize(item["statement"]), normalize(item["quote"])
        if not 1 <= len(statement) <= 500 or not 12 <= len(quote) <= 900:
            return insufficient("invalid_claim")
        # Only accept a complete span, never a substring of a larger number or word.
        prefix = r"(?<!\w)(?<!\d[.,])" if quote[0].isdigit() else r"(?<!\w)"
        suffix = r"(?!\w|[.,]\d)" if quote[-1].isdigit() else r"(?!\w)"
        if not re.search(prefix + re.escape(quote) + suffix, src["text"]):
            return insufficient("quote_mismatch")
        if not numbers(statement) <= numbers(quote):
            return insufficient("unsupported_number")
        if negated(statement) != negated(quote):
            return insufficient("polarity_mismatch")
        # Conservative drafts may rearrange words but cannot add new content terms.
        terms = {w for w in tokenize(statement) if w.isalpha()} - STOP
        if not any(len(word) > 2 for word in terms) or not terms.issubset(tokenize(quote)):
            return insufficient("unsupported_statement")
        if re.search(r"[][]|https?://|<|>", statement, re.IGNORECASE):
            return insufficient("invalid_claim")
        n = len(citations) + 1
        sentences.append(f"{statement} [{n}]")
        citations.append(dict(id=n, source_id=src["source_id"], page=src["page"], quote=quote,
                              document=f"inputs/corpus/{SOURCE_FILES[src['source_id']]}#page={src['page']}"))
    return {"status": "draft", "answer": " ".join(sentences), "citations": citations,
            "requires_review": True}


def generate(request, *, local=None, replay=None):
    if (local is None) == (replay is None):
        raise ValueError("Choose exactly one offline mode.")
    if not request["passages"]:
        return insufficient("no_passages")
    if replay is not None:
        record = json.loads(replay.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("request_sha256") != request_id(request):
            raise ValueError("Replay does not match this question and retrieved evidence.")
        response = record.get("response")
    else:
        result = subprocess.run([str(local.resolve())], input=json.dumps(request, ensure_ascii=False),
                                capture_output=True, text=True, timeout=90, check=True,
                                env={k: os.environ[k] for k in ("HOME", "TMPDIR", "LANG") if k in os.environ})
        try:
            response = json.loads(result.stdout)
        except json.JSONDecodeError:
            return insufficient("invalid_response")
    return validate(request, response)


def answer(request, pages, *, local=None, replay=None):
    """Validate the original request first. Report any secondary evidence separately."""
    from .invitation import lookup

    result = generate(request, local=local, replay=replay)
    if result.get("reason") in {"model_abstained", "quote_mismatch"}:
        recovered = lookup(request["question"], pages)
        if recovered:
            draft, evidence = recovered
            draft["initial_reason"] = result["reason"]
            return draft, {"question": request["question"], "passages": [evidence]}
    return result, request


def retrieve_request(question, model_dir, *, pages=None):
    # No fallback to downloads. The loader validates the index and local model.
    if model_dir is None:
        raise ValueError("A cached model directory is required.")
    from retrieval.vector import VectorRetriever
    corpus = ROOT / "inputs/corpus"
    if pages is None:
        pages = load_corpus_pages(corpus)
    vector = VectorRetriever.load(ROOT / "index", corpus, pages=pages, model_dir=model_dir)
    return context(question, HybridRetriever(BM25Retriever(pages), vector), pages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="Local BGE model directory")
    parser.add_argument("--question", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--local", type=Path, help="Trusted executable built from answers/local.swift")
    group.add_argument("--replay", type=Path, help="Saved response bound to the retrieved passages")
    args = parser.parse_args()
    try:
        pages = load_corpus_pages(ROOT / "inputs/corpus")
        request = retrieve_request(args.question, args.model_dir, pages=pages)
        result, _ = answer(request, pages, local=args.local, replay=args.replay)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        print("Offline run failed. Check local assets, model availability or replay identity.",
              type(exc).__name__, file=sys.stderr)
        raise SystemExit(1) from None
    print(json.dumps(dict(mode="local" if args.local else "replay", request_sha256=request_id(request),
                          **result), indent=2, ensure_ascii=False))
