#!/usr/bin/env python3
"""Minimal reproducible Okapi BM25 page-level baseline for ph-procurement-retrieval-eval.

Indexes only the PDF pages listed in SOURCE_FILES (never answer keys or reviewer notes).
Searches using each record's `question` field alone.

Reports three separate metrics over answerable cases:
  - Hit@k: at least one annotated supporting (source_id, page) is in top k.
  - AllAnnotated@k: every distinct annotated supporting (source_id, page) is in top k.
  - Sufficient@k: top k contains every (source_id, page) in at least one acceptable_evidence_set.

Example run commands:
  python3 ph-procurement-retrieval-eval/baseline_bm25.py --self-test
  python3 ph-procurement-retrieval-eval/baseline_bm25.py \
      --corpus-dir ph-procurement-retrieval-eval/corpus \
      --eval-file ph-procurement-retrieval-eval/development.jsonl \
      --top-k 3
  python3 ph-procurement-retrieval-eval/baseline_bm25.py \
      --corpus-dir ph-procurement-retrieval-eval/corpus \
      --eval-file ph-procurement-retrieval-eval/holdout.jsonl \
      --top-k 3
"""
import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
import pypdf
from pypdf import PdfReader

SOURCE_FILES = {
    "gppb_pbd_2025_004": "gppb_pbd_bac-gds-2025-004-epa.pdf",
    "gppb_sbb1_2025_004": "gppb_sbb1_2024-01.pdf",
    "gppb_sbb2_2025_004": "gppb_sbb2_2024-02.pdf",
    "gppb_sbb1_2025_002": "gppb_sbb1_catering_2024-01.pdf",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str):
    return TOKEN_RE.findall(text.lower())


def parse_acceptable_sets(case: dict):
    """Validate and normalize acceptable_evidence_sets into deduplicated sets of (source_id, page)."""
    ev_pages = {(ev["source_id"], ev["page"]) for ev in case["evidence"]}
    acc_raw = case.get("acceptable_evidence_sets")
    if not case["answerable"]:
        if ev_pages or acc_raw:
            raise ValueError(f"{case.get('id')}: unanswerable case must have empty evidence and acceptable_evidence_sets")
        return []
    if not ev_pages:
        raise ValueError(f"{case.get('id')}: answerable case must have non-empty evidence")
    if not isinstance(acc_raw, list) or len(acc_raw) == 0:
        raise ValueError(f"{case.get('id')}: answerable case must have non-empty acceptable_evidence_sets")
    parsed = []
    for idx, raw_set in enumerate(acc_raw):
        if not isinstance(raw_set, list) or len(raw_set) == 0:
            raise ValueError(f"{case.get('id')}: acceptable_evidence_sets[{idx}] cannot be empty")
        dedup = set()
        for item in raw_set:
            pair = (item["source_id"], int(item["page"]))
            if pair not in ev_pages:
                raise ValueError(f"{case.get('id')}: acceptable set page {pair} has no supporting entry in evidence")
            dedup.add(pair)
        parsed.append(dedup)
    return parsed


def score_case(case: dict, retrieved_pages):
    """Score one answerable case against retrieved (source_id, page) pairs."""
    ev_pages = {(ev["source_id"], ev["page"]) for ev in case["evidence"]}
    acc_sets = parse_acceptable_sets(case)
    ret_set = set(retrieved_pages)

    hit = len(ev_pages & ret_set) > 0
    all_annotated = ev_pages.issubset(ret_set)
    satisfied_sets = [sorted(s) for s in acc_sets if s.issubset(ret_set)]
    sufficient = len(satisfied_sets) > 0
    return {
        "hit": hit,
        "all_annotated": all_annotated,
        "sufficient": sufficient,
        "satisfied_sets": satisfied_sets,
    }


def run_self_test():
    """Verify scorer behavior on two sufficient routes, a partial route, wrong-doc collision, and empty sets."""
    sample_case = {
        "id": "self-test-1",
        "answerable": True,
        "evidence": [
            {"source_id": "document_a", "page": 3},
            {"source_id": "document_b", "page": 1},
            {"source_id": "document_c", "page": 2},
        ],
        "acceptable_evidence_sets": [
            [{"source_id": "document_a", "page": 3}, {"source_id": "document_b", "page": 1}],
            [{"source_id": "document_c", "page": 2}],
        ],
    }
    # 1. Route 1: A3 + B1 -> full sufficient credit, not AllAnnotated
    r1 = score_case(sample_case, [("document_a", 3), ("document_b", 1), ("other", 9)])
    assert r1["hit"] and r1["sufficient"] and not r1["all_annotated"], f"Route 1 failed: {r1}"

    # 2. Route 2: C2 alone -> full sufficient credit, not AllAnnotated
    r2 = score_case(sample_case, [("document_c", 2), ("other", 4), ("other", 5)])
    assert r2["hit"] and r2["sufficient"] and not r2["all_annotated"], f"Route 2 failed: {r2}"

    # 3. Partial route: A3 alone -> Hit only, NOT Sufficient
    r3 = score_case(sample_case, [("document_a", 3), ("other", 4), ("other", 5)])
    assert r3["hit"] and not r3["sufficient"] and not r3["all_annotated"], f"Partial route failed: {r3}"

    # 4. Wrong-document page with same page number: A3 + wrong_doc:1 -> NOT Sufficient
    r4 = score_case(sample_case, [("document_a", 3), ("wrong_doc", 1), ("other", 5)])
    assert r4["hit"] and not r4["sufficient"] and not r4["all_annotated"], f"Wrong-doc check failed: {r4}"

    # 5. Reject empty acceptable set on an answerable case
    for bad_sets in ([], [[]]):
        bad_case = dict(sample_case, acceptable_evidence_sets=bad_sets)
        try:
            score_case(bad_case, [("document_a", 3)])
            raise AssertionError(f"Expected ValueError for bad acceptable_evidence_sets={bad_sets}")
        except ValueError:
            pass

    print("SELF-TEST PASSED: route1, route2, partial, wrong-doc page collision, and empty-set rejection all verified.")


class PageBM25:
    def __init__(self, corpus_dir: Path, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = []  # list of (source_id, page_num, tokens, tf_counter)
        self.df = Counter()

        for sid, fname in SOURCE_FILES.items():
            pdf_path = corpus_dir / fname
            reader = PdfReader(pdf_path)
            for idx, page in enumerate(reader.pages, start=1):
                tokens = tokenize(page.extract_text() or "")
                tf = Counter(tokens)
                self.docs.append((sid, idx, tokens, tf))
                for term in tf:
                    self.df[term] += 1

        self.N = len(self.docs)
        self.avgdl = sum(len(d[2]) for d in self.docs) / max(self.N, 1)

    def search(self, query: str, top_k: int = 3):
        q_tokens = tokenize(query)
        scored = []
        for sid, page_num, tokens, tf in self.docs:
            dl = len(tokens)
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self.df[term]
                idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            scored.append((score, sid, page_num))
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        return scored[:top_k]


def evaluate(corpus_dir: Path, eval_file: Path, top_k: int, k1: float, b: float):
    index = PageBM25(corpus_dir, k1=k1, b=b)
    cases = [json.loads(line) for line in eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    ans_total = 0
    hit_count = 0
    all_annotated_count = 0
    sufficient_count = 0
    unans_total = 0
    per_case = []
    unans_results = []

    for c in cases:
        results = index.search(c["question"], top_k=top_k)
        top_pages = [(sid, pg) for _, sid, pg in results]
        top_k_fmt = [{"source_id": sid, "page": pg, "score": round(sc, 4)} for sc, sid, pg in results]

        if not c["answerable"]:
            parse_acceptable_sets(c)  # enforce empty evidence & acceptable sets
            unans_total += 1
            unans_results.append({
                "id": c["id"],
                "question": c["question"],
                "top_k": top_k_fmt,
            })
            continue

        ans_total += 1
        sc_res = score_case(c, top_pages)
        if sc_res["hit"]:
            hit_count += 1
        if sc_res["all_annotated"]:
            all_annotated_count += 1
        if sc_res["sufficient"]:
            sufficient_count += 1

        per_case.append({
            "id": c["id"],
            "question_type": c["question_type"],
            "hit": sc_res["hit"],
            "all_annotated": sc_res["all_annotated"],
            "sufficient": sc_res["sufficient"],
            "satisfied_sets": sc_res["satisfied_sets"],
            "top_k": top_k_fmt,
        })

    summary = {
        "eval_file": eval_file.name,
        "python_version": sys.version.split()[0],
        "pypdf_version": pypdf.__version__,
        "indexed_pages": index.N,
        "bm25_params": {"k1": k1, "b": b, "top_k": top_k},
        "answerable_total": ans_total,
        "Hit@3": f"{hit_count}/{ans_total}",
        "AllAnnotated@3": f"{all_annotated_count}/{ans_total}",
        "Sufficient@3": f"{sufficient_count}/{ans_total}",
        "unanswerable_total": unans_total,
        "per_case": per_case,
        "unanswerable_top_k": unans_results,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--corpus-dir", type=Path)
    ap.add_argument("--eval-file", type=Path)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--k1", type=float, default=1.5)
    ap.add_argument("--b", type=float, default=0.75)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    else:
        if not args.corpus_dir or not args.eval_file:
            ap.error("--corpus-dir and --eval-file are required unless --self-test is passed.")
        evaluate(args.corpus_dir, args.eval_file, args.top_k, args.k1, args.b)