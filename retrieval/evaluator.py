"""Evaluator strictly separated from retrievers, reusing the supplied baseline_bm25.py scorer."""
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict

from .limits import validate_top_k


def load_supplied_scorer(scorer_path: Path):
    """Import score_case and parse_acceptable_sets directly from the unmodified baseline_bm25.py."""
    spec = importlib.util.spec_from_file_location("supplied_baseline_bm25", str(scorer_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load scorer module from {scorer_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate_retriever(
    method_name: str,
    retriever,
    eval_file: Path,
    scorer_path: Path,
    indexed_pages: int,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Evaluate a retriever on any supplied JSONL file using the unmodified baseline_bm25.score_case."""
    validate_top_k(top_k, allow_full=False)
    scorer = load_supplied_scorer(scorer_path)
    cases = [json.loads(line) for line in eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    ans_total = 0
    hit_count = 0
    all_annotated_count = 0
    sufficient_count = 0
    unans_total = 0
    per_case = []
    unanswerable_results = []

    for case in cases:
        # Strict separation: retriever receives ONLY the question text
        ranked = retriever.retrieve(case["question"], top_k=top_k)
        top_pages = [(sid, pg) for sid, pg, _ in ranked]
        top_k_fmt = [{"source_id": sid, "page": pg, "score": round(sc, 6)} for sid, pg, sc in ranked]

        if not case["answerable"]:
            scorer.parse_acceptable_sets(case)
            unans_total += 1
            unanswerable_results.append({
                "id": case["id"],
                "question": case["question"],
                "question_type": case["question_type"],
                "answerable": False,
                "top_k": top_k_fmt,
            })
            continue

        ans_total += 1
        res = scorer.score_case(case, top_pages)
        if res["hit"]:
            hit_count += 1
        if res["all_annotated"]:
            all_annotated_count += 1
        if res["sufficient"]:
            sufficient_count += 1

        per_case.append({
            "id": case["id"],
            "question": case["question"],
            "question_type": case["question_type"],
            "answerable": True,
            "hit": res["hit"],
            "all_annotated": res["all_annotated"],
            "sufficient": res["sufficient"],
            "satisfied_sets": res["satisfied_sets"],
            "top_k": top_k_fmt,
        })

    return {
        "method": method_name,
        "eval_file": eval_file.name,
        "indexed_pages": indexed_pages,
        "top_k": top_k,
        "answerable_total": ans_total,
        f"Hit@{top_k}": f"{hit_count}/{ans_total}",
        f"AllAnnotated@{top_k}": f"{all_annotated_count}/{ans_total}",
        f"Sufficient@{top_k}": f"{sufficient_count}/{ans_total}",
        "unanswerable_total": unans_total,
        "per_case": per_case,
        "unanswerable_top_k": unanswerable_results,
    }
