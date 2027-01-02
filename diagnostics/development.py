"""Measure the fixed development split using the accepted index and local model."""
import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from retrieval.cli import build_selected_retrievers
from retrieval.evaluator import evaluate_retriever, load_supplied_scorer

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "inputs/development.jsonl"
SCORER = ROOT / "inputs/baseline_bm25.py"


def verify_inputs():
    manifest = json.loads((ROOT / "docs/tracing-baseline.json").read_text())
    for name, expected in manifest["files"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen file changed: {name}")


def check_ranking(ranked, expected, size):
    keys = [(sid, page) for sid, page, _ in ranked]
    if len(keys) != size or len(set(keys)) != size or any(not math.isfinite(s) for _, _, s in ranked):
        raise ValueError("Incomplete, duplicate or nonfinite ranking")
    top = [dict(source_id=sid, page=page, score=round(score, 6)) for sid, page, score in ranked[:3]]
    if top != expected:
        raise ValueError("Top three differ from the accepted development result")
    return keys


def analyze(case, pages, scorer):
    routes = scorer.parse_acceptable_sets(case)
    result = {"id": case["id"], "type": case["question_type"], "top3": pages[:3]}
    if not case["answerable"]:
        return dict(result, outcome="unanswerable_unscored")
    ranks = {key: i for i, key in enumerate(pages, 1)}
    evidence = {(e["source_id"], e["page"]) for e in case["evidence"]}
    if not evidence <= ranks.keys():
        raise ValueError(f"Missing annotated page in full ranking for {case['id']}")
    # A route is complete at its last required page. Any complete route suffices.
    complete = min(max(ranks[key] for key in route) for route in routes)
    first = min(ranks[key] for key in evidence)
    scores = [scorer.score_case(case, pages[:k]) for k in (1, 2, 3)]
    if [s["sufficient"] for s in scores] != [complete <= k for k in (1, 2, 3)]:
        raise ValueError("Rank analysis disagrees with the frozen scorer")
    outcome = "sufficient" if complete <= 3 else ("partial" if first <= 3 else "no_hit")
    result.update(outcome=outcome, first_hit=first, first_sufficient=complete,
                  all_annotated_at_3=scores[-1]["all_annotated"])
    if complete > 3:
        result["missing_by_route"] = [
            [dict(source_id=sid, page=page, rank=ranks[sid, page])
             for sid, page in sorted(route) if ranks[sid, page] > 3] for route in routes]
    return result


def quality(rows):
    scored = [r for r in rows if r["outcome"] != "unanswerable_unscored"]
    if not scored:
        raise ValueError("No answerable cases")
    return {
        "answerable": len(scored), "unscored": len(rows) - len(scored),
        "hit": {str(k): sum(r["first_hit"] <= k for r in scored) for k in (1, 2, 3)},
        "sufficient": {str(k): sum(r["first_sufficient"] <= k for r in scored) for k in (1, 2, 3)},
        "all_annotated_at_3": sum(r["all_annotated_at_3"] for r in scored),
        "mrr_at_3": round(statistics.mean(1 / r["first_hit"] if r["first_hit"] <= 3 else 0
                                          for r in scored), 6),
        "misses": [r["id"] for r in scored if r["first_sufficient"] > 3],
    }


def latency(samples):
    values = sorted(samples)
    return {"count": len(values), "median_ms": statistics.median(values) / 1e6,
            "p95_ms": values[math.ceil(0.95 * len(values)) - 1] / 1e6}


def measure(retrievers, cases, expected, repeats, clock=perf_counter_ns):
    if repeats < 1:
        raise ValueError("Use at least one measured pass")
    timings = {name: {case["id"]: [] for case in cases} for name in retrievers}
    methods = list(retrievers)
    for cycle in range(repeats + 1):
        for i, case in enumerate(cases):
            offset = (cycle + i) % len(methods)
            for name in methods[offset:] + methods[:offset]:
                search = retrievers[name].retrieve
                question = case["question"]
                start = clock()
                ranked = search(question, top_k=3)
                elapsed = clock() - start
                check_ranking(ranked, expected[name][case["id"]], 3)
                if cycle:
                    timings[name][case["id"]].append(elapsed)
    return timings


def run(model_dir, repeats):
    verify_inputs()
    cases = [json.loads(line) for line in DEV.read_text().splitlines() if line.strip()]
    reference = json.loads((ROOT / "dev_results.json").read_text())
    scorer = load_supplied_scorer(SCORER)
    start = perf_counter_ns()
    count, retrievers, meta = build_selected_retrievers(
        "all", ROOT / "inputs/corpus", ROOT / "index", model_dir)
    setup_ms = (perf_counter_ns() - start) / 1e6
    results, expected = {}, {}
    for name, retriever in retrievers.items():
        accepted = reference["methods"][name]
        fresh = evaluate_retriever(name, retriever, DEV, SCORER, count)
        if json.loads(json.dumps(fresh)) != accepted:
            raise ValueError(f"{name} development evaluation differs from frozen results")
        expected[name] = {row["id"]: row["top_k"]
                          for row in accepted["per_case"] + accepted["unanswerable_top_k"]}
        rows = []
        for case in cases:
            full = retriever.retrieve(case["question"], top_k=None)
            pages = check_ranking(full, expected[name][case["id"]], count)
            rows.append(analyze(case, pages, scorer))
        results[name] = {"quality": quality(rows), "cases": rows}

    times = measure(retrievers, cases, expected, repeats)
    for name, by_case in times.items():
        results[name]["warm_search"] = latency(t for samples in by_case.values() for t in samples)
        for row in results[name]["cases"]:
            row["samples_ns"] = by_case[row["id"]]
    verify_inputs()
    return {
        "split": "development", "indexed_pages": count, "model_revision": meta["model_revision"],
        "environment": {"python": platform.python_version(), "system": platform.system(),
                        "architecture": platform.machine(),
                        **{name: version(name) for name in ("numpy", "onnxruntime", "pypdf",
                                                           "tokenizers", "huggingface-hub")}},
        "shared_setup_ms": setup_ms, "warmup_passes": 1, "measured_passes": repeats,
        "methods": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    # The scorer lives under frozen inputs. Avoid writing import caches there.
    sys.dont_write_bytecode = True
    print(json.dumps(run(args.model_dir, args.repeats), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
