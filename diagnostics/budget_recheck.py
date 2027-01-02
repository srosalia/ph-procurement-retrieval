"""Compare the original and recovered drafts with the same offline scoring code."""
import argparse
import json
from pathlib import Path

from answers import pipeline
from diagnostics.answer_quality import RUBRIC, assess, delivered, run as baseline, summarize
from diagnostics.development import ROOT, verify_inputs
from retrieval.cli import build_selected_retrievers
from retrieval.corpus import load_corpus_pages


def run(model_dir):
    original = baseline(model_dir)
    if original != json.loads((ROOT / "docs/answer-quality.json").read_text()):
        raise ValueError("Original replay no longer matches the reference report")
    corpus = ROOT / "inputs/corpus"
    pages = load_corpus_pages(corpus)
    hybrid = build_selected_retrievers("hybrid", corpus, ROOT / "index", model_dir)[1]["hybrid"]
    rules = json.loads(RUBRIC.read_text())
    cases = {}
    for name, rule in rules.items():
        path = ROOT / "answers/examples" / (name + ".json")
        request = pipeline.context(json.loads(path.read_text())["question"], hybrid, pages)
        result, evidence = pipeline.answer(request, pages, replay=path)
        if result.get("method") == "invitation_lookup":
            # Check the returned context against a fresh projection of the corpus.
            selected, = evidence["passages"]
            source, = [p for p in pages if (p.source_id, p.page) == (selected["source_id"], selected["page"])]
            if selected["text"] != pipeline.normalize(source.text):
                raise ValueError("Recovered context differs from the original PDF page")
        score = assess(rule, evidence, delivered(result), result.get("reason") == "model_abstained")
        cases[name] = dict(before=original["cases"][name]["released"]["outcome"],
                           initial_pages=[(p["source_id"], p["page"]) for p in request["passages"]],
                           result=result, after=score)
    verify_inputs()
    return dict(scope="development_replay_with_invitation_lookup", cases=cases,
                before=original["summary"]["released"],
                after=summarize([c["after"] for c in cases.values()]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().model_dir), indent=2, ensure_ascii=False))
