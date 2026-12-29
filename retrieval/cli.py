#!/usr/bin/env python3
"""CLI for indexing, querying, and evaluating BM25, Vector, and Hybrid RRF retrievers.

BM25-only commands (`retrieve --method bm25`, `evaluate --method bm25`) never import or load
vector assets, index directories, or model downloads.
"""
import argparse
import json
import sys
from pathlib import Path
import pypdf

from .bm25 import BM25Retriever
from .corpus import load_corpus_pages
from .evaluator import evaluate_retriever
from .hybrid import HybridRetriever
from .limits import validate_rrf_k, validate_top_k


def _load_vector_module():
    from . import vector as vector_mod
    return vector_mod


def build_selected_retrievers(
    method: str,
    corpus_dir: Path,
    index_dir: Path | None,
    model_dir: Path | None,
    k1: float = 1.5,
    b: float = 0.75,
    rrf_k: int = 60,
    trace=None,
):
    """Dispatch on selected method before initializing any vector or model assets."""
    validate_rrf_k(rrf_k)
    pages = load_corpus_pages(corpus_dir, trace=trace)
    n_pages = len(pages)
    if trace:
        trace.emit("extracted", pages=n_pages)

    if method == "bm25":
        return n_pages, {"bm25": BM25Retriever(pages, k1=k1, b=b)}, None

    if index_dir is None:
        raise ValueError(f"--index-dir is required for --method {method}")

    if trace:
        trace.emit("load_and_validate_index")
    vector_mod = _load_vector_module()
    vector_ret = vector_mod.VectorRetriever.load(
        index_dir=index_dir,
        corpus_dir=corpus_dir,
        pages=pages,
        model_dir=model_dir,
    )
    meta = json.loads((index_dir / "vector_meta.json").read_text(encoding="utf-8"))

    if trace:
        trace.context.update(model_sha256=vector_ret.embedder.model_sha256,
                             tokenizer_sha256=vector_ret.embedder.tokenizer_sha256,
                             model_revision=vector_mod.MODEL_REVISION)
        trace.emit("validated", chunks=meta["indexed_chunks"])
    if method == "vector":
        return n_pages, {"vector": vector_ret}, meta

    bm25_ret = BM25Retriever(pages, k1=k1, b=b)
    hybrid_ret = HybridRetriever(bm25_ret, vector_ret, rrf_k=rrf_k, w_bm25=1.0, w_vector=1.0)
    if method == "hybrid":
        return n_pages, {"hybrid": hybrid_ret}, meta
    return n_pages, {"bm25": bm25_ret, "vector": vector_ret, "hybrid": hybrid_ret}, meta


def cmd_index(args):
    vector_mod = _load_vector_module()
    pages = load_corpus_pages(args.corpus_dir)
    vec = vector_mod.VectorRetriever.build_and_save(
        corpus_dir=args.corpus_dir,
        index_dir=args.index_dir,
        pages=pages,
        model_dir=args.model_dir,
    )
    meta = json.loads((args.index_dir / "vector_meta.json").read_text(encoding="utf-8"))
    print(json.dumps({
        "status": "indexed",
        "schema_version": meta["schema_version"],
        "index_dir": str(args.index_dir),
        "indexed_pages": len(pages),
        "indexed_chunks": len(vec.chunk_meta),
        "split_pages_count": meta["split_pages_count"],
        "model_id": meta["model_id"],
        "model_revision": meta["model_revision"],
        "model_sha256": meta["model_sha256"],
        "tokenizer_sha256": meta["tokenizer_sha256"],
    }, indent=2))


def cmd_retrieve(args):
    if not args.trace_file:
        return _retrieve(args)
    from .tracing import Trace, export
    trace = Trace("retrieve", {"method": args.method, "top_k": args.top_k, "rrf_k": args.rrf_k})
    try:
        trace.inputs(args.corpus_dir)
        _retrieve(args, trace)
        trace.emit("ready")
    except (Exception, KeyboardInterrupt) as exc:
        trace.failure(exc)
        raise
    finally:
        export(trace.events, args.trace_file, args.corpus_dir, args.index_dir, args.model_dir)


def _retrieve(args, trace=None):
    n_pages, retrievers, _ = build_selected_retrievers(
        method=args.method,
        corpus_dir=args.corpus_dir,
        index_dir=args.index_dir,
        model_dir=args.model_dir,
        rrf_k=args.rrf_k,
        trace=trace,
    )
    out = {"query": args.query, "indexed_pages": n_pages, "top_k": args.top_k, "results": {}}
    for m, ret in retrievers.items():
        if trace:
            trace.emit("search", method=m)
        ranked = ret.retrieve(args.query, top_k=args.top_k)
        if trace:
            trace.emit("ranked", method=m, hits=len(ranked))
        out["results"][m] = [{"source_id": sid, "page": pg, "score": round(sc, 6)} for sid, pg, sc in ranked]
    print(json.dumps(out, indent=2))


def cmd_evaluate(args):
    n_pages, retrievers, meta = build_selected_retrievers(
        method=args.method,
        corpus_dir=args.corpus_dir,
        index_dir=args.index_dir,
        model_dir=args.model_dir,
        rrf_k=args.rrf_k,
    )

    env = {
        "python": sys.version.split()[0],
        "pypdf": pypdf.__version__,
    }
    config = {}
    if args.method in ("bm25", "hybrid", "all"):
        config["bm25"] = {"k1": 1.5, "b": 0.75, "tokenizer": "[a-z0-9]+"}

    if args.method in ("vector", "hybrid", "all"):
        import huggingface_hub
        import numpy as np
        import onnxruntime as ort
        import tokenizers

        env.update({
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
            "tokenizers": tokenizers.__version__,
            "huggingface_hub": huggingface_hub.__version__,
        })
        config["vector"] = {
            "model_id": meta["model_id"],
            "model_revision": meta["model_revision"],
            "model_sha256": meta["model_sha256"],
            "tokenizer_sha256": meta["tokenizer_sha256"],
            "query_prefix": meta["query_prefix"],
            "pooling": meta["pooling"],
            "normalization": meta["normalization"],
            "similarity": meta["similarity"],
            "max_seq_length": meta["max_seq_length"],
            "max_content_tokens": meta["max_content_tokens"],
            "chunk_stride": meta["chunk_stride"],
            "page_aggregation": meta["page_aggregation"],
            "indexed_chunks": meta["indexed_chunks"],
            "split_pages_count": meta["split_pages_count"],
        }

    if args.method in ("hybrid", "all"):
        config["hybrid"] = {
            "method": "rrf",
            "rrf_k": args.rrf_k,
            "weights": {"bm25": 1.0, "vector": 1.0},
            "rank_base": 1,
        }

    report = {
        "eval_file": str(args.eval_file.name),
        "indexed_pages": n_pages,
        "top_k": args.top_k,
        "environment": env,
        "config": config,
        "methods": {},
    }
    for m, ret in retrievers.items():
        report["methods"][m] = evaluate_retriever(
            method_name=m,
            retriever=ret,
            eval_file=args.eval_file,
            scorer_path=args.scorer,
            indexed_pages=n_pages,
            top_k=args.top_k,
        )

    output_json = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(output_json + "\n", encoding="utf-8")
    print(output_json)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Philippine Public-Procurement Retrieval Layer CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Build and save the local vector index from corpus PDFs")
    p_idx.add_argument("--corpus-dir", type=Path, required=True)
    p_idx.add_argument("--index-dir", type=Path, required=True)
    p_idx.add_argument("--model-dir", type=Path, default=None)
    p_idx.set_defaults(func=cmd_index)

    p_ret = sub.add_parser("retrieve", help="Retrieve top-k pages for an arbitrary question")
    p_ret.add_argument("--corpus-dir", type=Path, required=True)
    p_ret.add_argument("--index-dir", type=Path, default=None)
    p_ret.add_argument("--model-dir", type=Path, default=None)
    p_ret.add_argument("--method", choices=["bm25", "vector", "hybrid", "all"], default="all")
    p_ret.add_argument("--query", type=str, required=True)
    p_ret.add_argument("--top-k", type=int, default=3)
    p_ret.add_argument("--rrf-k", type=int, default=60)
    p_ret.add_argument("--trace-file", type=Path, help="Export redacted events to a new JSONL file")
    p_ret.set_defaults(func=cmd_retrieve)

    p_eval = sub.add_parser("evaluate", help="Evaluate methods on any supplied JSONL file without rebuilding the index")
    p_eval.add_argument("--corpus-dir", type=Path, required=True)
    p_eval.add_argument("--index-dir", type=Path, default=None)
    p_eval.add_argument("--eval-file", type=Path, required=True)
    p_eval.add_argument("--scorer", type=Path, default=Path("inputs/baseline_bm25.py"))
    p_eval.add_argument("--model-dir", type=Path, default=None)
    p_eval.add_argument("--method", choices=["bm25", "vector", "hybrid", "all"], default="all")
    p_eval.add_argument("--top-k", type=int, default=3)
    p_eval.add_argument("--rrf-k", type=int, default=60)
    p_eval.add_argument("--output", type=Path, default=None)
    p_eval.set_defaults(func=cmd_evaluate)

    job = sub.add_parser("index-job", help="Build a traced index in a fresh directory")
    resume = sub.add_parser("index-resume", help="Resume a stopped job using verified batches")
    job.add_argument("--work-dir", type=Path, required=True)
    resume.add_argument("--job-dir", type=Path, required=True)
    for parser in (job, resume):
        parser.add_argument("--corpus-dir", type=Path, required=True)
        parser.add_argument("--model-dir", type=Path, required=True)
    status = sub.add_parser("job-status", help="Inspect a local indexing timeline")
    status.add_argument("--job-dir", type=Path, required=True)
    for parser in (job, resume, status):
        parser.add_argument("--trace-file", type=Path, help="Export to a new JSONL file")
    args = ap.parse_args(argv)
    if args.command in ("index-job", "index-resume", "job-status"):
        from . import tracing
        return tracing.index_job(args) if args.command != "job-status" else tracing.status(args)
    if args.command in ("retrieve", "evaluate"):
        command = p_ret if args.command == "retrieve" else p_eval
        try:
            validate_top_k(args.top_k, allow_full=False)
            validate_rrf_k(args.rrf_k)
        except ValueError as exc:
            command.error(str(exc).replace("top_k", "--top-k").replace("rrf_k", "--rrf-k"))
    args.func(args)


if __name__ == "__main__":
    main()
