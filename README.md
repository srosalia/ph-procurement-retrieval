# `ph-procurement-retrieval` — Philippine Public-Procurement Retrieval Layer

Retrieval and evaluation layer comparing **BM25**, **local Vector search (`BAAI/bge-small-en-v1.5` ONNX)**, and **Hybrid Reciprocal Rank Fusion (RRF)** on Philippine public-procurement PDFs.

## Development results

Across ten answerable development questions, the top three pages contained sufficient evidence for nine questions with BM25, eight with vector search, and nine with hybrid search. Two additional questions were unanswerable and are outside those counts. See the [comparison report](dev_comparison_report.md) for a worked example and the [raw rankings](dev_results.json) for individual queries.

## Directory Layout

- [inputs/](inputs/) — Frozen benchmark inputs (`corpus/` with 4 official GPPB-TSO PDFs / 59 physical pages, `development.jsonl`, and unmodified `baseline_bm25.py`).
- [retrieval/](retrieval/) — Modular retrievers (`corpus.py`, `bm25.py`, `vector.py`, `hybrid.py`), dynamic-cutoff scorer wrapper (`evaluator.py`), and CLI (`cli.py`).
- [tests/test_retrieval.py](tests/test_retrieval.py) — Unit and regression tests (physical page IDs, chunk aggregation, deterministic RRF, alternative evidence set scoring, cutoff reporting at `k=1`/`k=3`, strict vector index provenance validation, BM25-only CLI independence, and report consistency).
- [index/](index/) — Rebuilt, provenance-validated local vector index (`vector_index.npz` + `vector_meta.json`, schema v2, 59 pages / 72 chunks) ready for immediate evaluation without rebuilding.
- [dev_results.json](dev_results.json) — Full machine-readable development evaluation output across all 12 questions and all 3 methods.
- [dev_comparison_report.md](dev_comparison_report.md) — Three-method comparison report, per-question diffs, runtime versions, and test/ranking verification.

## 1. Install Dependencies

Tested on **Python 3.11.2** (CPU-only, no API key required):

```bash
pip install -r requirements.txt
```

## 2. Build (or Rebuild) the Validated Local Vector Index

The `BAAI/bge-small-en-v1.5` ONNX model (`revision: 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`) is downloaded automatically from Hugging Face on first run (or pass `--model-dir <local_path>` if pre-cached). Every saved index records corpus PDF SHA-256 hashes, model/tokenizer SHA-256 fingerprints, embedding/chunking config, and per-chunk token hashes, and is strictly validated on load.

```bash
python3 -m retrieval.cli index \
  --corpus-dir inputs/corpus \
  --index-dir index
```

## 3. BM25-Only Retrieval and Evaluation (No Vector Index or Model Required)

BM25-only commands dispatch before loading any vector assets or model files:

```bash
# Arbitrary question retrieval (BM25 only, no --index-dir needed)
python3 -m retrieval.cli retrieve \
  --corpus-dir inputs/corpus \
  --method bm25 \
  --top-k 3 \
  --query "What is the minimum peso amount for a surety bond bid security?"

# Development evaluation (BM25 only, no --index-dir needed)
python3 -m retrieval.cli evaluate \
  --corpus-dir inputs/corpus \
  --eval-file inputs/development.jsonl \
  --scorer inputs/baseline_bm25.py \
  --method bm25 \
  --top-k 3
```

## 4. Evaluate All Three Methods on Development or Holdout (Without Rebuilding the Index)

```bash
# Development split (all 3 methods)
python3 -m retrieval.cli evaluate \
  --corpus-dir inputs/corpus \
  --index-dir index \
  --eval-file inputs/development.jsonl \
  --scorer inputs/baseline_bm25.py \
  --method all \
  --top-k 3 \
  --output dev_results.json

# Holdout split (independent reviewer — no code changes or index rebuild needed)
python3 -m retrieval.cli evaluate \
  --corpus-dir inputs/corpus \
  --index-dir index \
  --eval-file /path/to/holdout.jsonl \
  --scorer inputs/baseline_bm25.py \
  --method all \
  --top-k 3 \
  --output holdout_results.json
```

## 5. Run Supplied Scorer Self-Test and All Unit/Regression Tests

```bash
python3 inputs/baseline_bm25.py --self-test
python3 -m unittest discover -s tests -v
```
