# Philippine procurement document search

[![CI](https://github.com/srosalia/ph-procurement-retrieval/actions/workflows/ci.yml/badge.svg)](https://github.com/srosalia/ph-procurement-retrieval/actions/workflows/ci.yml)

A procurement analyst checking a bid requirement needs a page they can cite. This tool searches bidding documents and supplemental bulletins, returning ranked pages a reviewer can open and check. It compares keyword, meaning-based, and combined search so a team can see which approach finds usable evidence on its own questions.

## Example from an invitation to bid

**What is the Approved Budget for the Contract (ABC) and funding source for BAC-GDS-2025-004-EPA under Section I (Invitation to Bid), paragraph 1?** Section I, paragraph 1 gives an approved budget of **PHP 2,232,000.00** funded through the **National Expenditure Program FY 2025**. The passage is on PDF page 9, labeled page 8 in print. [Open the bidding document](inputs/corpus/gppb_pbd_bac-gds-2025-004-epa.pdf#page=9)

The three searches used the same question. The diagram shows where the supporting page appeared in each result list.

```mermaid
flowchart TD
    Q["Budget and funding-source question"] --> K["Keyword search: BM25"]
    Q --> V["Meaning-based search: vector"]
    K --> H["Hybrid: combine both ranked lists"]
    V --> H
    K --> KR["Page 9 ranked second"]
    V --> VR["Page 9 outside the top three"]
    H --> HR["Page 9 ranked first"]
```

## How often did the top three pages contain sufficient evidence?

| Search method | Answerable development questions with sufficient evidence |
| --- | ---: |
| Keyword (BM25) | 9 of 10 |
| Vector | 8 of 10 |
| Hybrid (reciprocal rank fusion) | 9 of 10 |

Hybrid moved the budget passage to first place on this question. Across the four PDFs (59 pages), hybrid and keyword search tied on this measure. The benchmark also includes two unanswerable questions, excluded from these counts. [Compare individual questions](dev_comparison_report.md) · [Inspect the raw rankings](dev_results.json)

[See first-page evidence, missed pages and local search times](docs/development-diagnostics.md)

## Review a cited answer offline

[Try local AI generation or replay a recorded example](docs/answer-drafts.md). Each draft links to its supporting PDF pages. If a citation fails validation, the application withholds the draft. Review the evidence before relying on the answer.

[See how the budget lookup recovered two missing answers](docs/budget-recheck.md) · [Original answer evaluation](docs/answer-quality.md)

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

For a separate build with progress and failure diagnostics, see [local tracing](docs/tracing.md).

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

## License

MIT License. See [LICENSE](LICENSE).
