# Development Retrieval Comparison Report — `ph-procurement-retrieval`

## 1. Input Verification, Runtime Environment, and Commands

- **Frozen inputs preserved byte-for-byte:** `inputs/development.jsonl` SHA-256 `9c9db6b192ae4cfeebefdcec7f51304b7a8d1cfd75a9aeb889b6b2015f1239a3` (12 questions: 10 answerable, 2 unanswerable), `inputs/baseline_bm25.py` SHA-256 `ce7fb4828c82afb0643e7d5ff1107001b382d31d4022cc3bebeaa46641cacb21`, and all four corpus PDFs (59 physical pages).
- **Runtime versions:** Python `3.11.2`, `pypdf==6.21.4`, `numpy==2.1.3`, `onnxruntime==1.31.1` (`CPUExecutionProvider`), `tokenizers==0.23.3`, `huggingface-hub==2.4.0`.
- **Frozen retrieval settings:**
  - **BM25:** Okapi BM25 (`k1=1.5`, `b=0.75`, tokenizer `[a-z0-9]+`, tie-break `(-score, source_id, page)`).
  - **Vector:** `BAAI/bge-small-en-v1.5` (pinned revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, `onnx/model.onnx`), query prefix `"Represent this sentence for searching relevant passages: "`, CLS pooling, L2 normalization, exact cosine similarity, sliding-window token chunking (`max_content_tokens=510`, `stride=384`, 7 split pages → 72 total chunks), `max` chunk-score page aggregation, with full provenance and row-order-sensitive embedding matrix SHA-256 validation on load.
  - **Hybrid:** Equal-weight Reciprocal Rank Fusion (`w_bm25=1.0`, `w_vector=1.0`, `rrf_k=60`, 1-based ranks) over the full 59-page rankings before `top_k=3`, with deterministic tie-breaking `(-rrf_score, source_id, page)`.

### Commands Run

```bash
python3 inputs/baseline_bm25.py --self-test
python3 -m retrieval.cli index --corpus-dir inputs/corpus --index-dir index --model-dir .model_cache/bge-small-en-v1.5
python3 -m retrieval.cli evaluate --corpus-dir inputs/corpus --index-dir index --eval-file inputs/development.jsonl --scorer inputs/baseline_bm25.py --model-dir .model_cache/bge-small-en-v1.5 --method all --top-k 3 --output dev_results.json
python3 -m unittest discover -s tests -v
```

## 2. Three-Method Comparison on Frozen Development Split (`top_k = 3`)

| Method | Indexed Pages | Answerable Cases | `Hit@3` | `AllAnnotated@3` | `Sufficient@3` *(Primary)* | Unanswerable Cases *(Outside Denominators)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25** (`k1=1.5, b=0.75`) | 59 | 10 | **9/10** | **7/10** | **9/10** | 2 |
| **Vector** (`bge-small-en-v1.5` ONNX) | 59 (72 chunks) | 10 | **8/10** | **5/10** | **8/10** | 2 |
| **Hybrid** (RRF `k=60`, equal weights) | 59 | 10 | **9/10** | **6/10** | **9/10** | 2 |

- **Ranking reproducibility vs. accepted submission:** Comparing all **36 ordered top-3 `(source_id, page)` rankings** (3 methods × 12 questions, including `dev-11` and `dev-12`) and the entire `dev_results.json` file against the accepted submission yielded **byte-identical `dev_results.json`** and **36/36 exact matches (0 differences)**.
- **Test counts:** Supplied scorer self-test passed; **`15 passed, 0 failed, 0 skipped`** in `tests/test_retrieval.py` (including BM25 `Sufficient@1 = 5/10`, `Sufficient@3 = 9/10`, swapped-row matrix checksum rejection, and missing-checksum rejection).

## 3. Per-Question Gains and Losses Relative to BM25 (`Sufficient@3`)

| Method vs. BM25 | `Sufficient@3` Gains | `Sufficient@3` Losses | Page Entering / Leaving Top 3 |
| :--- | :--- | :--- | :--- |
| **Vector vs. BM25** | None (`0`) | **`dev-01`** (`True` → `False`) | **`gppb_pbd_2025_004:9` left top 3**; top-3 became `gppb_pbd_2025_004:10`, `gppb_sbb1_2025_004:1`, and `gppb_sbb1_2025_002:1`. |
| **Hybrid vs. BM25** | None (`0`) | None (`0`) | No `Sufficient@3` change. On `AllAnnotated@3`, `dev-08` dropped `gppb_sbb2_2025_004:1` for `gppb_sbb1_2025_002:1` at rank 3 while keeping `Sufficient@3 = True` via `gppb_sbb1_2025_004:1`. |

## 4. Instructive Ranking Difference (`dev-01`)

- **Question (`dev-01`):** *"What is the Approved Budget for the Contract (ABC) and funding source for BAC-GDS-2025-004-EPA under Section I (Invitation to Bid), paragraph 1?"*
- **Observed rankings from `dev_results.json`:**
  - **BM25:** ranked `gppb_pbd_2025_004:13` #1 (`26.398052`), **`gppb_pbd_2025_004:9` #2 (`21.62828`)**, and `gppb_pbd_2025_004:17` #3 (`20.476418`). Actual query terms matched on `gppb_pbd_2025_004:9` include `"abc"`, `"2025"`, `"epa"`, `"bac"`, `"gds"`, `"004"`, `"invitation"`, and `"bid"`.
  - **Vector:** ranked `gppb_pbd_2025_004:10` #1 (`0.757632`), `gppb_sbb1_2025_004:1` #2 (`0.733643`), and `gppb_sbb1_2025_002:1` #3 (`0.728293`), pushing `gppb_pbd_2025_004:9` outside the top 3. *Hypothesis:* dense cosine similarity may favor `p.10` (which explicitly prints `"funding sources"` in paragraph 10), the short 1-page skilled-workers bulletin (`gppb_sbb1_2025_004:1`, which prints the unbroken project ID `BAC-GDS-2025-004-EPA`), and the short 1-page catering bulletin (`gppb_sbb1_2025_002:1`, which carries the similar but different identifier `BAC-GDS-2025-002-EPA`), whereas `p.9` extracts with an internal space `"BAC -GDS-2025-004-EPA"` inside a 645-token multi-paragraph page.
  - **Hybrid (RRF):** ranked **`gppb_pbd_2025_004:9` at rank #1 with an RRF score of `0.031754`**, ahead of `gppb_sbb1_2025_004:1` (`0.031514`) and `gppb_pbd_2025_004:13` (`0.031319`), recovering `Sufficient@3 = True`.

## 5. Unanswerable Development Questions (Counted Separately)

| Case ID | BM25 Top-3 (`source_id:page`) | Vector Top-3 (`source_id:page`) | Hybrid Top-3 (`source_id:page`) |
| :--- | :--- | :--- | :--- |
| `dev-11` *(winner & awarded price for `BAC-GDS-2025-004-EPA`)* | `gppb_pbd_2025_004:1`, `p.9`, `gppb_sbb1_2025_004:1` | `gppb_pbd_2025_004:1`, `gppb_sbb2_2025_004:1`, `gppb_sbb1_2025_004:1` | `gppb_pbd_2025_004:1`, `p.9`, `gppb_sbb2_2025_004:1` |
| `dev-12` *(ABC for `BAC-GDS-2025-002-EPA`)* | `gppb_sbb1_2025_002:1`, `gppb_pbd_2025_004:5`, `p.9` | `gppb_sbb1_2025_002:1`, `gppb_sbb2_2025_004:1`, `gppb_pbd_2025_004:1` | `gppb_sbb1_2025_002:1`, `gppb_pbd_2025_004:1`, `gppb_sbb2_2025_004:1` |
