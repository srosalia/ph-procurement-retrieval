"""Focused unit and regression tests for the Philippine procurement retrieval layer."""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np

from retrieval import cli
from retrieval.corpus import load_corpus_pages
from retrieval.evaluator import load_supplied_scorer
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.vector import (
    IndexValidationError,
    VectorRetriever,
    aggregate_chunk_scores,
    sha256_embedding_matrix,
    split_token_ids,
)

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "inputs" / "corpus"
DEV_FILE = ROOT / "inputs" / "development.jsonl"
SCORER_PATH = ROOT / "inputs" / "baseline_bm25.py"
INDEX_DIR = ROOT / "index"
MODEL_CACHE = ROOT / ".model_cache" / "bge-small-en-v1.5"
MODEL_DIR_ARG = MODEL_CACHE if MODEL_CACHE.exists() else None


class TestRetrievalLayer(unittest.TestCase):
    # --- Core tests ---

    def test_physical_page_ids(self):
        pages = load_corpus_pages(CORPUS_DIR)
        self.assertEqual(len(pages), 59)
        by_doc = {}
        for pg in pages:
            by_doc.setdefault(pg.source_id, []).append(pg.page)
        self.assertEqual(by_doc["gppb_pbd_2025_004"], list(range(1, 56)))
        self.assertEqual(by_doc["gppb_sbb1_2025_004"], [1])
        self.assertEqual(by_doc["gppb_sbb2_2025_004"], [1, 2])
        self.assertEqual(by_doc["gppb_sbb1_2025_002"], [1])

    def test_unique_pages_after_chunk_aggregation(self):
        chunks = split_token_ids(list(range(1000)), max_tokens=510, stride=384)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0][0], 0)
        self.assertEqual(len(chunks[0]), 510)
        self.assertEqual(chunks[1][0], 384)

        chunk_meta = [("doc_a", 9), ("doc_a", 9), ("doc_b", 1), ("doc_a", 9)]
        scores = np.array([0.42, 0.88, 0.75, 0.61], dtype=np.float32)
        ranked = aggregate_chunk_scores(chunk_meta, scores)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0][0], "doc_a")
        self.assertEqual(ranked[0][1], 9)
        self.assertAlmostEqual(ranked[0][2], 0.88, places=6)
        self.assertEqual(ranked[1][0], "doc_b")
        self.assertEqual(ranked[1][1], 1)

    def test_deterministic_rrf_fusion_and_tie_breaking(self):
        bm25_rank = [("doc_b", 1, 10.0), ("doc_a", 1, 9.0), ("doc_c", 2, 1.0)]
        vec_rank = [("doc_a", 1, 0.9), ("doc_b", 1, 0.8), ("doc_c", 2, 0.1)]
        fused = reciprocal_rank_fusion(bm25_rank, vec_rank, rrf_k=60, w_bm25=1.0, w_vector=1.0, top_k=2)
        expected_tie = 1.0 / 61.0 + 1.0 / 62.0
        self.assertEqual([(s, p) for s, p, _ in fused], [("doc_a", 1), ("doc_b", 1)])
        self.assertAlmostEqual(fused[0][2], expected_tie, places=12)
        self.assertAlmostEqual(fused[1][2], expected_tie, places=12)

    def test_supplied_scorer_alternative_evidence_set(self):
        scorer = load_supplied_scorer(SCORER_PATH)
        scorer.run_self_test()
        alt_case = {
            "id": "alt-test",
            "answerable": True,
            "evidence": [
                {"source_id": "gppb_pbd_2025_004", "page": 9},
                {"source_id": "gppb_sbb1_2025_004", "page": 1},
                {"source_id": "gppb_sbb2_2025_004", "page": 1},
            ],
            "acceptable_evidence_sets": [
                [{"source_id": "gppb_sbb1_2025_004", "page": 1}],
                [{"source_id": "gppb_sbb2_2025_004", "page": 1}],
            ],
        }
        r_alt = scorer.score_case(alt_case, [("gppb_sbb2_2025_004", 1)])
        self.assertTrue(r_alt["hit"])
        self.assertTrue(r_alt["sufficient"])
        self.assertFalse(r_alt["all_annotated"])
        r_inv = scorer.score_case(alt_case, [("gppb_pbd_2025_004", 9)])
        self.assertTrue(r_inv["hit"])
        self.assertFalse(r_inv["sufficient"])

    # --- Fix 1 regression test: dynamic cutoff reporting ---

    def test_cutoff_reporting_k1_and_k3(self):
        for k, exp_suff in [(1, "5/10"), (3, "9/10")]:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli.main([
                    "evaluate",
                    "--corpus-dir", str(CORPUS_DIR),
                    "--eval-file", str(DEV_FILE),
                    "--scorer", str(SCORER_PATH),
                    "--method", "bm25",
                    "--top-k", str(k),
                ])
            report = json.loads(buf.getvalue())
            m = report["methods"]["bm25"]
            self.assertEqual(m["top_k"], k)
            self.assertIn(f"Hit@{k}", m)
            self.assertIn(f"AllAnnotated@{k}", m)
            self.assertIn(f"Sufficient@{k}", m)
            if k == 1:
                self.assertNotIn("Hit@3", m)
                self.assertNotIn("AllAnnotated@3", m)
                self.assertNotIn("Sufficient@3", m)
            self.assertEqual(m[f"Sufficient@{k}"], exp_suff)

            hit_c = sum(1 for c in m["per_case"] if c["hit"])
            all_c = sum(1 for c in m["per_case"] if c["all_annotated"])
            suf_c = sum(1 for c in m["per_case"] if c["sufficient"])
            self.assertEqual(m[f"Hit@{k}"], f"{hit_c}/10")
            self.assertEqual(m[f"AllAnnotated@{k}"], f"{all_c}/10")
            self.assertEqual(m[f"Sufficient@{k}"], f"{suf_c}/10")
            for c in m["per_case"] + m["unanswerable_top_k"]:
                self.assertEqual(len(c["top_k"]), k)

    # --- Fix 2 + Matrix Checksum regression tests ---

    def _copy_index(self, tmp: Path) -> Path:
        dst = tmp / "index"
        shutil.copytree(INDEX_DIR, dst)
        return dst

    def test_index_validation_accepts_matching_index(self):
        vec = VectorRetriever.load(index_dir=INDEX_DIR, corpus_dir=CORPUS_DIR, model_dir=MODEL_DIR_ARG)
        self.assertEqual(len(vec.chunk_meta), 72)
        meta = json.loads((INDEX_DIR / "vector_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["embeddings_sha256"], sha256_embedding_matrix(vec.embeddings))

    def test_index_validation_rejects_swapped_embedding_rows(self):
        # First verify the source index loads cleanly
        vec = VectorRetriever.load(index_dir=INDEX_DIR, corpus_dir=CORPUS_DIR, model_dir=MODEL_DIR_ARG)
        self.assertEqual(len(vec.chunk_meta), 72)

        with tempfile.TemporaryDirectory() as td:
            idx_dir = self._copy_index(Path(td))
            meta_bytes_before = (idx_dir / "vector_meta.json").read_bytes()
            meta = json.loads(meta_bytes_before.decode("utf-8"))
            self.assertNotEqual(meta["chunk_meta"][0]["page"], meta["chunk_meta"][1]["page"])

            emb = np.load(idx_dir / "vector_index.npz")["embeddings"].copy()
            orig_shape, orig_dtype = emb.shape, emb.dtype
            self.assertFalse(np.array_equal(emb[0], emb[1]))
            emb[[0, 1]] = emb[[1, 0]]
            self.assertEqual(emb.shape, orig_shape)
            self.assertEqual(emb.dtype, orig_dtype)
            np.savez(idx_dir / "vector_index.npz", embeddings=emb)
            # Confirm metadata bytes are completely untouched
            self.assertEqual((idx_dir / "vector_meta.json").read_bytes(), meta_bytes_before)

            with self.assertRaises(IndexValidationError) as ctx:
                VectorRetriever.load(index_dir=idx_dir, corpus_dir=CORPUS_DIR, model_dir=MODEL_DIR_ARG)
            msg = str(ctx.exception)
            self.assertIn("Embedding matrix checksum mismatch", msg)
            self.assertIn("Rebuild the index", msg)

    def test_index_validation_rejects_missing_embedding_checksum(self):
        with tempfile.TemporaryDirectory() as td:
            idx_dir = self._copy_index(Path(td))
            meta_p = idx_dir / "vector_meta.json"
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            del meta["embeddings_sha256"]
            written = json.dumps(meta, indent=2) + "\n"
            meta_p.write_text(written, encoding="utf-8")

            with self.assertRaises(IndexValidationError) as ctx:
                VectorRetriever.load(index_dir=idx_dir, corpus_dir=CORPUS_DIR, model_dir=MODEL_DIR_ARG)
            msg = str(ctx.exception)
            self.assertIn("Missing embedding matrix checksum", msg)
            self.assertIn("Rebuild the index", msg)
            # Must not silently mutate or recreate the missing checksum on load
            self.assertEqual(meta_p.read_text(encoding="utf-8"), written)

    def test_index_validation_rejects_changed_pdf_same_filename(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            idx_dir = self._copy_index(tmp)
            fake_corpus = tmp / "corpus"
            shutil.copytree(CORPUS_DIR, fake_corpus)
            target_pdf = fake_corpus / "gppb_sbb1_2024-01.pdf"
            target_pdf.write_bytes(target_pdf.read_bytes() + b"\n% modified\n")
            with self.assertRaises(IndexValidationError) as ctx:
                VectorRetriever.load(index_dir=idx_dir, corpus_dir=fake_corpus, model_dir=MODEL_DIR_ARG)
            msg = str(ctx.exception)
            self.assertIn("Corpus PDF mismatch", msg)
            self.assertIn("Rebuild the index", msg)

    def test_index_validation_rejects_model_or_tokenizer_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            idx_dir = self._copy_index(tmp)
            meta_p = idx_dir / "vector_meta.json"
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            meta["tokenizer_sha256"] = "0" * 64
            meta_p.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(IndexValidationError) as ctx:
                VectorRetriever.load(index_dir=idx_dir, corpus_dir=CORPUS_DIR, model_dir=MODEL_DIR_ARG)
            msg = str(ctx.exception)
            self.assertIn("Tokenizer SHA-256 mismatch", msg)
            self.assertIn("Rebuild the index", msg)

            meta = json.loads((INDEX_DIR / "vector_meta.json").read_text(encoding="utf-8"))
            meta["model_sha256"] = "f" * 64
            meta_p.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(IndexValidationError) as ctx2:
                VectorRetriever.load(index_dir=idx_dir, corpus_dir=CORPUS_DIR, model_dir=MODEL_DIR_ARG)
            self.assertIn("Model binary SHA-256 mismatch", str(ctx2.exception))
            self.assertIn("Rebuild the index", str(ctx2.exception))

    def test_index_validation_rejects_embedding_row_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            idx_dir = self._copy_index(tmp)
            emb = np.load(idx_dir / "vector_index.npz")["embeddings"]
            np.savez(idx_dir / "vector_index.npz", embeddings=emb[:-1])
            with self.assertRaises(IndexValidationError) as ctx:
                VectorRetriever.load(index_dir=idx_dir, corpus_dir=CORPUS_DIR, model_dir=MODEL_DIR_ARG)
            msg = str(ctx.exception)
            self.assertIn("Embedding row count mismatch", msg)
            self.assertIn("Rebuild the index", msg)

    def test_index_validation_rejects_changed_chunk_page_assignment_same_row_count(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            idx_dir = self._copy_index(tmp)
            meta_p = idx_dir / "vector_meta.json"
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            meta["chunk_meta"][0]["page"] = 2
            meta_p.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(IndexValidationError) as ctx:
                VectorRetriever.load(index_dir=idx_dir, corpus_dir=CORPUS_DIR, model_dir=MODEL_DIR_ARG)
            msg = str(ctx.exception)
            self.assertIn("Chunk-to-page metadata mismatch", msg)
            self.assertIn("Rebuild the index", msg)

    def test_index_validation_rejects_legacy_index(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            idx_dir = self._copy_index(tmp)
            legacy_meta = {
                "model_id": "BAAI/bge-small-en-v1.5",
                "indexed_pages": 59,
                "indexed_chunks": 72,
                "chunk_meta": [["gppb_pbd_2025_004", 1]] * 72,
            }
            (idx_dir / "vector_meta.json").write_text(json.dumps(legacy_meta), encoding="utf-8")
            with self.assertRaises(IndexValidationError) as ctx:
                VectorRetriever.load(index_dir=idx_dir, corpus_dir=CORPUS_DIR, model_dir=MODEL_DIR_ARG)
            msg = str(ctx.exception)
            self.assertIn("Legacy or incomplete vector index", msg)
            self.assertIn("Rebuild the index", msg)

    # --- Fix 3 regression test: BM25-only CLI independence ---

    def test_bm25_only_cli_independent_of_vector_assets(self):
        def _forbid_vector(*args, **kwargs):
            raise AssertionError("Vector loading or model download must not be attempted for --method bm25")

        with mock.patch.object(cli, "_load_vector_module", side_effect=_forbid_vector):
            buf_ret = io.StringIO()
            with contextlib.redirect_stdout(buf_ret):
                cli.main([
                    "retrieve",
                    "--corpus-dir", str(CORPUS_DIR),
                    "--method", "bm25",
                    "--top-k", "3",
                    "--query", "What is the minimum peso amount for a surety bond bid security?",
                ])
            ret_out = json.loads(buf_ret.getvalue())
            self.assertEqual(list(ret_out["results"].keys()), ["bm25"])
            self.assertEqual(len(ret_out["results"]["bm25"]), 3)
            self.assertEqual(ret_out["results"]["bm25"][0]["source_id"], "gppb_pbd_2025_004")
            self.assertEqual(ret_out["results"]["bm25"][0]["page"], 21)

            buf_eval = io.StringIO()
            with contextlib.redirect_stdout(buf_eval):
                cli.main([
                    "evaluate",
                    "--corpus-dir", str(CORPUS_DIR),
                    "--eval-file", str(DEV_FILE),
                    "--scorer", str(SCORER_PATH),
                    "--method", "bm25",
                    "--top-k", "3",
                ])
            eval_out = json.loads(buf_eval.getvalue())
            self.assertEqual(list(eval_out["config"].keys()), ["bm25"])
            self.assertEqual(list(eval_out["methods"].keys()), ["bm25"])
            self.assertEqual(eval_out["methods"]["bm25"]["Hit@3"], "9/10")
            self.assertEqual(eval_out["methods"]["bm25"]["AllAnnotated@3"], "7/10")
            self.assertEqual(eval_out["methods"]["bm25"]["Sufficient@3"], "9/10")

    # --- Fix 4 lightweight report consistency check ---

    def test_report_dev01_consistency(self):
        results_path = ROOT / "dev_results.json"
        report_path = ROOT / "dev_comparison_report.md"
        self.assertTrue(results_path.exists() and report_path.exists())
        results = json.loads(results_path.read_text(encoding="utf-8"))
        report_md = report_path.read_text(encoding="utf-8")

        hyb_dev01 = [c for c in results["methods"]["hybrid"]["per_case"] if c["id"] == "dev-01"][0]
        top1 = hyb_dev01["top_k"][0]
        expected_page = f"{top1['source_id']}:{top1['page']}"
        expected_score = f"{top1['score']:.6f}"

        self.assertEqual(expected_page, "gppb_pbd_2025_004:9")
        self.assertEqual(expected_score, "0.031754")
        self.assertIn(expected_page, report_md)
        self.assertIn(expected_score, report_md)
        self.assertIn("rank #1", report_md)
        self.assertIn("BAC-GDS-2025-002-EPA", report_md)
        self.assertNotIn("0.031502", report_md)
        self.assertNotIn("National Expenditure Program", report_md)


if __name__ == "__main__":
    unittest.main()
