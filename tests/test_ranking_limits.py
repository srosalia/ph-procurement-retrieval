"""Retrieval bounds on both commands and on a synthetic page collection."""
import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from retrieval import cli
from retrieval.bm25 import BM25Retriever
from retrieval.corpus import PageRecord
from retrieval.evaluator import evaluate_retriever
from retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from retrieval.vector import VectorRetriever


class QueryEncoder:
    def __init__(self):
        self.queries = []

    def encode_query(self, query):
        self.queries.append(query)
        return np.array([1.0, 0.0])


class RankingLimitTests(unittest.TestCase):
    def test_evaluation_requires_a_positive_integer_before_loading_the_scorer(self):
        for limit in (0, -1, None, True, 1.5):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "top_k"):
                evaluate_retriever("bm25", None, Path("missing"), Path("missing.py"), 4, top_k=limit)

    def test_commands_reject_invalid_limits_before_reading_a_corpus(self):
        with TemporaryDirectory() as root:
            missing = str(Path(root) / "missing")
            for command, extra in (("retrieve", ["--query", "bid"]), ("evaluate", ["--eval-file", missing])):
                for flag, value in (("--top-k", "0"), ("--top-k", "-1"),
                                    ("--rrf-k", "-1"), ("--rrf-k", str(10**309))):
                    with self.subTest(command=command, flag=flag, value=value):
                        error = io.StringIO()
                        with redirect_stderr(error), self.assertRaises(SystemExit) as caught:
                            cli.main([command, "--corpus-dir", missing, *extra, flag, value])
                        self.assertEqual(caught.exception.code, 2)
                        self.assertIn("usage:", error.getvalue())
                        self.assertIn(flag, error.getvalue())

    def test_invalid_page_limits_never_slice_or_encode_queries(self):
        pages = [PageRecord("doc", i, word) for i, word in enumerate(("bid", "award", "fee", "date"), 1)]
        bm25 = BM25Retriever(pages)
        encoder = QueryEncoder()
        vector = VectorRetriever(encoder, [("doc", i) for i in range(1, 5)],
                                 np.array([[1, 0], [0, 1], [-1, 0], [0, -1]]))
        hybrid = HybridRetriever(bm25, vector)
        for limit in (-1, 0, True, 1.5):
            for retriever in (bm25, vector, hybrid):
                with self.subTest(limit=limit, method=type(retriever).__name__):
                    with self.assertRaisesRegex(ValueError, "top_k"):
                        retriever.retrieve("bid", top_k=limit)
            with self.subTest(limit=limit, method="fusion"):
                with self.assertRaisesRegex(ValueError, "top_k"):
                    reciprocal_rank_fusion([], [], top_k=limit)
        self.assertEqual(encoder.queries, [])
        for retriever in (bm25, vector, hybrid):
            self.assertEqual(len(retriever.retrieve("bid")), 4)
            self.assertEqual(retriever.retrieve("bid", top_k=1)[0][:2], ("doc", 1))

    def test_fusion_constant_checked_before_loading_or_ranking(self):
        rank = [("doc", 1, 0.5)]
        retriever = BM25Retriever([PageRecord("doc", 1, "bid")])
        for invalid in (-1, True, 0.5, 10**309):
            with self.subTest(rrf_k=invalid):
                with self.assertRaisesRegex(ValueError, "rrf_k"):
                    reciprocal_rank_fusion(rank, rank, rrf_k=invalid)
                with self.assertRaisesRegex(ValueError, "rrf_k"):
                    HybridRetriever(retriever, retriever, rrf_k=invalid)
                with self.assertRaisesRegex(ValueError, "rrf_k"):
                    cli.build_selected_retrievers("hybrid", Path("missing"), None, None, rrf_k=invalid)
        self.assertEqual(reciprocal_rank_fusion(rank, rank, rrf_k=0), [("doc", 1, 2.0)])
