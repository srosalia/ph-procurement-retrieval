"""Development diagnostics use the supplied scorer without editing its fixtures."""
import json
import unittest
from unittest.mock import Mock, patch

from diagnostics import development as diag


class DevelopmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scorer = diag.load_supplied_scorer(diag.SCORER)

    def setUp(self):
        a, b, c = [dict(source_id=name, page=1) for name in "abc"]
        self.case = dict(id="test", question_type="test", answerable=True, evidence=[a, b, c],
                         acceptable_evidence_sets=[[a, b], [c]])
        self.pages = [(name, 1) for name in "axybcz"]
        self.unknown = dict(id="unknown", question_type="other", answerable=False,
                            evidence=[], acceptable_evidence_sets=[])

    def test_hit_without_complete_route_and_same_page_number(self):
        row = diag.analyze(self.case, self.pages, self.scorer)
        self.assertEqual((row["outcome"], row["first_hit"], row["first_sufficient"]), ("partial", 1, 4))
        self.assertEqual(row["missing_by_route"], [
            [dict(source_id="b", page=1, rank=4)], [dict(source_id="c", page=1, rank=5)]])
        self.assertEqual(diag.quality([row])["sufficient"]["3"], 0)

    def test_alternative_route_alone_suffices(self):
        row = diag.analyze(self.case, [(name, 1) for name in "cxyab"], self.scorer)
        self.assertEqual(row["first_sufficient"], 1)
        self.assertFalse(row["all_annotated_at_3"])
        self.assertNotIn("missing_by_route", row)

    def test_mrr_cutoff_and_unanswerable_exclusion(self):
        rows = [diag.analyze(self.case, [(name, 1) for name in order], self.scorer)
                for order in ("xabcy", "xyzabc")]
        self.assertEqual(rows[1]["outcome"], "no_hit")
        rows.append(diag.analyze(self.unknown, self.pages, self.scorer))
        summary = diag.quality(rows)
        self.assertEqual(summary["answerable"], 2)
        self.assertEqual(summary["unscored"], 1)
        self.assertEqual(summary["mrr_at_3"], .25)
        self.assertEqual(summary["sufficient"], {"1": 0, "2": 0, "3": 1})
        with self.assertRaises(ValueError):
            diag.quality(rows[-1:])

    def test_missing_annotation_is_not_counted_as_miss(self):
        with self.assertRaisesRegex(ValueError, "Missing annotated"):
            diag.analyze(self.case, self.pages[:3], self.scorer)

    def test_full_ranking_guards(self):
        expected = [dict(source_id="a", page=1, score=1.0)]
        for ranking in [[("a", 1, float("nan"))], [("b", 1, 1)], [("a", 1, 0.2)],
                        [("a", 1, 1), ("a", 1, 1)]]:
            with self.subTest(ranking=ranking), self.assertRaises(ValueError):
                diag.check_ranking(ranking, expected, len(ranking))

    def test_nearest_rank_percentile_and_median(self):
        self.assertEqual(diag.latency(i * 1000000 for i in range(20, 0, -1)),
                         {"count": 20, "median_ms": 10.5, "p95_ms": 19})

    def test_timing_excludes_warmup_includes_unknown_and_rotates(self):
        calls = []
        def make(name):
            def search(question, top_k):
                calls.append((name, question, top_k))
                return [(letter, 1, 1.0) for letter in "abc"]
            return Mock(retrieve=search)
        methods = {n: make(n) for n in "AB"}
        cases = [dict(self.unknown, question="example")]
        expected = {n: {"unknown": [dict(source_id=s, page=1, score=1.0) for s in "abc"]}
                    for n in methods}
        ticks = iter([0, 999, 0, 999, 10, 13, 20, 25])
        samples = diag.measure(methods, cases, expected, 1, clock=ticks.__next__)
        self.assertEqual(samples, {"A": {"unknown": [5]}, "B": {"unknown": [3]}})
        self.assertEqual(calls, [(n, "example", 3) for n in "ABBA"])
        with self.assertRaises(ValueError):
            diag.measure(methods, cases, expected, 0)

    def test_frozen_guard_runs_before_loading_assets(self):
        with patch.object(diag, "verify_inputs", side_effect=ValueError("changed")), \
             patch.object(diag, "build_selected_retrievers") as load, self.assertRaises(ValueError):
            diag.run(None, 1)
        load.assert_not_called()

    def test_accepted_development_prefixes(self):
        diag.verify_inputs()
        cases = {r["id"]: r for r in map(json.loads, diag.DEV.read_text().splitlines())}
        methods = json.loads((diag.ROOT / "dev_results.json").read_text())["methods"]
        for method, counts in {"bm25": [5, 8, 9], "vector": [7, 7, 8], "hybrid": [7, 8, 9]}.items():
            actual = [0, 0, 0]
            for row in methods[method]["per_case"]:
                case = cases[row["id"]]
                pages = [(p["source_id"], p["page"]) for p in row["top_k"]]
                for k in (1, 2, 3):
                    actual[k - 1] += self.scorer.score_case(case, pages[:k])["sufficient"]
            self.assertEqual(actual, counts)
