"""Independent scoring checks. All mutations are in memory."""
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from diagnostics import answer_quality as aq


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.rule = json.loads(aq.RUBRIC.read_text())["conference"]
        sid = "gppb_sbb1_2025_004"
        self.quote = "the Pre-Bid Conference is moved from 23 October, 11:00 AM to 29 October 2024, 9:00 AM."
        self.cite = {"id": 1, "source_id": sid, "page": 1, "quote": self.quote,
                     "document": "inputs/corpus/gppb_sbb1_2024-01.pdf#page=1"}
        self.req = {"question": self.rule["question"],
                    "passages": [dict(source_id=sid, page=1, text=self.quote)]}
        self.text = "The Pre-Bid Conference is moved from 23 October, 11:00 AM to 29 October 2024, 9:00 AM."

    def score(self, **overrides):
        return aq.assess(self.rule, self.req, [(self.text, dict(self.cite, **overrides))])

    def test_all_facts_and_citations_required(self):
        row = self.score()
        self.assertEqual(row["outcome"], "supported_answer")
        self.assertEqual(row["supported"], ["date", "time"])

    def test_true_quote_does_not_validate_wrong_or_reversed_answer(self):
        for text in (self.text.replace("9:00", "8:00"), "The conference was not moved.",
                     self.text + " A supplier won the bid."):
            row = aq.assess(self.rule, self.req, [(text, self.cite)])
            self.assertEqual(row["outcome"], "needs_review")
            self.assertTrue(row["claims"][0]["quote_located"])
            self.assertFalse(row["claims"][0]["citation_supported"])
            self.assertFalse(row["complete"])

    def test_partial_and_duplicate_do_not_complete_answer(self):
        claim = "The pre-bid conference was moved to 29 October 2024."
        row = aq.assess(self.rule, self.req, [(claim, self.cite), (claim, dict(self.cite, id=2))])
        self.assertEqual(row["missing"], ["time"])
        self.assertEqual(row["outcome"], "partial_answer")
        self.assertEqual(aq.summarize([row])["covered_facts"], 1)

    def test_two_claims_can_supply_complementary_facts(self):
        row = aq.assess(self.rule, self.req, [
            ("The pre-bid conference was moved to 29 October 2024.", self.cite),
            ("The revised time is 9:00 AM.", dict(self.cite, id=2))])
        self.assertTrue(row["fully_supported"])

    def test_wrong_document_page_link_marker_and_quote(self):
        other = "gppb_sbb2_2025_004"
        self.req["passages"].append(dict(source_id=other, page=1, text=self.quote))
        for changes in [dict(page=True), dict(page=2), dict(document="invented"), dict(id=2),
                        dict(quote="A fabricated claim."), dict(source_id=other,
                            document="inputs/corpus/gppb_sbb2_2024-02.pdf#page=1")]:
            with self.subTest(changes=changes):
                row = self.score(**changes)
                self.assertTrue(row["complete"])
                self.assertEqual(row["outcome"], "citation_failure")

    def test_located_quote_without_required_evidence(self):
        row = self.score(quote="the Pre-Bid Conference is moved")
        self.assertTrue(row["claims"][0]["quote_located"])
        self.assertEqual(row["supported"], [])

    def test_wrong_inline_marker_or_missing_citation(self):
        for marker, cites in [(2, [self.cite]), (1, [])]:
            claims = aq.delivered(dict(status="draft", answer=f"{self.text} [{marker}]", citations=cites))
            self.assertEqual(aq.assess(self.rule, self.req, claims)["outcome"], "citation_failure")
        with self.assertRaises(ValueError):
            aq.delivered(dict(status="draft", answer=self.text, citations=[]))

    def test_refusals_and_denominators(self):
        award = json.loads(aq.RUBRIC.read_text())["award"]
        req = dict(self.req, question=award["question"])
        correct = aq.assess(award, req, [], True)
        blocked = aq.assess(award, req, [])
        wrong = aq.assess(award, req, [(self.text, self.cite)])
        self.assertEqual([r["outcome"] for r in (correct, blocked, wrong)],
                         ["correct_refusal", "blocked_output", "unsupported_answer"])
        withheld = aq.assess(self.rule, self.req, [], True)
        gap = aq.assess(self.rule, dict(self.req, passages=[]), [], True)
        summary = aq.summarize([correct, withheld, gap])
        self.assertEqual(summary["answerable"], 2)
        self.assertEqual(summary["correct_refusals"], 1)
        self.assertEqual(summary["abstentions_with_evidence"], 1)
        self.assertEqual(summary["context_limited_abstentions"], 1)
        self.assertEqual(summary["complete_answers"], 0)
        self.assertEqual(summary["claims"], 0)

    def test_malformed_replay_or_leaked_refusal_cannot_score_as_correct(self):
        with self.assertRaises(ValueError):
            list(aq.proposed({"sufficient": False, "claims": [{}]}, self.req))
        with self.assertRaises(ValueError):
            aq.delivered(dict(status="insufficient_evidence", citations=[], answer=self.text))
        with self.assertRaises(ValueError):
            aq.assess(self.rule, dict(self.req, question="different"), [], True)

    def test_rubric_anchor_must_exist_on_correct_page(self):
        with self.assertRaises(ValueError):
            aq.validate_rule(self.rule, {("gppb_sbb1_2025_004", 2): self.quote})

    def test_no_model_download_fallback(self):
        with patch.object(aq, "build_selected_retrievers") as load, self.assertRaises(ValueError):
            aq.run(None)
        load.assert_not_called()

    def test_replay_report_matches_with_generation_and_network_disabled(self):
        model = os.environ.get("RETRIEVAL_TEST_MODEL")
        if not model:
            self.skipTest("Set RETRIEVAL_TEST_MODEL to the cached BGE directory")
        with patch("socket.socket.connect", side_effect=AssertionError("network")), \
             patch("answers.pipeline.subprocess.run", side_effect=AssertionError("model helper")):
            report = aq.run(Path(model))
        self.assertEqual(report, json.loads((aq.ROOT / "docs/answer-quality.json").read_text()))
        released = report["summary"]["released"]
        self.assertEqual((released["fully_supported_answers"], released["answerable"]), (2, 4))
        self.assertEqual(released["correct_refusals"], 1)
        self.assertEqual(report["cases"]["budget"]["proposal"]["missing"], ["year"])
        self.assertEqual(report["cases"]["budget_short"]["released"]["outcome"], "retrieval_gap")
