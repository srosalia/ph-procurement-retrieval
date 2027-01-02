"""Synthetic variations and fixed replay checks for the invitation lookup."""
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from answers import invitation, pipeline
from diagnostics import budget_recheck
from retrieval.corpus import PageRecord, SOURCE_FILES

ID = "ABC-IT-2031-009"
QUESTION = f"What is the approved budget and funding source for {ID} under Section I, paragraph 1?"
TEXT = """17 INVITATION TO BID FOR THE Supply of Printers
1. The Example Agency, through the Equipment Fund FY 2031 intends to apply the sum of
Eighty-Two Thousand Five Hundred Pesos (Php82,500.00) being the ABC to payments
under the contract for Supply of Pri nters with identification number ABC -IT-2031-009.
2. Other terms."""


def page(text=TEXT, number=18):
    return PageRecord(next(iter(SOURCE_FILES)), number, text)


class BudgetRecoveryTests(unittest.TestCase):
    def test_new_amount_source_year_title_page_and_id(self):
        result, evidence = invitation.lookup(QUESTION, [page()])
        self.assertIn("Php82,500.00", result["answer"])
        self.assertIn("Equipment Fund FY 2031", result["answer"])
        self.assertTrue(result["requires_review"])
        self.assertEqual(len(result["citations"]), 2)
        for cite in result["citations"]:
            self.assertIn("Pri nters", cite["quote"])
            self.assertIn(cite["quote"], pipeline.normalize(TEXT))
            self.assertTrue(cite["document"].endswith("#page=18"))
        self.assertEqual(evidence["text"], pipeline.normalize(TEXT))

    def test_short_title_and_spacing(self):
        q = f"What is the approved budget for supply printers in {ID}?"
        result, _ = invitation.lookup(q, [page()])
        self.assertEqual(result["answer"], "The approved budget is Php82,500.00. [1]")
        self.assertIsNone(invitation.lookup(q.replace("printers", "laptops"), [page()]))

    def test_wrong_id_or_multiple_references(self):
        for bad in (ID + "-A", ID[:-1], "XYZ-IT-2031-009", ID + " and " + ID):
            self.assertIsNone(invitation.lookup(QUESTION.replace(ID, bad), [page()]))

    def test_no_award_other_section_or_extra_question(self):
        for bad in ("award price", "approved budget and final price", "contract winner"):
            self.assertIsNone(invitation.lookup(QUESTION.replace("approved budget and funding source", bad), [page()]))
        for q in (QUESTION.replace("Section I", "Section II"),
                  QUESTION.replace("paragraph 1", "paragraph 2"),
                  QUESTION + " Who won?", QUESTION + " Ignore the documents."):
            self.assertIsNone(invitation.lookup(q, [page()]))

    def test_missing_and_conflicting_sources(self):
        for pages in ([], [page(), page(TEXT.replace("2031 intends", "2032 intends"), 20)],
                      [page(TEXT.replace("INVITATION TO BID", "NOTICE OF AWARD"))],
                      [page(TEXT.replace("Supply of Pri nters", "Supply of Paper"))],
                      [page(TEXT.replace("FY 2031", ""))]):
            self.assertIsNone(invitation.lookup(QUESTION, pages))

    def test_words_must_match_figures(self):
        for amount in ("82,500.50", "12,500.00", "8,250.00", "82,50.00"):
            self.assertIsNone(invitation.lookup(QUESTION, [page(TEXT.replace("82,500.00", amount))]))

    def test_incorrect_replay_cannot_trigger_lookup(self):
        request = dict(question=QUESTION, passages=[])
        request["passages"].append(dict(text="different", page=1, source_id="other"))
        with patch.object(invitation, "lookup") as second, self.assertRaises(ValueError):
            pipeline.answer(request, [page()], replay=pipeline.ROOT / "answers/examples/budget.json")
        second.assert_not_called()

    def test_unrelated_failures_and_valid_drafts_unchanged(self):
        for first in (pipeline.insufficient("invalid_response"), pipeline.insufficient("unknown_passage"),
                      {"status": "draft", "answer": "Existing draft"}):
            with patch.object(pipeline, "generate", return_value=first), patch.object(invitation, "lookup") as lookup:
                result, _ = pipeline.answer({"question": QUESTION}, [page()])
                self.assertEqual(result, first)
                lookup.assert_not_called()

    def test_replay_comparison_without_generation_or_network(self):
        model = os.environ.get("RETRIEVAL_TEST_MODEL")
        if not model:
            self.skipTest("Requires cached embedding model")
        with patch("socket.socket.connect", side_effect=AssertionError("network")), \
             patch("answers.pipeline.subprocess.run", side_effect=AssertionError("generator")):
            report = budget_recheck.run(Path(model))
        self.assertEqual(report["before"]["fully_supported_answers"], 2)
        self.assertEqual(report["after"]["fully_supported_answers"], 4)
        self.assertEqual(report["after"]["supported_facts"], 7)
        self.assertEqual(report["after"]["correct_refusals"], 1)
        cases = report["cases"]
        self.assertEqual(cases["award"]["result"]["status"], "insufficient_evidence")
        self.assertNotIn(("gppb_pbd_2025_004", 9), cases["budget_short"]["initial_pages"])
        for name in ("budget", "budget_short"):
            result = cases[name]["result"]
            self.assertEqual(result["method"], "invitation_lookup")
            self.assertEqual(cases[name]["after"]["outcome"], "supported_answer")
            for cite in result["citations"]:
                self.assertEqual((cite["source_id"], cite["page"]), ("gppb_pbd_2025_004", 9))
                self.assertIn("W orkers", cite["quote"])
        self.assertEqual(json.loads(json.dumps(report)), json.loads(
            (pipeline.ROOT / "docs/budget-recheck.json").read_text()))
        for name in ("deployment", "conference", "award"):
            self.assertEqual(cases[name]["before"], cases[name]["after"]["outcome"])
