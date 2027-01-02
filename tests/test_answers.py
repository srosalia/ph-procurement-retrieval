"""Local-only contract tests. No generator or remote provider is required."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from answers import pipeline as app
from retrieval.corpus import PageRecord, SOURCE_FILES


class AnswerTests(unittest.TestCase):
    def setUp(self):
        a, b = list(SOURCE_FILES)[:2]
        self.pages = [PageRecord(a, 1, "The budget is PHP 500."),
                      PageRecord(b, 1, "The deadline is Monday."),
                      PageRecord(a, 2, "Outside the retrieval results.")]
        self.search = Mock()
        self.search.retrieve.return_value = [(a, 1, 1), (b, 1, .9)]
        self.request = app.context("Budget and deadline?", self.search, self.pages)
        self.claim = dict(passage=1, statement="Budget is PHP 500.", quote=self.pages[0].text)
        self.second = dict(passage=2, statement="Deadline is Monday.", quote=self.pages[1].text)

    def check(self, *claims):
        return app.validate(self.request, dict(sufficient=True, claims=list(claims)))

    def test_source_and_page_are_resolved_by_application(self):
        result = self.check(self.claim, self.second)
        self.search.retrieve.assert_called_once_with("Budget and deadline?", top_k=3)
        self.assertTrue(result["requires_review"])
        self.assertEqual(result["answer"], "Budget is PHP 500. [1] Deadline is Monday. [2]")
        for page, cite in zip(self.pages, result["citations"]):
            self.assertEqual(cite["source_id"], page.source_id)
            self.assertEqual(cite["document"], f"inputs/corpus/{SOURCE_FILES[page.source_id]}#page=1")
            self.assertEqual(cite["quote"], page.text)

    def test_one_bad_citation_suppresses_the_entire_draft(self):
        for ref in [1, 0, -1, 3, True, "2", None]:
            result = self.check(self.claim, dict(self.second, passage=ref))
            self.assertIsNone(result["answer"])
            self.assertEqual(result["citations"], [])

    def test_no_invented_or_unretrieved_quotes(self):
        for text in ["The budget is PHP 600.", self.pages[2].text, "", "PHP 500"]:
            self.assertIsNone(self.check(dict(self.claim, quote=text))["answer"])

    def test_unverified_claims_are_blocked(self):
        for text in ["Budget is PHP 900.", "Budget is not PHP 500.", "It is unavailable.",
                     "Budget [8]", "Budget https://example.com", ""]:
            self.assertIsNone(self.check(dict(self.claim, statement=text))["answer"])

    def test_cannot_turn_budget_into_award_or_truncate_a_number(self):
        result = self.check(dict(self.claim, statement="The awarded budget is PHP 500."))
        self.assertEqual(result["reason"], "unsupported_statement")
        self.request["passages"][0]["text"] = "The budget is PHP 500,000."
        result = self.check(dict(self.claim, quote="The budget is PHP 500"))
        self.assertEqual(result["reason"], "quote_mismatch")

    def test_empty_malformed_or_extra_fields_fail_closed(self):
        for response in [None, [], {}, {"sufficient": True, "claims": []},
                         {"sufficient": 1, "claims": [self.claim]},
                         {"sufficient": True, "claims": [None]},
                         {"sufficient": True, "claims": [dict(self.claim, quote=False)]},
                         {"sufficient": True, "claims": [dict(self.claim, url="bad")]},
                         {"sufficient": True, "claims": [self.claim] * 4}]:
            self.assertEqual(app.validate(self.request, response)["status"], "insufficient_evidence")

    def test_abstention_never_leaks_draft(self):
        result = app.validate(self.request, {"sufficient": False, "claims": [self.claim]})
        self.assertEqual(result, app.insufficient("model_abstained"))

    def test_no_evidence_never_launches_helper(self):
        with patch.object(app.subprocess, "run") as run:
            result = app.generate({"passages": []}, local=Path("missing"))
            self.assertEqual(result["reason"], "no_passages")
            run.assert_not_called()

    def test_replay_bound_to_question_and_passages(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(app.subprocess, "run") as run:
            path = Path(tmp) / "example.json"
            path.write_text(json.dumps(dict(request_sha256=app.request_id(self.request),
                                            response=dict(sufficient=True, claims=[self.claim]))))
            self.assertEqual(app.generate(self.request, replay=path)["status"], "draft")
            for changed in [dict(self.request, question="Different?"),
                            dict(self.request, passages=self.request["passages"][::-1])]:
                with self.assertRaises(ValueError):
                    app.generate(changed, replay=path)
            run.assert_not_called()

    def test_helper_contract_and_no_secret_forwarding(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "private"}), \
             patch.object(app.subprocess, "run", return_value=Mock(stdout="not JSON")) as run:
            self.assertEqual(app.generate(self.request, local=Path("helper"))["reason"], "invalid_response")
            args = run.call_args.kwargs
            self.assertNotIn("GEMINI_API_KEY", args["env"])
            self.assertEqual(json.loads(args["input"]), self.request)
            self.assertTrue(args["check"])

    def test_provider_failure_is_not_an_answer(self):
        with patch.object(app.subprocess, "run", side_effect=subprocess.TimeoutExpired("test", 90)), \
             self.assertRaises(subprocess.TimeoutExpired):
            app.generate(self.request, local=Path("helper"))

    def test_only_explicit_modes_and_cached_assets(self):
        with self.assertRaises(ValueError):
            app.retrieve_request("test", None)
        with self.assertRaises(ValueError):
            app.generate(self.request)
        with self.assertRaises(ValueError):
            app.generate(self.request, local=Path("a"), replay=Path("b"))
        with self.assertRaises(ValueError):
            app.context("  ", self.search, self.pages)

    def test_real_local_replays(self):
        model = os.environ.get("RETRIEVAL_TEST_MODEL")
        if not model:
            self.skipTest("Set RETRIEVAL_TEST_MODEL to the local model directory")
        for name, expected in [("deployment", 9), ("award", "model_abstained"),
                               ("budget", "quote_mismatch"), ("conference", 1),
                               ("budget_short", "model_abstained")]:
            with self.subTest(name=name):
                path = app.ROOT / "answers/examples" / (name + ".json")
                question = json.loads(path.read_text())["question"]
                request = app.retrieve_request(question, Path(model))
                result = app.generate(request, replay=path)
                if isinstance(expected, int):
                    self.assertEqual(result["status"], "draft")
                    self.assertEqual(result["citations"][0]["page"], expected)
                else:
                    self.assertIsNone(result["answer"])
                    self.assertEqual(result["reason"], expected)
