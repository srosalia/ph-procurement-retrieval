"""Trace contract tests. Synthetic failures and fake vectors never enter evaluation."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch, Mock

import numpy as np
from retrieval import cli, tracing, vector
from retrieval.corpus import SOURCE_FILES

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "inputs" / "corpus"
SECRET = "PRIVATE-sentinel-88599"


class TraceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix=SECRET)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.log = self.tmp / "events.jsonl"
        self.work = self.tmp / "runs"
        self.job = ["index-job", "--work-dir", self.work, "--model-dir", self.tmp / "model",
                    "--corpus-dir", CORPUS]
        self.search = ["retrieve", "--query", SECRET, "--method", "bm25", "--corpus-dir", CORPUS]

    def invoke(self, *args):
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            cli.main(list(map(str, args)))
        return self.stdout.getvalue()

    def events(self):
        raw = self.log.read_text()
        self.assertNotIn(SECRET, raw)
        self.assertNotIn(str(ROOT), raw)
        return [json.loads(line) for line in raw.splitlines()]

    def test_bm25_stdout_and_privacy(self):
        with patch.object(cli, "_load_vector_module", side_effect=AssertionError):
            expected = self.invoke(*self.search)
            self.assertEqual(expected, self.invoke(*self.search, "--trace-file", self.log))
        events = self.events()
        self.assertEqual(events[-1]["stage"], "ready")
        self.assertEqual(events[-2]["method"], "bm25")
        self.assertEqual(len({e["attempt_id"] for e in events}), 1)
        self.assertEqual(len(events[-1]["corpus_sha256"]), 64)

    def test_export_collision_does_not_change_search_or_overwrite(self):
        self.log.write_text("existing")
        self.assertEqual(self.invoke(*self.search), self.invoke(*self.search, "--trace-file", self.log))
        self.assertIn("export failed", self.stderr.getvalue())
        self.assertEqual(self.log.read_text(), "existing")

    def test_failed_search_keeps_exception_and_redacts_text(self):
        with patch("retrieval.corpus.PdfReader", side_effect=ValueError(SECRET)):
            with self.assertRaisesRegex(ValueError, SECRET):
                self.invoke(*self.search, "--trace-file", self.log)
        self.assertEqual(self.events()[-1]["failed_stage"], "extract")

    def test_missing_model_failure_durable_and_redacted(self):
        with self.assertRaisesRegex(SystemExit, "model_load: missing_file"):
            self.invoke(*self.job, "--trace-file", self.log)
        self.assertEqual(self.stdout.getvalue(), "")
        job = next(self.work.iterdir())
        second = self.tmp / "reexport"
        status = self.invoke("job-status", "--job-dir", job, "--trace-file", second)
        self.assertIn("failed_stage=model_load", status)
        self.assertNotIn(SECRET, status)
        self.assertEqual(second.read_bytes(), self.log.read_bytes())
        self.assertEqual(self.events()[-1]["job_id"], job.name)
        self.assertNotIn(SECRET.encode(), (job / "trace.sqlite").read_bytes())

    def test_fresh_job_and_export_error_independent_of_success(self):
        self.log.write_text("existing")
        with patch.object(vector.VectorRetriever, "build_and_save"), \
             patch.object(vector.VectorRetriever, "load", return_value=Mock(chunk_meta=[1])):
            result = json.loads(self.invoke(*self.job, "--trace-file", self.log))
            self.assertIn("export failed", self.stderr.getvalue())
            again = json.loads(self.invoke(*self.job))
        self.assertEqual(result["stage"], "ready")
        self.assertNotEqual(result["job_id"], again["job_id"])
        self.assertNotEqual(result["attempt_id"], again["attempt_id"])
        self.assertIn("ready", self.invoke("job-status", "--job-dir", result["job_dir"]))
        self.assertEqual(self.log.read_text(), "existing")

    def test_validation_failure_never_ready(self):
        with patch.object(vector.VectorRetriever, "build_and_save"), \
             patch.object(vector.VectorRetriever, "load", side_effect=ValueError(SECRET)):
            with self.assertRaisesRegex(SystemExit, "validation"):
                self.invoke(*self.job, "--trace-file", self.log)
        self.assertNotIn("ready", [e["stage"] for e in self.events()])

    def test_batch_events_include_partial_batch_without_claiming_checkpoint(self):
        fake = object.__new__(vector.BGEOnnxEmbedder)
        fake.cls_id, fake.sep_id, fake.pad_id = 1, 2, 0
        fake.session = Mock()
        fake.session.run.side_effect = lambda _, data: [
            np.ones((len(data["input_ids"]), 1, 384), dtype=np.float32)]
        trace = tracing.Trace("index", {})
        result = fake.encode_token_chunks([[3]] * 33, trace=trace)
        self.assertEqual(result.shape, (33, 384))
        self.assertEqual([e["completed"] for e in trace.events if e["stage"] == "batch_computed"],
                         [16, 32, 33])
        self.assertEqual([e["batch"] for e in trace.events if e["stage"] == "batch_start"], [1, 2, 3])

    def test_protected_destination_and_alias_refused_before_work(self):
        protected = self.tmp / "inputs"
        protected.mkdir()
        alias = self.tmp / "alias"
        alias.symlink_to(protected)
        with patch.object(tracing, "ROOT", self.tmp), patch.object(tracing.Trace, "inputs") as read:
            with self.assertRaises(SystemExit):
                self.invoke(*self.job, "--work-dir", alias / "runs")
            tracing.export([], alias / "log")
            read.assert_not_called()
        self.assertEqual(list(protected.iterdir()), [])

    def test_file_as_workspace_fails_before_model(self):
        self.work.write_text("keep")
        with patch.object(vector, "BGEOnnxEmbedder") as load, self.assertRaises(SystemExit):
            self.invoke(*self.job)
        load.assert_not_called()
        self.assertEqual(self.work.read_text(), "keep")

    def test_status_does_not_create_missing_database(self):
        with self.assertRaises(SystemExit):
            self.invoke("job-status", "--job-dir", self.tmp)
        self.assertFalse((self.tmp / "trace.sqlite").exists())

    def test_bad_second_pdf_identified_by_number_only(self):
        corpus = self.tmp / "bad"
        corpus.mkdir()
        for number, filename in enumerate(SOURCE_FILES.values(), 1):
            if number == 2:
                (corpus / filename).write_text(SECRET)
            else:
                (corpus / filename).symlink_to(CORPUS / filename)
        with self.assertRaisesRegex(SystemExit, "extract"):
            self.invoke(*self.job, "--corpus-dir", corpus, "--trace-file", self.log)
        failed = self.events()[-1]
        self.assertEqual(failed["source_number"], 2)
        self.assertNotIn(list(SOURCE_FILES.values())[1], self.log.read_text())

    def test_incomplete_job_not_reported_ready(self):
        import sqlite3
        db = sqlite3.connect(self.tmp / "trace.sqlite")
        try:
            tracing.Trace("index", {}, db).emit("batch_start", batch=2)
        finally:
            db.close()
        status = self.invoke("job-status", "--job-dir", self.tmp)
        self.assertIn("Incomplete", status)
        self.assertNotIn("ready", status)
