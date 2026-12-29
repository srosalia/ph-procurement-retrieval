"""Local recovery tests. Fake vectors are only for operational checks."""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from retrieval import recovery, tracing

ROOT = Path(__file__).resolve().parents[1]


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name)
        self.model = Mock()
        self.calls = []
        self.chunks = [[i] for i in range(72)]
        self.records = [{"token": i} for i in range(72)]
        self.model.encode_token_chunks.side_effect = self.fake

    def fake(self, chunks, batch_size):
        self.assertEqual(batch_size, 16)
        self.calls.append((chunks[0][0], len(chunks)))
        return np.array(chunks, dtype=np.float32)

    def build(self, resume=False, **changes):
        with recovery.workspace(self.job, resume) as db:
            trace = tracing.Trace("index", {}, db, self.job.name, resume)
            trace.context.update(corpus_sha256="corpus", model_revision="revision",
                                 model_sha256="model", tokenizer_sha256="tokenizer",
                                 embedding_settings_sha256="settings")
            trace.context.update(changes)
            return recovery.encode(trace, self.model, self.records, self.chunks, 1)

    def interrupt(self):
        def fail_third(chunks, batch_size):
            if chunks[0][0] == 32:
                raise KeyboardInterrupt
            return self.fake(chunks, batch_size)
        self.model.encode_token_chunks.side_effect = fail_third
        with self.assertRaises(KeyboardInterrupt):
            self.build()
        self.model.encode_token_chunks.side_effect = self.fake
        self.calls.clear()

    def test_resume_only_encodes_suffix_in_original_batches(self):
        self.interrupt()
        np.testing.assert_array_equal(self.build(True), self.chunks)
        self.assertEqual(self.calls, [(32, 16), (48, 16), (64, 8)])
        self.calls.clear()
        np.testing.assert_array_equal(self.build(True), self.chunks)
        self.assertEqual(self.calls, [])

    def test_rollback_if_write_fails_before_event(self):
        save = recovery._save

        def fault(*args):
            save(*args)
            if args[1] == 16:
                raise sqlite3.OperationalError("simulated disk full")

        with patch.object(recovery, "_save", fault), self.assertRaises(sqlite3.OperationalError):
            self.build()
        with closing(sqlite3.connect(self.job / "trace.sqlite")) as db:
            self.assertEqual(db.execute("SELECT committed FROM progress").fetchone(), (16,))
            self.assertEqual(db.execute("SELECT start FROM batches").fetchall(), [(0,)])
            events = tracing._history(db)
            self.assertEqual([e["batch"] for e in events if e["stage"] == "batch_committed"], [1])
        self.calls.clear()
        self.build(True)
        self.assertEqual(self.calls, [(16, 16), (32, 16), (48, 16), (64, 8)])

    def test_identity_mismatch_refused_without_embedding(self):
        self.interrupt()
        for key in ("corpus_sha256", "model_revision", "model_sha256", "tokenizer_sha256",
                    "embedding_settings_sha256", "code_sha256"):
            with self.subTest(key=key), self.assertRaisesRegex(recovery.RecoveryError, "mismatch"):
                self.build(True, **{key: "different"})
        with patch.object(recovery, "version", return_value="new"), self.assertRaisesRegex(
                recovery.RecoveryError, "mismatch"):
            self.build(True)
        self.records.reverse()
        with self.assertRaisesRegex(recovery.RecoveryError, "mismatch"):
            self.build(True)
        self.assertEqual(self.calls, [])

    def test_corrupt_vector_refused(self):
        self.damage("UPDATE batches SET vectors=zeroblob(length(vectors)) WHERE start=16")

    def test_truncated_vector_refused(self):
        self.damage("UPDATE batches SET vectors=zeroblob(4) WHERE start=16")

    def test_missing_last_batch_refused(self):
        self.damage("DELETE FROM batches WHERE start=16")

    def test_wrong_range_refused(self):
        self.damage("UPDATE batches SET stop=15 WHERE start=0")

    def test_changed_plan_refused(self):
        self.damage("UPDATE batches SET plan='wrong' WHERE start=0")

    def damage(self, sql):
        self.interrupt()
        with closing(sqlite3.connect(self.job / "trace.sqlite")) as db, db:
            db.execute(sql)
        with self.assertRaisesRegex(recovery.RecoveryError, "corrupt"):
            self.build(True)
        self.assertEqual(self.calls, [])

    def test_output_alias_refused(self):
        self.interrupt()
        (self.job / "index").symlink_to(self.job, target_is_directory=True)
        with self.assertRaisesRegex(SystemExit, "Unsafe job output"):
            self.build(True)

    def test_legacy_trace_refused(self):
        with closing(sqlite3.connect(self.job / "trace.sqlite")) as db:
            tracing.Trace("index", {}, db)
        with self.assertRaisesRegex(SystemExit, "legacy"):
            self.build(True)

    def test_second_writer_rejected(self):
        with recovery.workspace(self.job, False), self.assertRaisesRegex(SystemExit, "already running"):
            self.build(True)

    def test_missing_job_never_created(self):
        with self.assertRaises(SystemExit):
            self.build(True)
        self.assertEqual(list(self.job.iterdir()), [])

    def test_nonfinite_embedding_never_commits(self):
        self.model.encode_token_chunks.side_effect = lambda *a, **kw: np.full((16, 1), np.nan, np.float32)
        with self.assertRaisesRegex(recovery.RecoveryError, "invalid_embeddings"):
            self.build()
        self.model.encode_token_chunks.side_effect = self.fake
        self.build(True)
        self.assertEqual(self.calls[0], (0, 16))


# Run in a disposable process only. Observe real encoder calls independently of event logs.
CHILD = """
import os, sys
from retrieval import cli, tracing, vector, recovery
mode, counter = sys.argv[1:3]
original = vector.BGEOnnxEmbedder.encode_token_chunks
def count(self, chunks, *args, **kwargs):
    with open(counter, 'a') as out:
        print(len(chunks), file=out)
    return original(self, chunks, *args, **kwargs)
vector.BGEOnnxEmbedder.encode_token_chunks = count
save = recovery._save
def write(*args):
    save(*args)
    if mode == 'before' and args[2] == 32:
        os._exit(85)
recovery._save = write
emit = tracing.Trace.emit
def event(self, stage, **fields):
    emit(self, stage, **fields)
    if mode == 'after' and stage == 'batch_committed' and fields['completed'] == 32:
        os._exit(86)
tracing.Trace.emit = event
cli.main(sys.argv[3:])
"""


class OfflineIntegration(unittest.TestCase):
    def test_real_process_restart(self):
        # Explicitly opt in with local files. The subprocess never downloads assets.
        model = os.environ.get("RETRIEVAL_TEST_MODEL")
        if not model:
            self.skipTest("Set RETRIEVAL_TEST_MODEL to the cached local model directory")
        common = ["--corpus-dir", str(ROOT / "inputs/corpus"), "--model-dir", str(Path(model).resolve())]
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            counter = base / "calls"

            def run(mode, *args, expected=0):
                counter.write_text("")
                result = subprocess.run(
                    [sys.executable, "-c", CHILD, mode, str(counter), *args, *common],
                    cwd=ROOT, env={**os.environ, "HF_HUB_OFFLINE": "1"},
                    capture_output=True, text=True, timeout=180)
                self.assertEqual(result.returncode, expected, result.stderr)
                calls = list(map(int, counter.read_text().splitlines()))
                return calls, result.stdout

            calls, clean = run("clean", "index-job", "--work-dir", base / "clean")
            self.assertEqual(calls, [16, 16, 16, 16, 8])
            control = Path(json.loads(clean)["index_dir"])
            for mode, exit_code, durable in (("after", 86, 32), ("before", 85, 16)):
                work = base / mode
                calls, out = run(mode, "index-job", "--work-dir", work, expected=exit_code)
                self.assertEqual((calls, out), ([16, 16], ""))
                job, = work.iterdir()
                status = subprocess.check_output(
                    [sys.executable, "-m", "retrieval.cli", "job-status", "--job-dir", job],
                    cwd=ROOT, text=True)
                self.assertIn(f"Committed chunks: {durable}\n", status)
                self.assertIn("Incomplete", status)
                log = base / (mode + ".jsonl")
                calls, out = run("resume", "index-resume", "--job-dir", job, "--trace-file", log)
                self.assertEqual(calls, [16] * ((64 - durable) // 16) + [8])
                result = json.loads(out)
                self.assertEqual(result["reused_chunks"], durable)
                events = [json.loads(line) for line in log.read_text().splitlines()]
                self.assertEqual({e["job_id"] for e in events}, {job.name})
                self.assertEqual(len({e["attempt_id"] for e in events}), 2)
                self.assertEqual([e["completed"] for e in events if e["stage"] == "batch_committed"],
                                 [16, 32, 48, 64, 72])
                self.assertEqual(events[-1]["stage"], "ready")
                index = Path(result["index_dir"])
                self.assertEqual((control / "vector_meta.json").read_bytes(),
                                 (index / "vector_meta.json").read_bytes())
                with np.load(control / "vector_index.npz") as a, np.load(index / "vector_index.npz") as b:
                    np.testing.assert_array_equal(a["embeddings"], b["embeddings"])
                self.assertEqual(run("resume", "index-resume", "--job-dir", job, expected=1), ([], ""))
