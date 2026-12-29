"""Publication faults run only in temporary jobs. The accepted index is read-only."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from retrieval import publication as pub
from retrieval.recovery import RecoveryError

ROOT = Path(__file__).resolve().parents[1]


class PublicationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.job = Path(temp.name)
        self.ready = self.job / "ready"
        self.stage = self.job / ".staging-test"
        self.stage.mkdir()

    def test_exclusive_rename_refuses_even_empty_target(self):
        self.ready.mkdir()
        original = self.ready.stat().st_ino
        with self.assertRaisesRegex(RecoveryError, "publication_conflict"):
            pub._rename_exclusive(self.stage, self.ready)
        self.assertTrue(self.stage.exists())
        self.assertEqual(self.ready.stat().st_ino, original)

    def test_preexisting_output_without_receipt_is_never_adopted(self):
        self.ready.mkdir()
        marker = self.ready / "keep"
        marker.write_text("existing")
        with patch.object(pub, "_intent", return_value=None), self.assertRaisesRegex(
                RecoveryError, "publication_conflict"):
            pub.publish(self.job, Mock(resuming=True), None, None, [])
        self.assertEqual(marker.read_text(), "existing")

    def test_symlink_refused(self):
        self.ready.symlink_to(self.stage)
        with self.assertRaisesRegex(RecoveryError, "publication_conflict"):
            pub._snapshot(self.ready, None)

    def test_file_alias_refused(self):
        target = self.job / "existing"
        target.write_text("keep")
        (self.stage / "vector_meta.json").hardlink_to(target)
        with self.assertRaisesRegex(RecoveryError, "publication_conflict"):
            pub._snapshot(self.stage, None)
        self.assertEqual(target.read_text(), "keep")

    def test_cross_device_refused_before_flush(self):
        candidate = Mock()
        candidate.is_symlink.return_value = False
        candidate.stat.return_value.st_dev = 1
        candidate.parent.stat.return_value.st_dev = 2
        with self.assertRaisesRegex(RecoveryError, "cross_device"):
            pub._snapshot(candidate, None, flush=True)
        candidate.iterdir.assert_not_called()

    def test_changes_after_validation_block_publication(self):
        trace = Mock(context={"attempt_id": "mutation", "job_id": "job", "code_sha256": "code",
                              "corpus_sha256": pub.fingerprint([]), "embedding_settings_sha256": "config"})
        candidate = self.job / ".staging-mutation"

        def build(*args, **kwargs):
            for name in ("vector_index.npz", "vector_meta.json"):
                (candidate / name).write_text("fixture")

        def mutate(stage, **fields):
            if stage == "publish_intent":
                (candidate / "vector_meta.json").write_text("changed")

        trace.emit.side_effect = mutate
        with patch.object(pub.VectorRetriever, "build_and_save", side_effect=build), \
             patch.object(pub.VectorRetriever, "load"), patch.object(pub, "SOURCE_FILES", {}), \
             self.assertRaisesRegex(RecoveryError, "artifact_changed"):
            pub.publish(self.job, trace, None, None, [])
        self.assertFalse(self.ready.exists())

    def test_flush_failure_leaves_candidate_private(self):
        trace = Mock(context={"attempt_id": "flush"})
        with patch.object(pub.VectorRetriever, "build_and_save"), \
             patch.object(pub, "_sync_directory", side_effect=OSError), self.assertRaises(OSError):
            pub.publish(self.job, trace, None, None, [])
        self.assertFalse(self.ready.exists())


# Hooks live only in the test process. A separate CLI reader searches the
# previous index while the writer is paused at each publication boundary.
WRITER = """
import os, subprocess, sys
from pathlib import Path
from retrieval import cli, publication, vector
mode, proof, model = sys.argv[1:4]
def read_previous():
    assert not (next(Path(proof).parent.joinpath('jobs').iterdir()) / 'ready').exists()
    out = subprocess.check_output([sys.executable, '-m', 'retrieval.cli', 'retrieve',
        '--corpus-dir', 'inputs/corpus', '--index-dir', 'index', '--model-dir', model,
        '--method', 'vector', '--query', 'bid security'], timeout=90)
    Path(proof).write_bytes(out)

if mode == 'partial':
    save = vector.np.savez
    def partial(*a, **kw):
        save(*a, **kw)
        read_previous()
        os._exit(81)
    vector.np.savez = partial
else:
    def forbid(*a, **kw):
        os._exit(90)
    vector.BGEOnnxEmbedder.encode_token_chunks = forbid
    load = vector.VectorRetriever.load
    def validate(directory, *a, **kw):
        if mode == 'bad':
            (directory / 'vector_meta.json').write_text('{}')
        if mode in ('bad', 'publish'):
            read_previous()
        checked = load(directory, *a, **kw)
        if mode == 'recover':
            Path(proof).write_text('revalidated')
        return checked
    vector.VectorRetriever.load = validate
    if mode == 'publish':
        rename = publication._rename_exclusive
        def crash(*a):
            rename(*a)
            os._exit(82)
        publication._rename_exclusive = crash
cli.main([*sys.argv[4:], '--model-dir', model, '--corpus-dir', 'inputs/corpus'])
"""


class PublicationIntegration(unittest.TestCase):
    def test_reader_survives_failures_and_post_rename_recovery(self):
        model = os.environ.get("RETRIEVAL_TEST_MODEL")
        if not model:
            self.skipTest("Set RETRIEVAL_TEST_MODEL to cached files")
        model = Path(model).resolve()
        env = {**os.environ, "HF_HUB_OFFLINE": "1"}
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            work = base / "jobs"

            def read(index):
                return subprocess.check_output(
                    [sys.executable, "-m", "retrieval.cli", "retrieve", "--corpus-dir", "inputs/corpus",
                     "--index-dir", index, "--model-dir", model, "--method", "vector",
                     "--query", "bid security"], cwd=ROOT, env=env, timeout=90)

            previous = read("index")
            self.assertTrue(json.loads(previous)["results"]["vector"])

            def run(mode, rc, *args):
                proof = base / mode
                result = subprocess.run([sys.executable, "-c", WRITER, mode, proof, model, *args],
                                        cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
                self.assertEqual(result.returncode, rc, result.stderr)
                if rc:
                    self.assertEqual(result.stdout, "")
                if mode in ("partial", "bad", "publish"):
                    self.assertEqual(proof.read_bytes(), previous)
                return result

            run("partial", 81, "index-job", "--work-dir", work)
            job, = work.iterdir()
            ready = job / "ready"
            self.assertFalse(ready.exists())
            stage, = job.glob(".staging-*")
            self.assertEqual([p.name for p in stage.iterdir()], ["vector_index.npz"])
            resume = ["index-resume", "--job-dir", job]
            self.assertIn("validation", run("bad", 1, *resume).stderr)
            self.assertFalse(ready.exists())
            run("publish", 82, *resume)
            self.assertEqual({p.name for p in ready.iterdir()}, {"vector_meta.json", "vector_index.npz"})
            self.assertEqual(read("index"), previous)
            self.assertTrue(json.loads(read(ready))["results"]["vector"])
            inode = ready.stat().st_ino
            metadata = ready / "vector_meta.json"
            original = metadata.read_bytes()
            metadata.write_bytes(original + b" ")
            self.assertIn("publication_conflict", run("altered", 1, *resume).stderr)
            self.assertEqual(metadata.read_bytes(), original + b" ")
            metadata.write_bytes(original)
            log = base / "events.jsonl"
            result = json.loads(run("recover", 0, *resume, "--trace-file", log).stdout)
            self.assertEqual((base / "recover").read_text(), "revalidated")
            self.assertEqual(Path(result["index_dir"]).resolve(), ready.resolve())
            self.assertEqual(ready.stat().st_ino, inode)
            self.assertEqual(result["reused_chunks"], 72)
            stages = [json.loads(line)["stage"] for line in log.read_text().splitlines()]
            self.assertEqual(stages.count("ready"), 1)
            self.assertEqual(stages[-2:], ["reconciled", "ready"])
            self.assertEqual(stages.count("batch_committed"), 5)
            self.assertEqual(read("index"), previous)
