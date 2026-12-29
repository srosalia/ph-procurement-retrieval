"""Local, opt-in operational events. Never pass text, paths or exception messages."""
import hashlib
import json
import sqlite3
import sys
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .corpus import SOURCE_FILES

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def guard_output(path, *sources):
    target = path.resolve()
    for base in (ROOT / "index", ROOT / "inputs", *sources):
        if base and target.is_relative_to(base.resolve()):
            raise ValueError("Protected destination")


def export(events, path, *sources):
    if path is None:
        return
    try:
        guard_output(path, *sources)
        with path.open("x", encoding="utf-8") as out:
            for event in events:
                out.write(json.dumps(event) + "\n")
    except (OSError, ValueError, RuntimeError):
        print("Trace export failed. Use a new writable file outside input and index folders.",
              file=sys.stderr)


class Trace:
    def __init__(self, operation, settings, db=None, job_id=None, resuming=False):
        self.resuming = resuming
        self.db = db
        self.events = []
        self.start = time.monotonic()
        self.stage = "preflight"
        self.context = dict(job_id=job_id or uuid.uuid4().hex, attempt_id=uuid.uuid4().hex,
                            operation=operation, trace_version=1,
                            settings_sha256=fingerprint(settings),
                            code_sha256=fingerprint({
                                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in Path(__file__).parent.glob("*.py")
                            }))
        if db is not None and not resuming:
            db.execute("CREATE TABLE events(seq INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        self.emit("resume" if resuming else "preflight")

    def emit(self, stage, *, transaction=None, **fields):
        self.stage = "checkpoint_write" if transaction is not None else stage
        event = dict(self.context, stage=stage, **fields,
                     timestamp=datetime.now(timezone.utc).isoformat(),
                     elapsed_ms=round((time.monotonic() - self.start) * 1000, 3))
        if self.db is not None:
            with self.db:
                if transaction is not None:
                    transaction(self.db)
                self.db.execute("INSERT INTO events(payload) VALUES (?)", (json.dumps(event),))
        self.stage = stage
        self.events.append(event)

    def inputs(self, corpus):
        hashes = []
        for number, name in enumerate(SOURCE_FILES.values(), 1):
            self.emit("source_start", source_number=number)
            with (corpus / name).open("rb") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(65536), b""):
                    digest.update(block)
            hashes.append(digest.hexdigest())
            self.emit("source", source_number=number, source_sha256=hashes[-1])
        self.context["corpus_sha256"] = fingerprint(hashes)
        self.emit("inputs_verified")

    def failure(self, exc):
        from .recovery import RecoveryError
        if isinstance(exc, RecoveryError):
            code = str(exc)
        elif isinstance(exc, FileNotFoundError):
            code = "missing_file"
        elif isinstance(exc, (OSError, sqlite3.Error)):
            code = "io_error"
        elif isinstance(exc, KeyboardInterrupt):
            code = "interrupted"
        else:
            code = "operation_failed"
        position = {k: self.events[-1][k] for k in ("source_number", "batch", "completed")
                    if k in self.events[-1]}
        action = "Check inputs, model files and workspace, then start a new run."
        if code in ("publication_conflict", "cross_device", "artifact_changed",
                    "exclusive_rename_unavailable"):
            action = "Leave the existing index untouched. Start a new job on supported local storage."
        elif code == "checkpoint_mismatch":
            action = "Restore the original inputs and runtime or start a new job."
        elif self.db is not None and "reused_chunks" in self.context:
            action = "Correct the failure, then use index-resume with the same inputs."
        self.emit("failed", failed_stage=self.stage, error_code=code, **position, next_action=action)


def index_job(args):
    """Build or explicitly resume a local, isolated index."""
    from .recovery import BATCH, workspace
    resume = args.command == "index-resume"
    try:
        job = args.job_dir.resolve() if resume else args.work_dir / uuid.uuid4().hex
        guard_output(job, args.corpus_dir, args.model_dir)
        if not resume:
            job.mkdir(mode=0o700, parents=True, exist_ok=False)
        print(f"Job directory: {job}", file=sys.stderr, flush=True)
        with workspace(job, resume) as db:
            trace = Trace("index", {"batch_size": BATCH}, db, job.name, resuming=resume)
            try:
                from . import vector
                from .corpus import load_corpus_pages
                trace.context.update(
                    model_revision=vector.MODEL_REVISION,
                    embedding_settings_sha256=fingerprint({
                        "batch_size": BATCH, "schema": vector.INDEX_SCHEMA_VERSION,
                        "stride": vector.CHUNK_STRIDE, "limit": vector.MAX_CONTENT_TOKENS,
                        "pooling": vector.POOLING, "normalization": vector.NORMALIZATION,
                    }),
                )
                trace.inputs(args.corpus_dir)
                pages = load_corpus_pages(args.corpus_dir, trace=trace)
                trace.emit("extracted", pages=len(pages))
                from .publication import publish
                output = publish(job, trace, args.corpus_dir, args.model_dir, pages)
            except (Exception, KeyboardInterrupt) as exc:
                trace.failure(exc)
            if args.trace_file:
                export(_history(db), args.trace_file, args.corpus_dir, args.model_dir, job)
    except (OSError, sqlite3.Error, ValueError, RuntimeError):
        raise SystemExit("Job storage unavailable. Check destination and start a new job.") from None
    if trace.stage != "ready":
        last = trace.events[-1]
        raise SystemExit(f"{last['failed_stage']}: {last['error_code']}. {last['next_action']}")
    print(json.dumps({"job_dir": str(job), "index_dir": str(output), **trace.events[-1]}))


def _history(db):
    return [json.loads(row[0]) for row in db.execute("SELECT payload FROM events ORDER BY seq")]


def status(args):
    path = (args.job_dir / "trace.sqlite").resolve()
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            events = _history(db)
            progress = None
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='progress'").fetchone():
                progress = db.execute("SELECT committed, identity FROM progress").fetchone()
        last = events[-1]
        print(f"Job {last['job_id']}")
        attempt = None
        for event in events:
            if event["attempt_id"] != attempt:
                attempt = event["attempt_id"]
                print(f"Attempt {attempt}")
            details = " ".join(f"{k}={event[k]}" for k in
                               ("source_number", "pages", "chunks", "batch", "completed", "failed_stage", "error_code")
                               if k in event)
            print(f"{event['elapsed_ms']:10.3f} ms  {event['stage']} {details}".rstrip())
        if progress and progress[1]:
            print(f"Committed chunks: {progress[0]}")
        if last["stage"] == "failed":
            print(last["next_action"])
        elif last["stage"] != "ready":
            if progress and progress[1]:
                print("Incomplete. If the writer stopped, use index-resume with the same inputs.")
            else:
                print("Incomplete. No checkpoint plan available. If stopped, start a new job.")
    except (sqlite3.Error, ValueError, IndexError, KeyError, TypeError):
        raise SystemExit("Cannot read job history.") from None
    export(events, args.trace_file, args.job_dir)
