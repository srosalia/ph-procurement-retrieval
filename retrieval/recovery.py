"""Single-writer, local POSIX indexing jobs. No remote state or pickled vectors."""
import json
import os
import platform
import sqlite3
from contextlib import closing, contextmanager
from importlib.metadata import version

from .tracing import fingerprint

BATCH = 16
FORMAT = 1


class RecoveryError(ValueError):
    """Only constant error codes are exposed in events."""


@contextmanager
def workspace(job, resume):
    import fcntl

    dbfile = job / "trace.sqlite"
    if resume and (not dbfile.is_file() or dbfile.is_symlink() or dbfile.stat().st_nlink != 1):
        raise SystemExit("Missing or unsafe job database. Start a new job.")
    fd = os.open(job, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Job already running. Wait before resuming.") from None
        for path in (job / "index", job / "index/vector_meta.json", job / "index/vector_index.npz"):
            if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
                raise SystemExit("Unsafe job output. Start a new job.")
        mode = "rw" if resume else "rwc"
        with closing(sqlite3.connect(dbfile.resolve().as_uri() + "?mode=" + mode, uri=True)) as db:
            db.execute("PRAGMA synchronous=FULL")
            if resume:
                try:
                    state = db.execute("SELECT job_id, format, identity FROM progress").fetchall()
                    last = db.execute("SELECT payload FROM events ORDER BY seq DESC LIMIT 1").fetchone()
                except sqlite3.Error:
                    raise SystemExit("Unreadable or legacy job. Start a new job.") from None
                if len(state) != 1 or state[0][:2] != (job.name, FORMAT) or not state[0][2] or not last:
                    raise SystemExit("No compatible checkpoint plan. Start a new job.")
                try:
                    stage = json.loads(last[0])["stage"]
                except (ValueError, KeyError, TypeError):
                    raise SystemExit("Invalid job history. Start a new job.") from None
                if stage == "ready":
                    raise SystemExit("Job already ready. Use its existing index.")
            else:
                db.execute("""CREATE TABLE progress(job_id TEXT PRIMARY KEY, format INTEGER,
                            identity TEXT, committed INTEGER NOT NULL)""")
                db.execute("""CREATE TABLE batches(start INTEGER PRIMARY KEY, stop INTEGER,
                            plan TEXT, checksum TEXT, vectors BLOB NOT NULL)""")
                with db:
                    db.execute("INSERT INTO progress VALUES (?, ?, NULL, 0)", (job.name, FORMAT))
            yield db
    finally:
        os.close(fd)


def _save(db, start, stop, plan, checksum, data):
    db.execute("INSERT INTO batches VALUES (?, ?, ?, ?, ?)", (start, stop, plan, checksum, data))
    if db.execute("UPDATE progress SET committed=? WHERE committed=?", (stop, start)).rowcount != 1:
        raise RecoveryError("checkpoint_corrupt")


def runtime_versions():
    return [platform.python_version(), platform.system(), platform.machine(),
            *(version(name) for name in ("numpy", "onnxruntime", "tokenizers", "pypdf"))]


def encode(trace, embedder, records, chunks, dimension):
    """Validate the complete saved prefix before computing any missing rows."""
    import numpy as np
    from .vector import sha256_embedding_matrix

    db = trace.db
    trace.emit("checkpoint_validation")
    identity = fingerprint({
        "format": FORMAT, "batch": BATCH, "dimension": dimension, "plan": records,
        "runtime": runtime_versions(),
        "inputs": {k: trace.context[k] for k in (
            "job_id", "code_sha256", "corpus_sha256", "model_revision", "model_sha256",
            "tokenizer_sha256", "embedding_settings_sha256", "settings_sha256")},
    })
    saved, committed = db.execute("SELECT identity, committed FROM progress").fetchone()
    if saved is None and not trace.resuming:
        with db:
            db.execute("UPDATE progress SET identity=?", (identity,))
    elif saved != identity:
        raise RecoveryError("checkpoint_mismatch")

    rows = []
    cursor = 0
    for start, stop, plan, checksum, raw in db.execute(
            "SELECT start, stop, plan, checksum, vectors FROM batches ORDER BY start"):
        if (start != cursor or start >= len(chunks) or stop != min(start + BATCH, len(chunks))
                or plan != fingerprint(records[start:stop]) or not isinstance(raw, bytes)
                or len(raw) != (stop - start) * dimension * 4):
            raise RecoveryError("checkpoint_corrupt")
        matrix = np.frombuffer(raw, dtype="<f4").reshape(stop - start, dimension)
        if not np.isfinite(matrix).all() or sha256_embedding_matrix(matrix) != checksum:
            raise RecoveryError("checkpoint_corrupt")
        rows.append(matrix)
        cursor = stop
    if cursor != committed:
        raise RecoveryError("checkpoint_corrupt")

    trace.context["reused_chunks"] = cursor
    trace.emit("checkpoint_verified", completed=cursor, chunks=len(chunks))
    for start in range(cursor, len(chunks), BATCH):
        stop = min(start + BATCH, len(chunks))
        batch = start // BATCH + 1
        trace.emit("batch_start", batch=batch, completed=start, chunks=len(chunks))
        matrix = np.ascontiguousarray(embedder.encode_token_chunks(chunks[start:stop], batch_size=BATCH))
        if (matrix.dtype != np.dtype("<f4") or matrix.shape != (stop - start, dimension)
                or not np.isfinite(matrix).all()):
            raise RecoveryError("invalid_embeddings")
        trace.emit("batch_computed", batch=batch, completed=stop, chunks=len(chunks))
        plan = fingerprint(records[start:stop])
        checksum = sha256_embedding_matrix(matrix)
        trace.emit("batch_committed", batch=batch, completed=stop, chunks=len(chunks),
                   transaction=lambda conn: _save(conn, start, stop, plan, checksum, matrix.tobytes()))
        rows.append(matrix)
    return np.vstack(rows) if rows else np.empty((0, dimension), dtype=np.float32)
