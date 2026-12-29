"""Publish a validated pair as one directory under the job's exclusive lock."""
import ctypes
import errno
import json
import os
import sys

from .corpus import SOURCE_FILES
from .recovery import RecoveryError, runtime_versions
from .tracing import fingerprint
from .vector import VectorRetriever, sha256_file


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _rename_exclusive(source, target):
    # os.rename can replace an empty directory. Ask the kernel to reject
    # even a target created between our check and the rename.
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(source), os.fsencode(target)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(src, dst, 4)  # RENAME_EXCL
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, src, -100, dst, 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise RecoveryError("exclusive_rename_unavailable")
    if result:
        code = ctypes.get_errno()
        if code in (errno.EEXIST, errno.ENOTEMPTY):
            raise RecoveryError("publication_conflict")
        if code == errno.EXDEV:
            raise RecoveryError("cross_device")
        raise OSError(code, os.strerror(code))


def _snapshot(directory, trace, flush=False):
    if directory.is_symlink() or not directory.is_dir():
        raise RecoveryError("publication_conflict")
    info = directory.stat()
    if info.st_dev != directory.parent.stat().st_dev:
        raise RecoveryError("cross_device")
    files = {}
    for item in directory.iterdir():
        if (item.name not in ("vector_meta.json", "vector_index.npz") or item.is_symlink()
                or not item.is_file() or item.stat().st_nlink != 1):
            raise RecoveryError("publication_conflict")
        if flush:
            with item.open("rb") as stream:
                os.fsync(stream.fileno())
        files[item.name] = sha256_file(item)
    if flush:
        _sync_directory(directory)
    # Rename preserves directory identity. A copied pair from a different
    # job must not be mistaken for this job's interrupted publication.
    return fingerprint([info.st_dev, info.st_ino, files, runtime_versions(),
                        trace.context["job_id"], trace.context["code_sha256"],
                        trace.context["corpus_sha256"], trace.context["embedding_settings_sha256"]])


def _intent(db):
    for payload, in db.execute("SELECT payload FROM events ORDER BY seq DESC"):
        event = json.loads(payload)
        if event["stage"] == "publish_intent":
            return event["artifact_sha256"]
    return None


def publish(job, trace, corpus, model, pages):
    ready = job / "ready"
    reconcile = os.path.lexists(ready)
    if reconcile:
        trace.emit("reconcile")
        intent = _intent(trace.db)
        if not trace.resuming or not intent:
            raise RecoveryError("publication_conflict")
        candidate = ready
    else:
        candidate = job / (".staging-" + trace.context["attempt_id"])
        candidate.mkdir(mode=0o700)
        VectorRetriever.build_and_save(corpus, candidate, pages, model, trace=trace, checkpoint=True)

    trace.emit("validation")
    before = _snapshot(candidate, trace, flush=not reconcile)
    if reconcile and before != intent:
        raise RecoveryError("publication_conflict")
    # The existing loader requires both files and validates matrix checksum,
    # chunk order, model, tokenizer and corpus against the current inputs.
    checked = VectorRetriever.load(candidate, corpus, pages, model)
    if fingerprint([sha256_file(corpus / name) for name in SOURCE_FILES.values()]) != trace.context["corpus_sha256"]:
        raise RecoveryError("corpus_changed")
    if not reconcile:
        trace.emit("publish_intent", artifact_sha256=before)
    if _snapshot(candidate, trace) != before:
        raise RecoveryError("artifact_changed")

    if reconcile:
        trace.context.update(reused_chunks=len(checked.chunk_meta),
                             model_sha256=checked.embedder.model_sha256,
                             tokenizer_sha256=checked.embedder.tokenizer_sha256)
        trace.emit("reconciled")
    else:
        _rename_exclusive(candidate, ready)
    _sync_directory(job)
    trace.emit("ready", pages=len(pages), chunks=len(checked.chunk_meta))
    return ready
