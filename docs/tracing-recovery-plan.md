# Document Search: tracing and recoverable indexing plan

Status: proposal only. No implementation, model execution, benchmark rerun, dependency installation, deployment, commit or push performed. Website, email and DNS unchanged.

## Decision and business value

Start with **Document Search**, repository `srosalia/ph-procurement-retrieval`. Confirmed local main and GitHub main at `55677c8d08cff7f3168e663ab517ada6b2b5a35c`; working tree was clean before this planning document. This plan targets that checked-in CLI/indexing baseline. Reconcile any newer accepted collection/UI work with its owner before implementation; do not overwrite separate working copies or silently apply this to another version.

Client-facing goal: when preparing documents for search fails, show where it stopped, preserve the previously usable index, and resume completed work safely. This is operational reliability, not a claim of better retrieval accuracy or demonstrated customer savings.

The current example has four PDFs, 59 pages and 72 embedding chunks. Its small size is enough to demonstrate failure recovery; it is not evidence of large-scale performance. This project uses local ONNX embeddings, not a paid LLM API. Report local processing time and repeated/skipped batches; API cost is not applicable.

## Evidence in current code

- `retrieval/cli.py:64`: `cmd_index()` invokes one full `VectorRetriever.build_and_save()` call; existing command output is machine-readable JSON.
- `retrieval/vector.py:177`: `encode_token_chunks()` already processes batches of 16, but holds completed vectors in memory without a resumable checkpoint.
- `retrieval/vector.py:344`: the build embeds the complete chunk plan, then saves vector_index.npz and vector_meta.json sequentially in the requested directory. A failure between writes can leave an unusable pair. Existing provenance validation correctly rejects mismatches; it does not restore a previous index or resume the build.
- Existing strengths to retain: pinned model/tokenizer fingerprints, corpus hashes, ordered chunk metadata, embedding checksum, deterministic page aggregation and ranking, and BM25 independence from vector/model loading.

## Explicit boundaries

- Freeze all current `inputs/**` (PDFs, development labels and supplied scorer), accepted `index/**`, dev_results.json and dev_comparison_report.md. Freeze BM25, RRF/hybrid/scorer logic, model/tokenizer revision, chunking/query settings, batch size and retrieval tie-breaking.
- Existing retrieval commands must produce unchanged semantic JSON. Tracing must not insert fields into results, alter rankings, or write noise to stdout.
- Do not open, tune on, move, copy into Git or rerun reviewer-only holdout data in this milestone.
- New operational test cases live separately under tests/fixtures/operations; fake embeddings used in fault tests must be labelled as fakes, not reported as retrieval-quality evidence.
- Use temporary output indexes and development result files; never rebuild into the accepted index directory or overwrite accepted results. Add path guards before any work.
- No new model, API key, hosted service, web UI, public deployment, mail, background scheduler, multi-worker runtime or generalized source-adapter project.
- Plan is read-only except this document. Implementation requires its own go-ahead.

A 14-file SHA-256 planning snapshot was saved at `/private/tmp/sinag-tracing-recovery-plan/protected-baseline.json`. Recreate and verify it from the pinned baseline in durable implementation evidence before editing; temporary files are not the sole long-term backup.

## Increment 1 — make a run understandable

Implement an opt-in local trace wrapper for indexing and retrieval. New operational indexing commands introduced here may begin as one-shot builds into an isolated job directory; do not change legacy command defaults.

One logical `job_id` survives resume; each process attempt gets its own `attempt_id`. Record observable events: preflight, document extraction, chunk planning, model load, embedding batch start/commit, validation, ready, failure and resume. Each includes timestamp, parent operation, elapsed duration, progress counts, source/page or batch identifiers, input/settings fingerprints and a safe error code. Index failures must identify the failed stage and a supported next action.

Use SQLite as the local job/event source of truth, exposed as a human-readable status plus optional JSON-lines export. Reuse Python standard-library facilities. Logs omit document/query text, credentials, raw provider responses and unnecessary full local paths. Record code/model/settings versions, not model private reasoning. Trace-export failure must not falsely report indexing success/failure; report it separately from the durable job state. Validate the job workspace is writable before expensive work.

Proposed interface (names to be finalized before implementation):

    python -m retrieval.cli index-job --corpus-dir inputs/corpus --model-dir <cached-model> --work-dir <separate-runs-folder>
    python -m retrieval.cli job-status --job-dir <returned-job-directory>

For an ordinary search, an optional trace-file flag writes diagnostics separately while preserving the current stdout JSON contract. BM25-only commands must still work without importing ONNX or downloading a model.

Review gate: success/failure traces are coherent; privacy sentinel strings never appear in exported logs; legacy stdout and all protected hashes remain unchanged. Failure status is not a substitute for an exception/nonzero process exit.

## Increment 2 — resume committed embedding work

Add a local `index-resume` command. Save each original batch's float32 vectors, row range, chunk fingerprints and completion marker in one SQLite transaction. Keep original batch size/order and padding behavior so resuming does not silently change embeddings. Do not pickle arbitrary Python objects.

Job identity binds corpus content, ordered chunk plan, model/tokenizer fingerprints, embedding settings, operational format version and relevant runtime/code version. At resume, reconstruct/verify the plan and validate vector shapes/checksums before reusing completed batches. Changed inputs/settings or a corrupt checkpoint fail clearly; they are not automatically retried. Offer a new job after the underlying cause is corrected. Apply a single-writer local lock; concurrent attempts on the same job are rejected, with crash-safe lock release on the supported platform.

    python -m retrieval.cli index-resume --job-dir <job-directory> --corpus-dir inputs/corpus --model-dir <same-cached-model>

A terminated process may repeat its current **uncommitted** batch. Promise reuse only for durably committed batches; do not claim exactly-once execution of all work. No blind retries of malformed documents, permission errors, disk-full failures or provenance mismatches. First version uses explicit operator resume rather than automatic orchestration.

Review gate: deterministic interruption after two committed batches leaves 32 of 72 chunks durable; resume encodes the remaining 40. Completed batches are not re-encoded. A crash before a batch commit may redo that batch; a crash after commit must reuse it. Fake-model counters prove call counts; one real cached-model run separately checks integration.

## Increment 3 — expose only a complete index and prove compatibility

Assemble the final matrix and existing-format metadata inside a staging subdirectory within the job workspace. Run the existing strict index/provenance validator. Flush files and atomically rename the complete directory to a new `ready/` directory on the same filesystem. Do not attempt to make two independent file replacements atomic.

The command prints the ready index path, which existing retrieval commands can use through their existing --index-dir argument. No mutable active-index pointer, server switch or legacy-loader migration is needed for this milestone. The accepted index remains available throughout. On startup/resume, reconcile a crash after ready-directory publication but before the job status commit by validating that directory; do not duplicate embedding work. Reject cross-filesystem publication or existing conflicting ready directories. Partial directories are never advertised as ready.

Reuse existing chunking, encoder and validation functions. If necessary, extract a small shared serialization/metadata helper from vector.py so legacy and recoverable builds write the same schema; preserve behavior under existing tests. No ranking/scoring changes.

Compare uninterrupted and interrupted/resumed builds in isolated directories. Matrix checksum, ordered chunk metadata and stable index metadata must match; raw ZIP archive container bytes need not be identical if timestamps differ. Then compare development evaluation semantically: all 36 question-method rankings, scores at existing reporting precision, evidence credit and aggregates unchanged. Do not accept equal headline scores when individual rankings differ. Compare a clean control build against the accepted results too; investigate runtime drift instead of loosening the gate.

Review gate: previous accepted index hashes unchanged, new ready index passes validation, no stale chunks/duplicates, public frozen inputs/results unchanged, no holdout access, and operational acceptance passes.

## Regression and acceptance checklist

1. Existing tests pass unchanged; BM25-only independence preserved.
2. Trace export does not change successful or failed legacy CLI JSON/exit behavior; secret/text sentinels redacted.
3. Interrupted before batch commit: that batch may rerun, earlier committed batches do not.
4. Interrupted after commit: batch reused exactly once in the final matrix.
5. Process killed and restarted: durable progress recovered; no false ready status.
6. Different PDF, tokenization/config, model fingerprint or checkpoint bytes: resume refused with safe error.
7. Corrupt/incomplete batch data: rejected, not silently used.
8. Disk/write failure: clear failed state; accepted index unchanged; resume works after repair.
9. Interrupted after vector-file staging but before metadata: no ready directory; old index still loads.
10. Interrupted after atomic ready publication but before status update: reconcile from validated ready artifact.
11. Second simultaneous writer: rejected without damaging progress.
12. Clean and resumed real cached-model builds have equal matrices/ordered metadata; all 36 development rankings and existing scores/evidence credits unchanged. Runtime/performance observations stay separate from quality metrics.

Tests that inject faults belong to the operational suite and never change the benchmark. Subprocess termination tests must target only disposable child processes and temporary job directories. No API/model downloads during offline acceptance: pre-cache the exact accepted model or report a blocked integration check. Do not claim skipped checks passed.

## Implementation layout and deliverables

Proposed additions: retrieval/operations/trace.py, state.py and index_job.py; tests/test_operations.py and fault fixtures; short operations/recovery documentation. Minimal edits: CLI wiring, optional shared serialization helper and runtime-output ignore rules. Final names may be consolidated to avoid unnecessary modules.

Deliver: three separately reviewable increments, protected-file comparison receipts, regression output, a concise clean-vs-resumed development comparison, sample redacted trace/status, exact setup/run commands, dependency/licence notes and a short change log. Run existing tests, then new operational tests; perform the clean/resumed real-model development comparison once at the final gate, repeating only if fixes affect those results. Do not rerun the holdout.

Planning estimate: about 4–6 focused implementation/review days if the cached model and compatible environment are available. This is an estimate, not a delivery commitment. Review each increment before starting the next.

## Licensing and dependency approach

Write original project code from this specification and official Python/SQLite documentation. Do not copy, translate, adapt or ask an agent to port code/notebooks from agents-towards-production. Add no new third-party runtime dependencies for this milestone. Existing project licence is MIT; retain its notice. Keep existing pinned dependencies/model unchanged, and record/check their applicable notices and model licence before distributing a client package; do not assume the project's MIT licence overrides dependency/model terms.

Python standard-library licensing: https://docs.python.org/3/license.html . SQLite's published terms allow commercial use: https://www.sqlite.org/copyright.html . No LangSmith, Inngest, hosted database or paid account is required. Optional OpenTelemetry/exporter work belongs to a future client need and separate dependency review.

## Two-minute client demonstration

Show a normal search with its source page. Start an isolated indexing job and display progress. Interrupt after two committed batches. Show a clear interrupted status, with the original accepted index still usable. Resume, show completed work reused, validate the ready index and repeat the original search with unchanged results. Open the redacted timeline. Explain: the system records what happened and preserves completed work, so recovery can be inspected rather than guessed.

This demonstrates measured recovery behavior on this corpus. It does not establish better search accuracy, production scale or customer time/cost savings.

## Stopping rule

Complete the milestone only when existing/new tests pass, the real-model development equivalence gate passes, all protected hashes remain unchanged and the failure demo is reproducible. Stop for unexplained ranking/index drift, unavailable cached model, changed protected files, incompatible newer accepted source, an unplanned dependency/licence issue or need for distributed infrastructure. Report blockers and retain failed-run evidence. Do not add frameworks, rerankers, new models, public hosting, a dashboard or fresh accuracy claims to force completion.
