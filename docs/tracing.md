# Inspect a search or indexing job locally

Increment 2 adds explicit recovery for new local indexing jobs on macOS and
Linux. Each batch of up to 16 chunks becomes reusable when SQLite commits the
vectors, row range, chunk fingerprint, checksum, progress and event together.
A computed batch alone is not durable. Increment 3 publishes the validated
index as a single directory. Use the returned index_dir only after success.

Use the README environment and the pinned local model. Put model.onnx and
tokenizer.json in the model directory. Keep job files outside the repository.

```sh
export HF_HUB_OFFLINE=1
work=$(mktemp -d)
model=.model_cache/bge-small-en-v1.5
python -m retrieval.cli index-job --corpus-dir inputs/corpus --model-dir "$model" \
  --work-dir "$work/jobs" --trace-file "$work/index.jsonl"
# For a single job in this fresh workspace
python -m retrieval.cli job-status --job-dir "$work"/jobs/*
python -m retrieval.cli retrieve --corpus-dir inputs/corpus --method bm25 \
  --query "bid security" --trace-file "$work/search.jsonl"
```

The new command prints its job directory on stderr before processing. Only a
successful reload and validation produces a ready result on stdout. Use its
index_dir with retrieve --index-dir. Existing index and evaluate commands
retain their old behavior. Never point a rebuild at the accepted index.

The local trace.sqlite database now also contains embeddings. Keep it private. Use job-status with
--trace-file and a new filename to export it again. An incomplete timeline can
indicate a running or interrupted process. If storage fails, the last durable
event may predate the error. Search traces exist in memory until JSONL export.
Export errors warn on stderr and leave the operation outcome unchanged.

Events contain UTC time, cumulative milliseconds, job and attempt IDs, stage,
fingerprints, ordinal source numbers in SOURCE_FILES order, cumulative pages,
batch counts and safe failure details where applicable. They omit document
and query text, raw exceptions, credentials and local paths. Treat traces as
private operational data. Ordinary CLI output still includes queries or paths
and external libraries can write diagnostics to stderr. Do not share raw logs.
Use trusted local job folders only.

## Switch to a validated replacement

Keep queries on the current index and its matching corpus while building.
Use index-job with a separate local work directory. If the PDFs changed, keep
the original corpus intact and use a separate copy for the new job. The reader
checks that the selected PDFs match the index.

The writer assembles both files inside a private .staging-<attempt> directory.
It flushes them and the directory, reloads them with the existing validator,
records a fingerprint in SQLite and rechecks the files. A single same-filesystem
rename creates ready/ without replacing any existing destination. The writer
flushes the job directory before recording success. No active pointer changes.
To switch explicitly, use the returned index_dir and the matching corpus:

```sh
# Single successful job from the example above
python -m retrieval.cli retrieve --corpus-dir inputs/corpus --model-dir "$model" \
  --index-dir "$work"/jobs/*/ready --method vector --query "bid security"
```

For rollback, select the previous index and corpus again. Never serve the
staging directory. Failed attempts can leave private staging files in the job.
Resume uses a fresh staging directory or revalidates an already renamed pair.
If the process died after rename but before recording success, index-resume
requires the saved fingerprint, original directory identity, files, runtime,
code and inputs. It verifies the index without re-embedding. A conflicting
destination remains untouched. Start a new job for incompatible older code.

Requires trusted local storage supporting directory locks, directory fsync
and exclusive directory rename (macOS renamex_np or Linux renameat2).
Unsupported filesystems fail closed. These checks cover process interruption,
not hardware power-loss behavior or a distributed deployment.

## Resume an interrupted job

Use the directory printed by index-job. Check the committed chunk count and
correct the cause of failure first. In the single-job example above, run the
following only if interrupted after checkpoint planning.

```sh
python -m retrieval.cli index-resume --job-dir "$work"/jobs/* \
  --corpus-dir inputs/corpus --model-dir "$model" --trace-file "$work/resume.jsonl"
```

Resume has the same job ID and a new attempt ID. It re-reads the PDFs, loads
the model and reconstructs the chunk plan. It verifies the complete saved
prefix before encoding missing batches. The final reused_chunks count reports
how many embedding rows were skipped. The JSONL export includes every attempt
and omits the vectors. A local directory lock excludes other writers and the
OS releases it on process exit. Use trusted local storage with POSIX locking.

A failed, uncommitted batch can run again. There is no automatic retry. Restore
the original inputs, code and runtime after a mismatch or start a new job.
Legacy jobs, missing plans and damaged checkpoints require a new job. Completed
jobs cannot resume. The original index command does not create checkpoints.

## Increment 3 verification

On macOS, the offline suite passed 53 tests with no skips, including eight
publication regressions. Use the full-suite command below. The tests cover
directory conflicts, aliases, a simulated cross-device destination, flush
failure, changes after validation and real process interruptions.

A separate CLI reader reproduced the previous vector search byte for byte
during a partial write, during rejected and successful validation, and after
publication. The failed validation exposed no ready directory. Exiting right
after the rename left a loadable pair. Recovery refused changed metadata,
then revalidated the original pair without re-encoding or renaming it again.

Clean and resumed jobs matched the prior uninstrumented local rebuild exactly
for matrices, metadata and all 36 development results. The accepted index
reproduced every frozen result. The fresh-build comparison to the frozen index
still has the two score differences documented under Increment 1. Exact
fresh-build score parity remains open. No benchmark or holdout changes.

## Increment 2 verification

```sh
HF_HUB_OFFLINE=1 RETRIEVAL_TEST_MODEL="$model" python -m unittest discover -s tests -v
```

The real restart test needs the local model and skips without the environment
variable. The recorded offline run passed 45 tests with no skips, including
14 recovery tests. Synthetic faults tested rollback, altered inputs and
settings, invalid vectors, missing or corrupt batches and concurrent writers.

The real-model test terminates disposable child processes with os._exit.
An independent counter records encoder input sizes. After commit 2, the first
process had encoded 16 + 16 rows. Resume encoded only 16 + 16 + 8. Before
commit 2, only 16 rows were durable and resume encoded 16 + 16 + 16 + 8.
Both outputs matched the uninterrupted matrix and metadata exactly.

The post-commit restart also matched the original local rebuild across all
36 development results. The two pre-existing vector score differences below
remain relative to the frozen index. Running against that accepted index
matched all frozen rankings, scores and evidence decisions. All 14 protected
files retained their original hashes. No holdout or online inference was used.

## Increment 1 verification

Tested an isolated copy of main at 55677c8 with the tracing changes, Python
3.12.13 and the existing pinned packages. The frozen report used Python 3.11.2.
The two local model file hashes matched vector_meta.json. Tests ran offline.

- Supplied scorer self-test and 31 unittest cases passed, including 12 new
  operational regressions. Synthetic vectors only exercise batch events.
- Checked all 14 hashes in [the baseline manifest](tracing-baseline.json)
  against the original Git tree and local files. Only development data was used.
- On the accepted index, all 12 questions × 3 methods matched the frozen report,
  including the two separately recorded unanswerable questions. All traced
  retrieve stdout matched the original CLI byte for byte. Sufficient@3 remained
  BM25 9/10, vector 8/10 and hybrid 9/10.
- Fresh traced and original uninstrumented builds on this machine had identical
  matrices, metadata and evaluation output. Compared with the accepted index,
  both had a different matrix checksum and two vector score changes at rank 2
  (dev-05 0.716088 → 0.716089 and dev-10 0.737347 → 0.737346). All page orders,
  evidence credits and aggregates matched. The cause of the original versus
  local rebuild difference is unconfirmed. Keep exact fresh-build equivalence
  open for the later recovery milestone. Do not refresh the benchmark.
- Both versions emitted local ONNX telemetry storage and NumPy matrix-product
  warnings. The rebuilt vectors were finite. No warnings were suppressed.
- A missing model returned nonzero and recorded model_load / missing_file.
  A successful job reported 59 pages and 72 chunks in five batches.

Sample timeline excerpt, with elapsed times omitted:

```text
batch_computed chunks=72 batch=4 completed=64
batch_start chunks=72 batch=5 completed=64
batch_computed chunks=72 batch=5 completed=72
write_index
validation
ready pages=59 chunks=72
```

The tracing implementation is original Python using standard-library modules
including sqlite3. It adds no external dependency, hosted service or third-party
tutorial code. Existing dependencies and model remain separately licensed.
