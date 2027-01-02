# How quickly can a reviewer find enough evidence?

Hybrid found enough evidence on the first page for 7 of 10 answerable questions.
Keyword search did so for 5. By the third page, both reached 9. This small
development sample supports keeping keyword search as a fast baseline and
testing hybrid for workflows where reviewers usually open only one page.

| Method | Enough by 1 | By 2 | By 3 | First page has any evidence | MRR@3 | Median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 5/10 | 8/10 | 9/10 | 7/10 | 0.783 | 0.36 ms | 0.47 ms |
| Vector | 7/10 | 7/10 | 8/10 | 8/10 | 0.800 | 9.01 ms | 11.82 ms |
| Hybrid | 7/10 | 8/10 | 9/10 | 9/10 | 0.900 | 9.44 ms | 11.21 ms |

## What went wrong?

The table shows the first rank where the evidence was sufficient in the
full 59-page ranking. The evaluated cutoff stays at three.

| Question | Required evidence | BM25 | Vector | Hybrid |
| --- | --- | ---: | ---: | ---: |
| dev-07 · Can work be subcontracted? | Bidding document PDF page 14, clause 7.1 | 20 | 5 | 8 |
| dev-01 · What are the approved budget and funding source? | Same PDF, page 9 | 2 | 4 | 1 |

These four method-question misses all had zero annotated pages in the first
three. Both required pages were indexed. Increasing the cutoff to four would
have captured the budget page for vector search, but would still have missed
the subcontracting page for every method. The ranks alone cannot establish
why. A useful separate experiment would compare everyday phrases such as
“farm out” with formal procurement terms on new examples.

A useful page can also be incomplete. For dev-09, hybrid found an annotated
page first but had to reach the third result to complete an accepted evidence set.
The two unanswerable questions (dev-11 and dev-12) returned ranked pages.
They count toward latency only. This experiment does not measure refusal,
answer generation or factual accuracy.

## Reproduce the measurements

From the repository root, use the existing requirements and the approved
model.onnx and tokenizer.json in one local folder. The command reads the
accepted index, fixed development split and supplied scorer. It writes JSON
to stdout. Use a new temporary destination for each run.

```sh
out=$(mktemp -d)
HF_HUB_OFFLINE=1 python -B -m diagnostics.development \
  --model-dir .model_cache/bge-small-en-v1.5 --repeats 10 > "$out/results.json"
```

- The evaluator verifies all 14 protected hashes before and after analysis.
  It compares all 36 top-three rankings, six-decimal scores, evidence decisions
  and aggregates with the saved development results. Every timed query and
  full-ranking diagnostic must also reproduce its accepted top three.
- Hit means at least one annotated page. MRR@3 averages the reciprocal of
  the first hit rank, assigning zero when there is no hit in the first three.
  Sufficiency requires a whole accepted set of source and physical page pairs.
  Alternative sets receive equal credit. The frozen scorer checks each prefix.
- The recorded run used macOS arm64 and Python 3.12.13. Shared setup took
  2.78 seconds for all methods combined, including PDF extraction, model
  loading and validation. This is a single observation, not a cold-start
  distribution. After quality checks and one untimed pass, ten sequential
  passes over all 12 questions produced 120 samples per method. Method order
  rotated. Timings use a monotonic clock around top-three retrieval only,
  including query embedding and fusion where applicable. They exclude scoring,
  setup, CLI startup, network and UI. The median uses both central values and
  p95 uses nearest rank. These are local observations, not service guarantees.
- Existing ONNX telemetry storage and NumPy matrix-product warnings recurred.
  All returned scores were finite. No changes were made to ranking or scoring.

[Per-case evidence ranks and raw nanosecond samples](development-diagnostics.json) ·
[Accepted development results](../dev_results.json)
