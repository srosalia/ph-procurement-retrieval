# Offline answer drafts with page citations

Use this to review a proposed answer beside the original PDF. The command
reads the four public PDFs and existing index. It does not update either.
There is no hosted model integration or remote fallback.

## Reproduce a saved example

Use the project Python environment and the pinned local BGE model.onnx and
tokenizer.json. Set MODEL to their containing directory. Replay retrieves the
pages again and checks the question, page order, source IDs and selected text
against the saved request fingerprint before using the recorded response.

```sh
export HF_HUB_OFFLINE=1
MODEL=.model_cache/bge-small-en-v1.5
example=answers/examples/deployment.json
question=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["question"])' "$example")
python -B -m answers --model-dir "$MODEL" --question "$question" --replay "$example"
```

Change the example filename to award.json, conference.json, budget.json or
budget_short.json and recompute question. Only use trusted replay files.
The digest checks context consistency, not authorship.

## Generate a new answer on this Mac

The optional Swift helper uses Apple's installed on-device Foundation Models
language model. Tested on macOS 27.3.1 with Swift 6.4.4 and the 27.3 SDK.
Requires compatible hardware, an available local model and a compiler with
the relevant SDK. No API credentials are needed. Compile the bundled source
yourself. The --local argument executes a program, so use only the trusted
binary you just built. Do not commit it.

```sh
work=$(mktemp -d)
swiftc -parse-as-library answers/local.swift -o "$work/answer-local"
python -B -m answers --model-dir "$MODEL" --local "$work/answer-local" \
  --question "How many days does the Invitation to Bid allow for deployment of skilled workers?"
```

To run the tests, point RETRIEVAL_TEST_MODEL at the same folder. The original
retrieval suite also expects the standard local cache location shown above.
The automated answer tests replay captured outputs and simulate helper errors.
They do not invoke Swift.

```sh
RETRIEVAL_TEST_MODEL="$MODEL" python -B -m unittest discover -s tests -v
```

## How to read a result

1. Hybrid search ranks pages using only the question. The generator receives
   the question and one contiguous window of up to 1,500 characters per
   nonempty top-three page. Windows favor overlapping query terms.
2. The model proposes up to three statements with passage numbers and quotes,
   or declines if any requested detail lacks support. The prompt treats the
   documents as data. Embedded instructions remain a risk.
3. Python checks every passage number, quote span after whitespace normalization,
   numbers, simple negation and content words. The application constructs the
   source ID, one-based PDF page, relative document link and citation number.
   The printed page label may differ.
4. A draft always requires human review. Open each page to check meaning,
   exceptions, dates, units and completeness. Matching words cannot prove a
   proposition or rule out contradictory evidence. Truncated context, PDF
   extraction artifacts and conservative checks can cause false refusals.
5. An insufficient_evidence result suppresses all proposed statements and
   citations. The reason distinguishes abstention from failed checks. It does
   not establish that the fact is absent from the entire corpus. A missing
   model, timeout, failed helper or mismatched replay exits nonzero.

## Observed examples

These are five development demonstrations from the local model, not an
independent accuracy benchmark. The JSON files include raw proposals, even
ones rejected by validation. Display the CLI result to reviewers.

| Example | Observed behavior |
| --- | --- |
| Deployment | Draft cites the 10-calendar-day requirement after receipt of notice from the Administrative Division on [PDF page 9](../inputs/corpus/gppb_pbd_bac-gds-2025-004-epa.pdf#page=9). |
| Conference | Draft cites the change to 29 October 2024 at 9 AM in [bulletin 1, page 1](../inputs/corpus/gppb_sbb1_2024-01.pdf#page=1). |
| Award | Model declined to infer a winner or final price from bidding documents. |
| Budget, specific section | Application rejected a quotation that changed the extracted text “W orkers” to “Workers”. The page contains the answer. |
| Budget, shorter question | The model declined. The top three omitted the invitation's budget page. |

The accepted retriever, scoring, benchmarks and indexing code are unchanged.
New answer quality, completeness and refusal rates need separate evaluation.
