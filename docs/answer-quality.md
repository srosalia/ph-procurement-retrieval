# How often did Document Search deliver a complete, supported answer?

**Two of four answerable questions received a complete, cited draft.**
Both drafts matched the reviewed facts. The system also withheld an unsupported
contract award. The most useful finding is that two questions about the same
budget failed at different steps.

This is a retrospective check of five saved development examples. The two budget
questions overlap. The review key was written with the examples in view.
These counts cannot estimate accuracy on new documents or future model runs.

| Check | Saved model proposals | Drafts shown to the reviewer |
| --- | ---: | ---: |
| Claims matching the reviewed facts | 4/4 | 2/2 |
| Quotes located at the cited source and page | 3/4 | 2/2 |
| Claims supported by a quote in the requested scope | 2/4 | 2/2 |
| Required facts covered, independent of citations | 5/7 | 3/7 |
| Required facts supported by citations | 3/7 | 3/7 |
| Complete answers to answerable questions | 2/4 | 2/4 |
| Complete answers with all claims supported | 2/4 | 2/4 |
| Appropriate refusals on unanswerable questions | 1/1 | 1/1 |

## What happened

- **Deployment.** The [original invitation, PDF page 9](../inputs/corpus/gppb_pbd_bac-gds-2025-004-epa.pdf#page=9)
  says 10 calendar days from receipt of notice. The question specifically
  asks about that invitation. [Bulletin 2, page 1](../inputs/corpus/gppb_sbb2_2024-02.pdf#page=1)
  changes the trigger to issuance. Do not use the draft as a summary of the amended requirement.
- **Conference.** The draft cites [Bulletin 1, page 1](../inputs/corpus/gppb_sbb1_2024-01.pdf#page=1)
  for both the revised date and time, 29 October 2024 at 9 AM.
- **Budget and funding under Section I.** The proposal had the correct amount and
  program but omitted FY 2025. Its amount quotation joined the extracted “W orkers”
  into “Workers”. The application withheld the draft. The evaluator also flagged
  the funding quotation from [page 13](../inputs/corpus/gppb_pbd_bac-gds-2025-004-epa.pdf#page=13).
  That passage exists, but the question asks for Section I on page 9. Page 13
  refers to FY 2024. Fixing whitespace alone would leave the scope and year unresolved.
- **Short budget question.** None of the selected passages contained the amount.
  Declining was reasonable given that context. It still counts as an end-to-end
  miss because the corpus contains the answer.
- **Award.** The four documents do not establish a winner or final award price.
  The model explicitly declined even though the invitation budget was present.

Of three questions with no displayed answer, one was unanswerable, one lacked
retrieved evidence and one failed validation. Only the first earns corpus-level
refusal credit. The first two were explicit model abstentions. A validation
block or execution error cannot earn correct-refusal credit.

## Scoring and limits

The [review key](../diagnostics/answer_rubric.json) lists required facts, source
anchors and reviewed claim wordings. The seven facts are the deployment duration,
conference date and time, Section I amount, program and year, and the amount
requested again in the short question. Repeated claims cannot add coverage.
Both deployment and conference answers are assessed in the named source's scope.

Accuracy uses reviewed statements matched after case and whitespace normalization.
New wording receives no automatic credit and needs review, even if it is a valid
paraphrase. This is an auditable regression check, not a general semantic grader.
A quote must occur in the retrieved passage and contain the required source
anchor for each fact. The released draft must also link its numbered claim to
the correct PDF path and physical page. Completeness counts unique required
facts, with zero credit for withheld answers on answerable questions. The
fully supported measure also requires all claims and citations to pass.

## Reproduce offline

Use the project's pinned environment and cached BGE model. The tool recomputes
hybrid retrieval, verifies replay fingerprints and PDF anchors, and compares
each saved proposal with the output of the existing application checks.
It never invokes the Swift helper or a hosted provider. No tuning or holdout
run is involved. The 14 protected file hashes are checked before and after.

```sh
export HF_HUB_OFFLINE=1
export RETRIEVAL_TEST_MODEL=.model_cache/bge-small-en-v1.5
out=$(mktemp -d)
python -B -m diagnostics.answer_quality --model-dir "$RETRIEVAL_TEST_MODEL" > "$out/report.json"
cmp docs/answer-quality.json "$out/report.json"
python -B -m unittest discover -s tests -p test_answer_quality.py -v
```

[Per-case results and counts](answer-quality.json) · [Saved examples](../answers/examples/)
