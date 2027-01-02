# Recovering two missing budget answers

The offline answer command now returns the approved **PHP 2,232,000.00** for
both budget questions. When asked for Section I funding, it also cites the
**National Expenditure Program FY 2025**. Review the [invitation on physical
PDF page 9](../inputs/corpus/gppb_pbd_bac-gds-2025-004-epa.pdf#page=9).

| Saved development examples | Original replay | With invitation lookup |
| --- | ---: | ---: |
| Complete, supported answers | 2/4 | 4/4 |
| Supported required facts | 3/7 | 7/7 |
| Delivered claims with supporting citations | 2/2 | 5/5 |
| Appropriate award refusals | 1/1 | 1/1 |

The same five examples informed the fix. These counts describe regression
coverage only. The language model and first-pass search rankings are unchanged.

## What changed

- The shorter question still misses the budget in the first three results.
  After the saved model abstains, the application searches the local corpus
  for a matching invitation paragraph using the complete procurement ID.
- The detailed response still fails exact quotation validation. The lookup
  independently extracts the amount, program and fiscal year from paragraph 1
  of the invitation. Its citation retains the PDF's extracted “W orkers”
  spacing. It never merges the FY 2024 text from page 13 into Section I.
- The returned draft records method `invitation_lookup`, its initial failure
  reason and the actual source page. The replay fingerprint continues to
  identify only the original question and passages. Human review is required.

This secondary path runs after an abstention or quote mismatch. It supports
a narrow English question and invitation format, one explicit identifier,
matching titles and whole peso amounts whose written and numeric forms agree.
It cannot resolve awards, other sections or competing matches. It does not
establish the latest amended amount. Unsupported inputs keep the original
refusal. Valid first-pass drafts and replay integrity checks remain intact.

## Reproduce without generation

Use the existing Python environment and cached BGE files. The first command
below rechecks the [original report](answer-quality.md) before applying the
current answer path. It uses the same review key and scorer for both passes.
The added evidence is checked against the full PDF text separately. No answer
model is invoked. The original diagnostics.answer_quality command still
reproduces the historical baseline.

```sh
export HF_HUB_OFFLINE=1
export RETRIEVAL_TEST_MODEL=.model_cache/bge-small-en-v1.5
out=$(mktemp -d)
python -B -m diagnostics.budget_recheck --model-dir "$RETRIEVAL_TEST_MODEL" > "$out/results.json"
cmp docs/budget-recheck.json "$out/results.json"
python -B -m unittest discover -s tests -p test_budget_recovery.py -v
```

[Inspect both drafts, their original page rankings and citations](budget-recheck.json).
Use the [answer replay instructions](answer-drafts.md) with budget.json or
budget_short.json to try the updated CLI. The table in that earlier guide
describes the original outputs.
