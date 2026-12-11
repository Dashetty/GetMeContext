# Evaluation harness

Claims about retrieval quality and refusal behaviour are only worth what you can
measure. This directory turns the README's assertions into numbers.

```
 eval/
  golden.json          questions over the generated fixtures (CI)
  golden-library.json  questions over the real library in data/library
  metrics.py           pure functions: recall@k, MRR, citation validity, percentiles
  runner.py            builds an index, runs both suites, prints/seeds a report
  report.json          last fixture run (evidence, not input)
  report-library.json  last real-library run
  corpus/
    build_corpus.py    generates the fixtures (fake documents, no third-party text)
    *.pdf              the generated fixtures, committed so runs are reproducible
```

Two corpora, because they answer different questions. The generated fixtures run
in CI with no key, no network, and no quota. The real library (`data/library`)
is what produces numbers worth quoting.

## Two suites

**Retrieval** — for each answerable question, the page that contains the answer
must appear in the top *k* hits. Reports `recall@k`, `MRR`, and `hit@1`. Measures
the index, not the model, and runs with no API key.

**Answers** — the full pipeline. Reports:

| Metric | Question it answers |
| --- | --- |
| `refusal_accuracy` | Does it refuse the unanswerable ones *and* answer the answerable ones? |
| `fact_recall` | Does the expected key fact actually appear in the answer? |
| `cited_expected_page` | Does it cite the page that contains the fact, not merely some page? |
| dangling citations | Does every `[n]` resolve to a source that was really retrieved? |
| `latency_p50/p95` | How long does a user wait? |

`refusal_accuracy` is deliberately two-sided. A system that refuses everything
scores 100% on refusals alone, so the metric only counts a refusal as correct on
an unanswerable question, and a non-refusal as correct on an answerable one.

## Running it

```bash
# retrieval only, no API key, no cost (fixtures)
python -m eval.runner --embedder local

# production numbers on the real library (spends embedding + generation quota)
python -m eval.runner --golden eval/golden-library.json \
    --library-dir data/library --embedder gemini --live

# fail the build if quality regresses
python -m eval.runner --embedder local --min-recall 0.9
```

`--json` prints the report, `--json-out PATH` writes it.

The index is cached per embedder under `.cache/eval/<embedder>` and ingestion is
content-addressed, so a second run makes **zero** embedding calls. Pass
`--fresh` to discard it. Evaluation never touches `data/index`.

### Embedders

| Name | What it is | Use |
| --- | --- | --- |
| `local` | chromadb's bundled ONNX MiniLM, 384-d | full retrieval run offline, no key |
| `gemini` | the production embedder | the numbers you quote |
| `hash` | word-hash vectors | CI: proves the harness runs, measures nothing semantic |

The `hash` embedder exists on purpose. A metric that always reports 100% proves
nothing, so CI runs the harness with a deliberately weak embedder and asserts
that the pipeline still executes and that the floor holds. The gap between
`hash` (~68% recall@5) and `local`/`gemini` (100%) is evidence that the metric
discriminates rather than rubber-stamping.

## What the fixture numbers do and do not prove

The corpus is two generated 8-page documents. The facts are stated verbatim, and
`top_k=5` out of 16 pages is generous. A perfect score here means the pipeline
is wired correctly and has not regressed — **it is not a claim about hard real-world
documents**. Run `--embedder gemini --live` against your own PDFs and your own
questions for the number worth putting on a résumé.

Fixtures are generated rather than downloaded so the repository contains no
third-party content and every expected page can be checked mechanically:
`tests/test_eval.py::test_golden_expectations_point_at_real_pages` re-reads each
expected page from the PDF and asserts the fact is really there. A golden set
that drifts from its corpus fails the build instead of quietly inflating scores.

## A bug this harness found in itself

The first live run reported `fact_recall: 89%`. Both "misses" were correct
answers — `a 24-hour block` scored as absent against the fact `24 hour block`.
The model was right; the substring comparison was wrong. `normalise_text()` now
folds hyphenation and punctuation before comparing, and
`test_fact_present_tolerates_hyphenation` pins the behaviour. Worth remembering
when a metric disagrees with reality: check the metric first.

## Rate limits, measured rather than guessed

Ingesting the real 236-chunk library failed with `429 RESOURCE_EXHAUSTED`. The
message was specific: `embed_content_free_tier_requests, limit: 100`. The trap is
that the batch size is also 100, which makes the limit *look* like requests when
it is actually **texts per minute** — so 100 chunks succeeded and the 101st
failed, which is exactly the point where the first three-file ingest died.

`GeminiEmbeddings` now parses the `retryDelay` the API returns (both the
structured and the prose form), waits, and retries up to four times; a 400 is
not retried, because waiting cannot fix it. On the real library the run logs two
waits (3s, then 60s) and then completes. The behaviour is pinned by
`tests/test_embeddings.py` with an injected sleeper, so the tests do not actually
sleep.
