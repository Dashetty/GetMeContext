# GetMeContext

**Ask questions across your PDFs and get answers with the page they came from.
If the answer is not in your documents, it says so instead of making one up.**

Works in two places: a web app, and any MCP client (Zed, Claude Desktop, MCP
Inspector). Both read the same document library.

[![CI](https://github.com/Dashetty/GetMeContext/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/Dashetty/GetMeContext/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-2.x-6E56CF.svg)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## The 30-second version

Most "chat with your PDF" demos search a few text chunks, send them to a model,
and hope. You cannot check the answer, and the model happily invents one when
the document says nothing.

This project is built around three rules:

1. **Every answer cites a page you can open.** Not "somewhere in the docs".
2. **If the documents do not contain the answer, it refuses.** The exact
   sentence is `The answer is not available in the uploaded document.`
3. **The refusal and retrieval quality are measured, not claimed.** A golden-set
   harness prints the numbers below, and CI fails if they drop.

## Measured results

Real documents, real Gemini API, 15 questions written against 83 pages
(an HR handbook, the RAG paper, and the JSON spec RFC 8259):

| What is measured | Result |
|---|---|
| Correct page in the top 5 results | **100%** (12/12) |
| Mean reciprocal rank | **0.917** |
| Answer verified on the expected page | **100%** |
| Unanswerable questions correctly refused | **100%** (3/3) |
| Expected key fact present in the answer | **100%** |
| Citations that point at nothing | **0** |
| Answer latency | **2.6s** median, 4.1s at p95 |
| Automated tests | **113**, all offline |

Reproduce any row with `python -m eval.runner --golden eval/golden-library.json --library-dir data/library --embedder gemini --live`.

## What it looks like

**In a web app:** upload PDFs, ask a question, read a streamed answer, and open
the source pages listed underneath.

**In an editor's AI agent:** the same library arrives as four tools, so the
assistant can look up your documents before it answers.

```
you   › What is the probation period at CAM Industrial Services?
agent › (uses search_documents → read_page)
      › New entrants are kept on probation for a minimum period of
      › six months. — Employee-Handbook.pdf, page 17

you   › What is the CEO's salary?
agent › (uses ask_documents → refused: true)
      › The answer is not available in the uploaded document.
```

## How it works

```mermaid
flowchart TB
    A[data/library/*.pdf] --> B[Extract text per page]
    B --> C[Split into chunks, keep page number]
    C --> D[(Chroma index)]

    D --> E[Library: one shared document store]
    E --> F[Streamlit web app]
    E --> G[MCP server]

    G --> H[list_documents]
    G --> I[search_documents]
    G --> J[read_page]
    G --> K[ask_documents]
```

Four ideas do the real work:

- **The PDFs are the truth; the index is a cache.** You can delete the index and
  rebuild it from your files. `read_page` reads the original PDF, so a citation
  can always be checked against the real page.
- **Rank pages, then read them whole.** Chunks are only used to decide *which*
  pages matter. The model then gets those pages in full. A citation is a page,
  not a fragment of one.
- **No answer unless the sources say so.** The prompt, the tool result
  (`refused: true`), and the test suite all enforce the same rule.
- **Only the pages actually cited are shown.** A source list you did not use is
  decoration; this one is a claim you can audit.

## What it exposes over MCP

| Tool | What it does | Why it is separate |
|---|---|---|
| `list_documents` | Lists indexed files, pages, chunks | So the model never guesses a file name. Costs no API call. |
| `search_documents` | Finds relevant pages with scores | Cheap lookup; no generation spent. |
| `read_page` | Returns one page of a PDF | Verifies a citation against the source. |
| `ask_documents` | Answers and cites, or refuses | The only tool that spends a model call. |

There is also one prompt (`grounded_answer`) and two resources
(`library://documents`, `library://{document}/page/{page}`).

Tools return typed objects, so a client receives real fields (`page`, `score`,
`refused`) instead of text it has to parse.

## Quick start

```bash
git clone https://github.com/Dashetty/GetMeContext.git
cd GetMeContext

python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env      # then paste a free key from https://aistudio.google.com/app/apikey
```

Put PDFs in `data/library/`, index them once, then ask:

```bash
python -m getmecontext.cli ingest data/library
python -m getmecontext.cli ask "What is the probation period?"

python -m streamlit run app.py
```

## Connect it to your editor

Zed (`settings.json`):

```json
{
  "context_servers": {
    "getmecontext": {
      "command": "/absolute/path/to/GetMeContext/.venv/bin/python",
      "args": ["/absolute/path/to/GetMeContext/getmecontext/mcp_server.py"],
      "env": { "GOOGLE_API_KEY": "your_key_here" }
    }
  }
}
```

Claude Desktop (`claude_desktop_config.json`, under `mcpServers`) takes the same
three fields.

> Tip: replacing `command`/`args` with
> `"/bin/sh"` + `["-c", "cd /absolute/path/to/GetMeContext && exec .venv/bin/python getmecontext/mcp_server.py"]`
> lets the server read your `.env`, so the key never goes into a config file.
> This also works when the host launches the server from an unrelated directory.

Prefer to poke at the raw protocol?

```bash
GMC_MCP_TRANSPORT=streamable-http python -m getmecontext.mcp_server   # http://127.0.0.1:8000/mcp
npx @modelcontextprotocol/inspector
```

## How this is tested

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The 113 tests run **offline**: no API key, no network, no tokens spent.

- A deterministic hash embedder stands in for Gemini.
- A fake PDF reader supplies page text.
- The MCP server is driven through an in-memory client — no subprocess, no port.
- Generation is stubbed, so citation filtering and the refusal path are tested
  without calling a model.

CI runs lint, tests, and the evaluation gate on every push:

```yaml
- ruff check .
- pytest
- python -m eval.runner --embedder hash --min-recall 0.5
```

That last line is deliberate. A metric that can only print 100% proves nothing,
so CI uses a deliberately weak embedder and asserts a floor. It fails when
retrieval breaks.

## Evaluation harness

`eval/` holds a golden set: each question, plus the page that really answers it.
Every expected page is re-read from the PDF by a test, so the golden set cannot
drift away from the documents.

Two corpora:

- **`eval/corpus/`** — small generated PDFs, used by CI (fast, free, committed).
- **`data/library/`** — your real documents, used for the numbers worth quoting.

Three embedders: `local` (offline), `gemini` (production), `hash` (weak, for CI).

The index is cached per embedder and ingestion is content-addressed, so a repeat
run makes **zero** embedding calls. Pass `--fresh` to rebuild.

Details and honest caveats: [`eval/README.md`](eval/README.md).

## Configuration

Settings come from the environment, `.env`, or Streamlit secrets. Relative
paths resolve against the project root, because MCP hosts choose the working
directory.

| Variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | — | **Required.** Gemini API key |
| `GOOGLE_LLM_MODEL` | `gemini-3.5-flash-lite` | Answer model (highest free quota) |
| `GOOGLE_LLM_FALLBACKS` | `gemini-3.1-flash-lite,gemini-2.5-flash-lite` | Tried in order on quota errors |
| `GOOGLE_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Embedding model |
| `GMC_LIBRARY_DIR` | `data/library` | Your PDFs |
| `GMC_INDEX_DIR` | `data/index` | The index (derived, safe to delete) |
| `TOP_K` | `5` | Pages retrieved per question |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Chunking |
| `CONVERSATION_WINDOW` | `3` | Turns used to rewrite follow-ups |
| `GMC_MCP_TRANSPORT` | `stdio` | `stdio` or `streamable-http` |
| `GMC_MCP_HOST` / `GMC_MCP_PORT` | `127.0.0.1` / `8000` | HTTP binding |
| `MAX_UPLOAD_MB` | `50` | Upload limit |

## Decisions worth asking about

- **Ingestion is content-addressed.** Files are hashed, so re-ingesting an
  unchanged PDF makes zero embedding calls.
- **Untrusted arguments are treated as untrusted.** File names come from a
  language model, so anything that escapes the library directory is rejected.
- **Model fallbacks, not a `-latest` alias.** A silent model change mid-demo is
  a bug; the chain is explicit and ordered.
- **No setting that does nothing.** `temperature` is omitted unless you set it,
  because current Flash-Lite models ignore it.
- **One writer for the index.** The CLI, the web app, and the MCP server all go
  through the same library object, so they cannot disagree about what is indexed.
- **Bugs the harness found.** A wrong substring match scored correct answers as
  misses (`24-hour` vs `24 hour`). A 429 showed the free tier meters embeddings
  per *text*, not per request — the embedder now waits and retries. And testing
  in a real client produced a refusal for a question the documents answer; that
  one was a retrieval bug, fixed by ranking pages before chunks.

## Project structure

```
GetMeContext/
├── app.py                  # Streamlit web app
├── getmecontext/
│   ├── library.py          # Ingest, search, read, rebuild — the shared core
│   ├── rag.py              # Retrieve → prompt → stream, citations, refusals
│   ├── mcp_server.py       # The 4 tools, prompt, and resources
│   ├── cli.py              # ingest / list / search / ask / stats / rebuild
│   ├── embeddings.py       # Asymmetric Gemini embeddings + retry
│   ├── pdf.py              # Page extraction
│   ├── chunking.py         # Splitter that keeps page numbers
│   ├── config.py           # Typed settings
│   ├── errors.py           # Typed errors, provider error classification
│   └── helpers.py          # Upload signatures, transcripts
├── eval/                   # Golden set, metrics, runner
├── tests/                  # 113 offline tests
├── data/library/           # Your PDFs (not committed)
└── .github/workflows/ci.yml
```

## Limitations

- **No OCR.** Scanned PDFs are rejected with a clear message.
- **Similarity search only.** No reranker yet. `hit@1` of 83% is where one would
  pay off on a larger library.
- **Ingestion is rate-limited on the free tier.** ~100 texts per minute, so a
  few hundred chunks takes a couple of minutes of unattended retries.
- **The golden set is small.** 15 questions over 83 pages proves the pipeline
  and catches regressions. It is not a benchmark.
- **No auth on the HTTP transport.** Keep `stdio` unless you put something in
  front of it.

## License

MIT — see [LICENSE](LICENSE).
