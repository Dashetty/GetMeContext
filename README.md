# GetMeContext

**Ask questions across your PDFs — from the web UI or from any MCP client — and get answers grounded in the source, with page-level citations.**

[![CI](https://github.com/Dashetty/GetMeContext/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/Dashetty/GetMeContext/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-2.x-6E56CF.svg)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## What it is

One persistent library of PDFs, two front ends:

| Interface | How you use it | Talks to the library via |
|-----------|----------------|--------------------------|
| **Streamlit app** (`app.py`) | Upload PDFs, chat, read citations | `getmecontext.library` |
| **MCP server** (`getmecontext/mcp_server.py`) | Claude Desktop, Zed, MCP Inspector | the same object, same index |

Ingest a folder once with the CLI, then ask about the same documents from your
editor's AI agent and from the web UI. There is **one** library, not one index
per browser tab.

The defining constraint: when the documents do not contain the answer, it says
so — `The answer is not available in the uploaded document.` — instead of
inventing one.

## Why this exists

Most "chat with your PDF" demos stop at a similarity search and a prompt. This
one treats the retrieval corpus as a real asset:

- **Persistent, shared, rebuildable.** PDFs on disk are the source of truth; the
  vector index is a derived cache you can delete and rebuild.
- **Citations you can verify.** The model sees numbered sources, and `read_page`
  lets it (or you) re-read the original page instead of trusting a chunk.
- **Pages, not chunks, in the context.** Chunks decide *which* pages matter; the
  model is then given those pages whole, from the PDF itself. A chunk is an
  artefact of splitting; a citation is a page. When chunks from one verbose page
  filled the result list, the answering page ranked sixth and the model
  correctly refused a question the corpus did answer.
- **An interface designed for agents, not just humans.** Four MCP tools with
  published input/output schemas, plus a prompt that encodes the refusal
  contract.

## Architecture

```mermaid
flowchart TB
    subgraph ingest[Ingestion — CLI or UI]
        A[data/library/*.pdf] --> B[pypdf: page text + page numbers]
        B --> C[Recursive splitter 1000/200]
        C --> D[Gemini embeddings<br/>retrieval_document]
        D --> E[(Chroma<br/>data/index)]
    end

    subgraph serve[Two interfaces, one library]
        E --> F[getmecontext.library.Library]
        F --> G[Streamlit app]
        F --> H[MCP server]
        H --> I[list_documents]
        H --> J[search_documents]
        H --> K[read_page]
        H --> L[ask_documents]
        H --> M[prompt: grounded_answer]
        H --> N[resources: inventory + page]
    end

    J --> O[Gemini embeddings<br/>retrieval_query]
    O --> E
    L --> P[Numbered context → Gemini → streamed answer]
    P --> Q{Cited?}
    Q -->|yes| R[Return only the cited pages]
    Q -->|no| S[Refusal sentence]
```

**Ingestion** hashes each PDF, so re-ingesting an unchanged file costs *zero*
embedding calls. **Retrieval** embeds the query with Gemini's `retrieval_query`
task type and asks Chroma for the nearest chunks in cosine space.
**Generation** numbers those chunks, so `[2]` in the answer maps
deterministically to one page in the UI.

## MCP surface

Deliberately layered — the model can find out what exists before spending a
generation call:

| Kind | Name | Input → Output | Why it exists |
|------|------|----------------|---------------|
| Tool | `list_documents` | — → `LibraryInventory` | So no file name is ever guessed. Costs no model or embedding calls. |
| Tool | `search_documents` | `query, limit, document?` → `SearchResults` | Cheap retrieval with page-level citations. |
| Tool | `read_page` | `document, page` → `PageContent` | Verifies a citation against the original PDF. |
| Tool | `ask_documents` | `question, limit` → `Answer` | The only tool that spends a generation call; returns `refused: true` when unsupported. |
| Prompt | `grounded_answer` | `question, document?` | Spells out the search → verify → answer workflow. |
| Resource | `library://documents` | JSON inventory | Application-loaded context. |
| Resource | `library://{document}/page/{page}` | Page text | Pages as addressable resources. |

Tool results are Pydantic models, so clients get `structuredContent` with real
fields (`page`, `score`, `refused`) rather than prose to regex.

> **Client support:** Claude Desktop and the MCP Inspector render tools, prompts,
> *and* resources. Zed currently supports tools and prompts only — nothing above
> depends on resources, so the server works fully there.

## Quick start

```bash
git clone https://github.com/Dashetty/GetMeContext.git
cd GetMeContext

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # add GOOGLE_API_KEY (free: https://aistudio.google.com/app/apikey)
```

Put your PDFs in `data/library/` (or point the CLI at any folder) and ingest:

```bash
python -m getmecontext.cli ingest data/library
python -m getmecontext.cli list
python -m getmecontext.cli search "revenue guidance" --k 3
python -m getmecontext.cli ask "What did they say about risk?"
```

Then pick an interface:

```bash
python -m streamlit run app.py     # web UI
```

### Connect Claude Desktop

`~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) or
`%APPDATA%\Claude\claude_desktop_config.json` (Windows):

```json
{
  "mcpServers": {
    "getmecontext": {
      "command": "/absolute/path/to/GetMeContext/.venv/bin/python",
      "args": ["/absolute/path/to/GetMeContext/getmecontext/mcp_server.py"],
      "env": { "GOOGLE_API_KEY": "your_key_here" }
    }
  }
}
```

Restart Claude Desktop; the tools appear under the connector menu.

### Connect Zed

In `settings.json`:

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

### Inspect it

```bash
GMC_MCP_TRANSPORT=streamable-http python -m getmecontext.mcp_server   # http://127.0.0.1:8000/mcp
npx @modelcontextprotocol/inspector
```

## Configuration

Every setting comes from the environment, `.env`, or Streamlit secrets.
Relative data paths resolve against the **project root**, so an MCP host can
launch the server from any working directory.

| Variable | Default | Purpose |
|----------|---------|---------|
| `GOOGLE_API_KEY` | — | **Required.** Gemini API key |
| `GOOGLE_LLM_MODEL` | `gemini-3.5-flash-lite` | Chat model (highest free-tier quota) |
| `GOOGLE_LLM_FALLBACKS` | `gemini-3.1-flash-lite,gemini-2.5-flash-lite` | Tried in order on 429/404 |
| `GOOGLE_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Embedding model |
| `GMC_LIBRARY_DIR` | `data/library` | Where the source PDFs live |
| `GMC_INDEX_DIR` | `data/index` | Where the Chroma index lives (derived) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Chunking |
| `TOP_K` | `5` | Chunks retrieved per question |
| `CONVERSATION_WINDOW` | `3` | Previous turns used to rewrite follow-ups |
| `CHROMA_COLLECTION` | `gmc_library` | Collection name |
| `GMC_MCP_TRANSPORT` | `stdio` | `stdio` or `streamable-http` |
| `GMC_MCP_HOST` / `GMC_MCP_PORT` | `127.0.0.1` / `8000` | HTTP transport binding |
| `MAX_UPLOAD_MB` | `50` | Per-file upload limit |
| `LLM_TEMPERATURE` | _(unset)_ | Optional; unset uses provider defaults |

## Design decisions

- **The PDFs are the truth; the index is a cache.** `rebuild` re-derives
  everything from the files, and `read_page` reads the original PDF rather than
  stitching overlapping chunks, so a citation can always be checked.
- **Ingestion is content-addressed.** Files are hashed, so re-ingesting an
  unchanged PDF makes no embedding calls; a changed PDF replaces its own chunks.
- **Progressive disclosure in the tool surface.** Four small tools beat one
  `ask` tool: the model can list, search, and verify cheaply before spending a
  generation call.
- **Citations are structural, not cosmetic.** Context is numbered before the
  model sees it, and only the sources the answer actually cites are reported —
  so the citation panel is a claim you can audit.
- **Model fallbacks instead of model roulette.** The primary model is the
  highest-quota free one, with ordered fallbacks on quota/retirement errors. The
  default is *not* a `-latest` alias, which would silently change mid-demo.
- **One typed error hierarchy.** `PDFLoadError`, `LibraryError`,
  `ConfigurationError`; provider quota/key/model errors are classified once and
  reused by the UI, the CLI, and the MCP server.
- **Untrusted arguments are treated as untrusted.** Document names come from a
  language model, so anything that would escape the library directory is
  rejected.
- **Env-independent paths.** Config resolves relative paths against the project
  root because MCP hosts control the working directory.
- **No knob that does nothing.** `temperature` is omitted unless explicitly set,
  since current Flash-Lite models use fixed sampling and ignore it.

## Project structure

```
GetMeContext/
├── app.py                      # Streamlit UI over the shared library
├── getmecontext/
│   ├── config.py               # Typed settings: env → secrets → defaults
│   ├── pdf.py                  # Page extraction, page_count, read_page_text
│   ├── chunking.py             # Recursive splitter that keeps page metadata
│   ├── embeddings.py           # Asymmetric Gemini embeddings
│   ├── library.py              # Persistent corpus: ingest/search/read/rebuild
│   ├── rag.py                  # Condense → retrieve → prompt → stream + fallbacks
│   ├── mcp_server.py           # MCP tools, prompt, and resources
│   ├── cli.py                  # ingest / list / search / ask / stats / rebuild
│   ├── errors.py               # Typed errors + provider error classification
│   └── helpers.py              # Upload signatures, transcripts, summaries
├── tests/                      # pytest suite (offline: no API key needed)
├── eval/                       # Golden-set evaluation harness
│   ├── golden.json             # 19 questions over generated fixtures (CI)
│   ├── golden-library.json     # 15 questions over the real library
│   ├── corpus/                 # Generated PDF fixtures (build_corpus.py)
│   ├── metrics.py              # recall@k, MRR, citation validity, percentiles
│   └── runner.py               # python -m eval.runner
├── data/library/               # Source PDFs (yours)
├── data/index/                 # Derived Chroma index (gitignored)
└── .github/workflows/ci.yml    # Ruff + pytest + eval on every push
```

## Evaluation

Claims below come from `python -m eval.runner`, not from prose. Both corpora are
committed, so every number can be reproduced.

**Real library** (83 pages: an HR handbook, the RAG paper, RFC 8259):

| Metric | Value |
|--------|-------|
| retrieval `recall@5` | 100% (12/12) |
| retrieval `MRR` | 0.917 |
| retrieval `hit@1` | 83.3% |
| `refusal_accuracy` | **100%** (12 answered, 3 correctly refused) |
| `fact_recall` | 100% |
| `cited_expected_page` | **100%** |
| dangling citations | none |
| latency p50 / p95 | **2.58s / 4.08s** |

```bash
python -m eval.runner --golden eval/golden-library.json \
    --library-dir data/library --embedder gemini --live
```

**Synthetic fixtures** (16 pages, used by CI so it needs no key and no network):

| Metric | `hash` (CI smoke) | `local` (ONNX MiniLM) | `gemini` |
|--------|------------------|----------------------|----------|
| `recall@5` | 68.4% | 100% | 100% |
| `MRR` | 0.487 | 1.000 | 1.000 |
| `refusal_accuracy` | — | — | 100% |

Three things worth being precise about:

- **`refusal_accuracy` is two-sided.** A system that refuses everything would
  score 100% on refusals alone, so a refusal only counts as correct on an
  unanswerable question, and a wrong refusal on an answerable one is a failure.
  The three absent facts (stock ticker, CEO name, citation count) are verified
  absent from the corpus before being used.
- **The weak-embedder column is deliberate.** A harness that can only print
  100% measures nothing, so `hash` shows the same metric failing. MRR 0.917 on
  the real corpus is the non-trivial number.
- **The harness found two of its own bugs.** First a false `fact_recall` of 89%
  (`24-hour block` vs the fact `24 hour block`) — the model was right, the
  substring match was wrong. Then, on the real library, a 429 revealed that the
  free tier meters embeddings **per text**, so ingesting 236 chunks needs ~3
  quota windows; the embedder now honours the API's `retryDelay` instead of
  failing. Details in [`eval/README.md`](eval/README.md).

Golden expectations are checked against the documents themselves:
`test_golden_expectations_point_at_real_pages` re-reads each expected page and
fails the build if the fact is not on it.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The suite is fully offline:

- a deterministic hash embedder replaces Gemini;
- a fake `PdfReader` provides page text;
- the MCP server is exercised through an **in-memory client** (`Client(mcp)`),
  with no subprocess and no port;
- generation is stubbed, so tests assert citation filtering and the refusal path
  without spending API quota.

> On NTFS or network mounts where console scripts lose their executable bit, use
> `python -m pytest` and `uvx ruff check .`.

## Limitations & roadmap

- **No OCR.** Scanned/image-only PDFs are rejected with a clear message.
- **Similarity-only retrieval.** No reranker or MMR yet; fine for a few hundred
  chunks, weak past a few thousand. `hit@1` of 83% on the real corpus is where a
  reranker would earn its place.
- **Ingestion is rate-limit bound.** The free embedding tier meters ~100 texts
  per minute, so a 250-chunk library takes a couple of minutes of paced retries.
  It completes unattended, but it is not instant.
- **The golden set is small.** 15 questions over 83 pages proves the pipeline
  and catches regressions; it is not a benchmark. Refusal accuracy against
  plausible-but-absent questions is the number most likely to move first.
- **No auth on the HTTP transport.** Keep `GMC_MCP_TRANSPORT=stdio` unless you
  put something in front of it.
- The Streamlit Cloud deployment shares one library across visitors; the index
  is on an ephemeral filesystem there, so it resets when the app sleeps.

## License

MIT — see [LICENSE](LICENSE).
