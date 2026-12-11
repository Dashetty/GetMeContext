"""GetMeContext MCP server.

Exposes the document library to any MCP host (Claude Desktop, Zed, MCP
Inspector) as four tools, one prompt, and two resources.

Why four tools instead of one ``ask``:

* ``list_documents`` — what exists, so the model does not guess file names;
* ``search_documents`` — cheap, returns citations, no generation cost;
* ``read_page`` — lets the model *verify* a citation against the original PDF
  instead of trusting a chunk;
* ``ask_documents`` — the expensive, grounded synthesis with a refusal path.

That ordering is progressive disclosure: the model spends one tool call to find
out what it is working with before spending a model call to answer.

Design notes
------------
* Nothing is written to stdout. In the stdio transport stdout *is* the wire, so
  logging is pinned to stderr before the SDK configures logging.
* Tool failures raise ``ToolError`` so the model reads an actionable message and
  can retry with better arguments, instead of the call crashing.
* Path-like arguments are untrusted; :class:`getmecontext.library.Library`
  rejects anything that would escape the library directory.

Run it::

    python -m getmecontext.mcp_server                        # stdio (hosts)
    GMC_MCP_TRANSPORT=streamable-http python -m getmecontext.mcp_server
"""

from __future__ import annotations

import functools
import json
import logging
import os
import sys
from pathlib import Path
from typing import Annotated, Any

# Allow `python /abs/path/getmecontext/mcp_server.py` (how MCP hosts launch a
# server): as a script, sys.path[0] is the package directory, so the project
# root has to be added before `getmecontext` can be imported.
if __package__ in (None, ""):  # pragma: no cover - depends on how it is launched
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from getmecontext.config import Settings, get_settings
from getmecontext.errors import ConfigurationError, GetMeContextError, explain_api_error
from getmecontext.library import Library
from getmecontext.rag import REFUSAL_MESSAGE, build_pipeline, cited_sources

# Pin logging to stderr *before* the SDK configures the root logger, which keeps
# stdout clean for the stdio transport.
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
# Third-party INFO chatter (HTTP requests, AFC) is noise in a host's MCP log.
for _noisy in ("httpx", "httpx2", "httpcore", "google_genai", "google.api_core"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

logger = logging.getLogger("getmecontext.mcp")

INSTRUCTIONS = """\
GetMeContext answers questions about a library of PDF documents, always with \
page-level citations.

Workflow:
1. call list_documents to see which documents exist;
2. call search_documents to find relevant passages (cheap, no generation);
3. call read_page to verify a citation in the original document;
4. call ask_documents only when you need a synthesised, grounded answer.

If a question cannot be answered from the library, ask_documents returns the \
exact sentence "The answer is not available in the uploaded document." — relay \
that refusal instead of answering from your own knowledge.
"""

mcp = MCPServer(
    "getmecontext",
    version="3.0.0",
    instructions=INSTRUCTIONS,
    log_level="INFO",
)


# ── output models ───────────────────────────────────────────────────
# Returning a Pydantic model publishes an output schema and puts typed data in
# structuredContent, so a client gets fields rather than prose.


class DocumentSummary(BaseModel):
    name: str = Field(description="File name, e.g. 'handbook.pdf'.")
    pages: int = Field(description="Pages in the PDF.")
    chunks: int = Field(description="Indexed chunks for this document.")
    sha256: str = Field(description="Content hash; changes when the file changes.")
    indexed_at: str = Field(description="UTC timestamp of the last ingestion.")


class LibraryInventory(BaseModel):
    documents: list[DocumentSummary]
    document_count: int
    page_count: int
    chunk_count: int
    library_dir: str
    hint: str | None = Field(
        default=None,
        description="Present when the library is empty, explaining how to fill it.",
    )


class SearchHit(BaseModel):
    document: str
    page: int = Field(description="1-based page number you can pass to read_page.")
    score: float = Field(description="Cosine relevance in [0, 1]; higher is closer.")
    snippet: str = Field(description="Whitespace-collapsed excerpt of the chunk.")


class SearchResults(BaseModel):
    query: str
    hits: list[SearchHit]
    hint: str | None = Field(
        default=None,
        description="Present when nothing matched, suggesting a different query.",
    )


class PageContent(BaseModel):
    document: str
    page: int = Field(description="1-based page number.")
    total_pages: int
    text: str = Field(description="Authoritative text extracted from the source PDF.")


class Citation(BaseModel):
    index: int = Field(description="The bracketed number used in the answer.")
    document: str
    page: int = Field(description="1-based page number.")
    snippet: str


class Answer(BaseModel):
    question: str
    answer: str
    citations: list[Citation] = Field(
        description="Only the sources the answer actually cited, in order."
    )
    refused: bool = Field(
        description="True when the library could not answer the question."
    )


# ── library access ──────────────────────────────────────────────────
@functools.lru_cache(maxsize=1)
def _library() -> Library:
    """Open the shared library once per process."""
    settings: Settings = get_settings()
    if not settings.has_api_key:
        raise ToolError(
            "GOOGLE_API_KEY is not configured, so the library cannot be opened. "
            "Set it in the environment of this MCP server (see .env.example)."
        )
    return Library(settings)


def _wrap(exc: Exception) -> ToolError:
    """Convert a domain error into a message the model can act on.

    A ``ToolError`` that is already actionable is re-raised untouched, so a
    specific message ("GOOGLE_API_KEY is not configured…") is never flattened
    into the generic provider-error text.
    """
    if isinstance(exc, ToolError):
        raise exc
    if isinstance(exc, (GetMeContextError, ConfigurationError)):
        return ToolError(str(exc))
    return ToolError(explain_api_error(exc))


def _row(info: Any) -> DocumentSummary:
    return DocumentSummary(
        name=info.name,
        pages=info.pages,
        chunks=info.chunks,
        sha256=info.short_sha,
        indexed_at=info.indexed_at,
    )


# ── tools ───────────────────────────────────────────────────────────
@mcp.tool()
def list_documents() -> LibraryInventory:
    """List every PDF in the library with its page and chunk counts.

    Call this first: it tells you which documents exist, so no file name has to
    be guessed. Costs no model or embedding calls.
    """
    try:
        library = _library()
        documents = library.documents()
        stats = library.stats()
    except Exception as exc:  # noqa: BLE001 - surfaced as a tool error
        raise _wrap(exc) from exc

    return LibraryInventory(
        documents=[_row(info) for info in documents],
        document_count=stats["documents"],
        page_count=stats["pages"],
        chunk_count=stats["chunks"],
        library_dir=stats["library_dir"],
        hint=(
            None
            if documents
            else "The library is empty. Ingest PDFs with "
            "`python -m getmecontext.cli ingest <folder>`."
        ),
    )


@mcp.tool()
def search_documents(
    query: Annotated[str, Field(description="Natural-language search query.")],
    limit: Annotated[int, Field(ge=1, le=20, description="Maximum hits to return.")] = 5,
    document: Annotated[
        str | None,
        Field(description="Restrict to one document name, as listed by list_documents."),
    ] = None,
) -> SearchResults:
    """Semantic search across the library; returns page-level citations.

    Use this to locate passages cheaply before deciding whether a synthesised
    answer is needed. Each hit carries the document and 1-based page number that
    read_page expects.
    """
    try:
        library = _library()
        hits = library.search(query, k=limit, document=document)
    except Exception as exc:  # noqa: BLE001
        raise _wrap(exc) from exc

    return SearchResults(
        query=query,
        hits=[
            SearchHit(
                document=hit.document,
                page=hit.page,
                score=hit.score,
                snippet=hit.snippet,
            )
            for hit in hits
        ],
        hint=(
            None
            if hits
            else "No passage matched. Rephrase with words likely to appear in the "
            "documents, or list_documents to confirm what is indexed."
        ),
    )


@mcp.tool()
def read_page(
    document: Annotated[str, Field(description="Document name from list_documents.")],
    page: Annotated[int, Field(ge=1, description="1-based page number.")],
) -> PageContent:
    """Read one page of a PDF verbatim, to verify a citation.

    Retrieve the text exactly as it appears in the source file, not stitched
    from overlapping chunks. Use it before quoting a fact in an answer.
    """
    try:
        library = _library()
        text = library.read_page(document, page)
        total = library.page_count(document)
    except Exception as exc:  # noqa: BLE001
        raise _wrap(exc) from exc

    return PageContent(document=document, page=page, total_pages=total, text=text)


@mcp.tool()
def ask_documents(
    question: Annotated[str, Field(description="Standalone question about the documents.")],
    limit: Annotated[
        int, Field(ge=1, le=20, description="Chunks to retrieve before answering.")
    ] = 5,
) -> Answer:
    """Answer a question from the library, citing pages, or refuse.

    This is the only tool that spends a generation call. If the library does not
    contain the answer, it returns the refusal sentence with ``refused: true``
    and no citations — relay that rather than answering from your own knowledge.
    """
    settings = get_settings()
    try:
        library = _library()
        if library.count_chunks() == 0:
            raise ToolError(
                "The library is empty, so there is nothing to answer from. "
                "Ingest PDFs with `python -m getmecontext.cli ingest <folder>`."
            )
        pipeline = build_pipeline(library.retriever(limit), settings)
        answer, sources = pipeline.answer(question)
    except ToolError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _wrap(exc) from exc

    used = cited_sources(answer, sources)
    return Answer(
        question=question,
        answer=answer,
        citations=[
            Citation(
                index=source.index,
                document=source.document,
                page=source.page,
                snippet=source.snippet,
            )
            for source in used
        ],
        refused=answer.strip() == REFUSAL_MESSAGE,
    )


# ── prompt ──────────────────────────────────────────────────────────
@mcp.prompt()
def grounded_answer(question: str, document: str | None = None) -> str:
    """Ask a question with the citation workflow spelled out."""
    scope = f" in {document}" if document else " in the document library"
    return f"""\
Answer this question using GetMeContext{scope}: {question}

Follow this workflow:
1. Call list_documents to see what is available.
2. Call search_documents with a good query.
3. If a hit looks decisive, call read_page to read the whole page and confirm it.
4. Either call ask_documents for a synthesised answer, or answer directly using
   only the passages you retrieved.

Cite every claim as [document, page N]. If the documents do not contain the
answer, reply exactly: "{REFUSAL_MESSAGE}"
"""


# ── resources ───────────────────────────────────────────────────────
# Claude Desktop and the MCP Inspector expose these; Zed currently supports
# tools and prompts only, so nothing above depends on them.


@mcp.resource("library://documents", mime_type="application/json")
def library_inventory() -> str:
    """Inventory of the document library as JSON."""
    library = _library()
    return json.dumps(
        {
            "documents": [
                {
                    "name": info.name,
                    "pages": info.pages,
                    "chunks": info.chunks,
                    "sha256": info.short_sha,
                    "indexed_at": info.indexed_at,
                }
                for info in library.documents()
            ],
            "stats": library.stats(),
        },
        indent=2,
    )


@mcp.resource("library://{document}/page/{page}", mime_type="text/plain")
def library_page(document: str, page: int) -> str:
    """A single page of a document, addressed as library://<document>/page/<n>."""
    return _library().read_page(document, page)


# ── entrypoint ──────────────────────────────────────────────────────
def main() -> None:
    """Run the server. ``GMC_MCP_TRANSPORT`` selects stdio (default) or HTTP."""
    transport = os.getenv("GMC_MCP_TRANSPORT", "stdio").strip().lower()
    if transport in {"http", "streamable-http"}:
        mcp.run(
            transport="streamable-http",
            host=os.getenv("GMC_MCP_HOST", "127.0.0.1"),
            port=int(os.getenv("GMC_MCP_PORT", "8000")),
        )
    else:
        mcp.run()


if __name__ == "__main__":
    main()
