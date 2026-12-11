"""MCP server tests.

These run against the real server object with an in-memory client — no
subprocess, no port, no transport — and a stub pipeline where generation would
otherwise call Gemini.
"""

import json

import pytest
from mcp import Client

from getmecontext import mcp_server
from getmecontext.rag import REFUSAL_MESSAGE, Source


class StubPipeline:
    """Replacement for ``RAGPipeline`` that returns a canned answer."""

    def __init__(self, answer, sources=()):
        self.answer_text = answer
        self.sources = list(sources)

    def answer(self, question, history=()):
        return self.answer_text, self.sources


@pytest.fixture
def library(make_pdf, make_library, monkeypatch):
    """Seed a temp library and point the server at it."""
    store = make_library()
    store.ingest_file(
        make_pdf("handbook.pdf", pages=["Submit by 15 May.", "Office hours are Fridays."])
    )
    monkeypatch.setattr(mcp_server, "_library", lambda: store)
    return store


async def _call(tool, arguments):
    async with Client(mcp_server.mcp) as client:
        return await client.call_tool(tool, arguments)


# ── tool surface ────────────────────────────────────────────────────
@pytest.mark.anyio
async def test_advertised_tools_are_the_documented_four():
    async with Client(mcp_server.mcp) as client:
        tools = await client.list_tools()

    assert [tool.name for tool in tools.tools] == [
        "list_documents",
        "search_documents",
        "read_page",
        "ask_documents",
    ]


@pytest.mark.anyio
async def test_tools_publish_input_and_output_schemas():
    async with Client(mcp_server.mcp) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    search = tools["search_documents"]
    assert search.input_schema["required"] == ["query"]
    assert search.input_schema["properties"]["limit"]["default"] == 5
    # A Pydantic return type becomes a published output schema, not free prose.
    assert search.output_schema is not None
    assert "SearchHit" in json.dumps(search.output_schema)


# ── list_documents ──────────────────────────────────────────────────
@pytest.mark.anyio
async def test_list_documents_reports_inventory(library):
    result = await _call("list_documents", {})

    assert result.is_error is False
    payload = result.structured_content
    assert payload["document_count"] == 1
    assert payload["page_count"] == 2
    assert payload["documents"][0]["name"] == "handbook.pdf"
    assert payload["hint"] is None


@pytest.mark.anyio
async def test_list_documents_on_empty_library_explains_how_to_fill_it(make_library, monkeypatch):
    empty = make_library()
    monkeypatch.setattr(mcp_server, "_library", lambda: empty)

    result = await _call("list_documents", {})

    assert result.structured_content["document_count"] == 0
    assert "ingest" in result.structured_content["hint"]


# ── search_documents ────────────────────────────────────────────────
@pytest.mark.anyio
async def test_search_returns_page_level_citations(library):
    result = await _call("search_documents", {"query": "submit deadline", "limit": 2})

    assert result.is_error is False
    hits = result.structured_content["hits"]
    assert hits
    assert hits[0]["document"] == "handbook.pdf"
    assert hits[0]["page"] == 1
    assert 0.0 <= hits[0]["score"] <= 1.0


@pytest.mark.anyio
async def test_search_scopes_to_one_document(library):
    result = await _call(
        "search_documents", {"query": "hours", "document": "handbook.pdf", "limit": 5}
    )

    assert {hit["document"] for hit in result.structured_content["hits"]} == {"handbook.pdf"}


@pytest.mark.anyio
async def test_search_on_unknown_document_is_a_tool_error_the_model_can_fix(library):
    result = await _call("search_documents", {"query": "x", "document": "nope.pdf"})

    assert result.is_error is True
    assert "Unknown document" in result.content[0].text


# ── read_page ───────────────────────────────────────────────────────
@pytest.mark.anyio
async def test_read_page_returns_verbatim_page_text(library):
    result = await _call("read_page", {"document": "handbook.pdf", "page": 2})

    assert result.is_error is False
    assert result.structured_content["text"] == "Office hours are Fridays."
    assert result.structured_content["total_pages"] == 2


@pytest.mark.anyio
async def test_read_page_refuses_path_traversal(library):
    result = await _call("read_page", {"document": "../../etc/passwd", "page": 1})

    assert result.is_error is True
    assert "Invalid document name" in result.content[0].text


# ── ask_documents ───────────────────────────────────────────────────
def _patch_pipeline(monkeypatch, pipeline):
    monkeypatch.setattr(mcp_server, "build_pipeline", lambda *_args, **_kwargs: pipeline)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "answer,expected_indexes",
    [
        ("Deadline is 15 May [1].", [1]),
        ("Both apply [1][2].", [1, 2]),
        ("No citation at all.", []),
    ],
)
async def test_ask_reports_only_cited_sources(
    library, monkeypatch, answer, expected_indexes
):
    sources = [
        Source(index=1, document="handbook.pdf", page=1, snippet="a"),
        Source(index=2, document="handbook.pdf", page=2, snippet="b"),
        Source(index=3, document="other.pdf", page=9, snippet="c"),
    ]
    _patch_pipeline(monkeypatch, StubPipeline(answer, sources))

    result = await _call("ask_documents", {"question": "when?"})

    payload = result.structured_content
    assert payload["refused"] is False
    assert [citation["index"] for citation in payload["citations"]] == expected_indexes


@pytest.mark.anyio
async def test_ask_marks_refusals_and_drops_citations(library, monkeypatch):
    _patch_pipeline(
        monkeypatch,
        StubPipeline(REFUSAL_MESSAGE, [Source(index=1, document="a.pdf", page=1, snippet="s")]),
    )

    result = await _call("ask_documents", {"question": "capital of France?"})

    payload = result.structured_content
    assert payload["refused"] is True
    assert payload["answer"] == REFUSAL_MESSAGE
    assert payload["citations"] == []


@pytest.mark.anyio
async def test_ask_on_empty_library_is_a_tool_error(make_library, monkeypatch):
    empty = make_library()
    monkeypatch.setattr(mcp_server, "_library", lambda: empty)

    result = await _call("ask_documents", {"question": "anything?"})

    assert result.is_error is True
    assert "library is empty" in result.content[0].text


# ── prompts and resources ───────────────────────────────────────────
@pytest.mark.anyio
async def test_grounded_answer_prompt_encodes_the_refusal_contract():
    async with Client(mcp_server.mcp) as client:
        prompts = await client.list_prompts()
        assert [prompt.name for prompt in prompts.prompts] == ["grounded_answer"]

        filled = await client.get_prompt("grounded_answer", {"question": "What is the deadline?"})

    text = filled.messages[0].content.text
    assert "What is the deadline?" in text
    assert REFUSAL_MESSAGE in text
    assert "read_page" in text


@pytest.mark.anyio
async def test_inventory_resource_returns_json(library):
    async with Client(mcp_server.mcp) as client:
        resources = await client.list_resources()
        assert [str(r.uri) for r in resources.resources] == ["library://documents"]

        read = await client.read_resource("library://documents")

    payload = json.loads(read.contents[0].text)
    assert payload["stats"]["documents"] == 1


@pytest.mark.anyio
async def test_page_resource_template_addresses_one_page(library):
    async with Client(mcp_server.mcp) as client:
        templates = await client.list_resource_templates()
        assert [str(t.uri_template) for t in templates.resource_templates] == [
            "library://{document}/page/{page}"
        ]

        read = await client.read_resource("library://handbook.pdf/page/2")

    assert read.contents[0].text == "Office hours are Fridays."


# ── configuration guard ─────────────────────────────────────────────
@pytest.mark.anyio
async def test_missing_api_key_is_reported_as_an_actionable_error(monkeypatch):
    """Deliberately does not patch _library: the real guard must run."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    result = await _call("list_documents", {})

    assert result.is_error is True
    assert "GOOGLE_API_KEY" in result.content[0].text
